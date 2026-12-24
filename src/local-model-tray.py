#!/usr/bin/python3
"""KDE tray shortcut for the existing local-model switcher.

The menu header is derived from ground truth, not from a cached flag:
the registry row's selected profile/engine, the unit's ActiveState, and a
short /health probe (then /v1/status with the backend key when the health
response does not carry the context). The backend key is never printed.
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from PyQt6.QtCore import QLockFile, QProcess, QStandardPaths, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (QApplication, QInputDialog, QMenu, QMessageBox,
                             QSystemTrayIcon)

HOME = Path.home()
REGISTRY = HOME / ".config/local-models/models.json"
ACTIVE = HOME / ".local/state/local-model/active.json"
KEY_FILE = HOME / ".local/state/local-model/backend.key"
TRAY_LOG = HOME / ".local/state/local-model/tray.log"
QUEUE_PATH = HOME / ".local/state/local-model/queue.json"
# Tray-owned favorites (pinned rows). Registry files stay untouched: the
# controller writes models.json, the tray only reads it.
FAVORITES_PATH = HOME / ".local/state/local-model/tray-favorites.json"
LOCAL_MODEL = str(HOME / ".local/bin/local-model")
MODEL_PORT = 18080
# Secondary ports the controller assigns to residents added with `add`
# (mirrors local-model-exec's effective_port range; anything else in the
# state files is stale or corrupt and must be ignored).
SECONDARY_PORT_MIN = 18083
SECONDARY_PORT_MAX = 18099
PORTS_DIR = HOME / ".local/state/local-model/ports"

# Keep the menu open path bounded even when systemd or a backend is wedged.
UNIT_TIMEOUT_S = 0.5
HEALTH_TIMEOUT_S = 0.3
STATUS_TIMEOUT_S = 0.3
ACTIVE_STATES = {"active", "activating", "reloading"}
CONTEXT_OPTIONS = ("-c", "--ctx-size", "--context-size", "--max-context",
                   "--max-ctx", "--ctx")
ENGINE_NAMES = {"basalt": "Basalt", "llama.cpp": "llama.cpp",
                "strata": "Strata", "tandem": "Tandem", "maya": "Maya",
                "xolotl": "Xolotl", "polystrata": "PolyStrata",
                "ninfer-all": "NInfer-all",
                "prism-bonsai": "Prism Bonsai",
                "prism-bonsai-gpu": "Prism Bonsai GPU",
                "prism-bonsai-27b": "PrismML fork"}
LABEL_LIMIT = 80
MESSAGE_LIMIT = 600
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# --------------------------------------------------------------------------
# Pure helpers (importable and unit-tested without a display)

def load_json(path):
    """Read one JSON file. Missing, unreadable and malformed files are None."""
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError, UnicodeError):
        return None
    return data if isinstance(data, dict) else None


def _arg_int(args, names):
    if not isinstance(args, list):
        return None
    for index, token in enumerate(args):
        if not isinstance(token, str):
            continue
        name, sep, inline = token.partition("=")
        if name not in names:
            continue
        value = inline if sep else (args[index + 1] if index + 1 < len(args) else "")
        try:
            number = int(value)
        except (TypeError, ValueError):
            return None
        return number if number > 0 else None
    return None


def read_secondary_ports(directory=PORTS_DIR):
    """{model_id: secondary_port} recorded by `local-model add` per session.

    Malformed and out-of-range files are ignored, so stale or corrupt state
    can never point the probe away from a row's registry port."""
    try:
        paths = list(Path(directory).glob("*.json"))
    except OSError:
        return {}
    ports = {}
    for path in paths:
        try:
            value = json.loads(path.read_text()).get("port")
        except (OSError, ValueError, UnicodeError, AttributeError, TypeError):
            continue
        if type(value) is int and SECONDARY_PORT_MIN <= value <= SECONDARY_PORT_MAX:
            ports[path.stem] = value
    return ports


def effective_row_port(row, secondary_ports):
    """The port a row actually serves on: the add-assigned secondary port
    when one is recorded, otherwise its registry port."""
    if not isinstance(row, dict):
        return None
    if isinstance(secondary_ports, dict):
        secondary = secondary_ports.get(row.get("id"))
        if isinstance(secondary, int) and SECONDARY_PORT_MIN <= secondary <= SECONDARY_PORT_MAX:
            return secondary
    port = row.get("port")
    return port if isinstance(port, int) and port > 0 else None


def choose_engine_label(model):
    """The engine actually selected by the registry row.

    qwen-flash-next keeps engine=strata at the top level for its legacy
    profile, so selected_profile wins when it names a validated profile.
    """
    if not isinstance(model, dict):
        return "unknown"
    selected = model.get("selected_profile")
    profiles = model.get("profiles")
    if (isinstance(selected, str) and selected != "legacy"
            and isinstance(profiles, dict)
            and isinstance(profiles.get(selected), dict)):
        engine = profiles[selected].get("engine")
        if isinstance(engine, str) and engine:
            return engine
    engine = model.get("engine")
    return engine if isinstance(engine, str) and engine else "unknown"


def model_context(model):
    """Context window in tokens from the selected profile, row args, or the
    Strata install profile. Unreadable profile files simply yield None."""
    if not isinstance(model, dict):
        return None
    selected = model.get("selected_profile")
    profiles = model.get("profiles")
    if (isinstance(selected, str) and selected != "legacy"
            and isinstance(profiles, dict)
            and isinstance(profiles.get(selected), dict)):
        context = _arg_int(profiles[selected].get("args"), set(CONTEXT_OPTIONS))
        if context:
            return context
    context = _arg_int(model.get("args"), set(CONTEXT_OPTIONS))
    if context:
        return context
    strata_profile = model.get("strata_profile")
    if isinstance(strata_profile, str) and strata_profile:
        install = load_json(strata_profile)
        if install:
            return _arg_int(install.get("args"), set(CONTEXT_OPTIONS))
    # Engines that keep their context in their own generated config
    # (Maya's maya_config, PolyStrata's engine_config) rather than row args.
    for key in ("maya_config", "engine_config"):
        config_path = model.get(key)
        if isinstance(config_path, str) and config_path:
            config = load_json(config_path)
            if config:
                context = _arg_int(config.get("args"), set(CONTEXT_OPTIONS))
                if context:
                    return context
    # Script engines keep their context default in the shared adapter or in
    # the launcher's ${ENV:-default} expression rather than row args.
    engine = choose_engine_label(model)
    if isinstance(engine, str) and engine:
        try:
            from local_model_context import (SCRIPT_CONTEXT, SCRIPT_DEFAULT,
                                              source as _context_source)
            if engine in SCRIPT_CONTEXT:
                _, _, maximum = _context_source(model)
                default = SCRIPT_DEFAULT.get(engine, maximum)
                if isinstance(default, int) and default > 0:
                    return default
        except Exception:
            pass
    start_script = model.get("start_script")
    if isinstance(start_script, str) and start_script:
        try:
            text = Path(start_script).read_text(errors="replace")
        except OSError:
            text = ""
        match = re.search(
            r'\bCTX=["\']?\$\{[A-Za-z_][A-Za-z0-9_]*:-([1-9][0-9]*)\}',
            text)
        if match:
            return int(match.group(1))
    explicit = model.get("context")
    if type(explicit) is int and explicit > 0:
        return explicit
    return None


def model_args(model):
    """The selected profile's engine argv, falling back to the row's own args.

    Placement is derived from the arguments the engine will actually see, so
    the selected profile wins the same way it does for engine/context."""
    if not isinstance(model, dict):
        return []
    selected = model.get("selected_profile")
    profiles = model.get("profiles")
    if (isinstance(selected, str) and selected != "legacy"
            and isinstance(profiles, dict)
            and isinstance(profiles.get(selected), dict)
            and isinstance(profiles[selected].get("args"), list)):
        return profiles[selected]["args"]
    args = model.get("args")
    return args if isinstance(args, list) else []


def registry_models(registry):
    """Normalise registry rows without trusting any field to exist."""
    if not isinstance(registry, dict) or not isinstance(registry.get("models"), list):
        return []
    models = []
    for entry in registry["models"]:
        if not isinstance(entry, dict):
            continue
        model_id = entry.get("id")
        if not isinstance(model_id, str) or not model_id:
            continue
        label = entry.get("label")
        served = entry.get("served_id") or entry.get("alias")
        aliases = entry.get("aliases")
        models.append({
            "id": model_id,
            "label": label if isinstance(label, str) and label else model_id,
            "enabled": entry.get("enabled") is True,
            "unit": entry.get("unit") if isinstance(entry.get("unit"), str) else "",
            "port": entry.get("port") if isinstance(entry.get("port"), int) else None,
            "engine": choose_engine_label(entry),
            "vram_mib": entry.get("vram_mib") if isinstance(entry.get("vram_mib"), (int, float)) else None,
            "context": model_context(entry),
            "notes": entry.get("notes") if isinstance(entry.get("notes"), str) else "",
            "gguf": entry.get("gguf") if isinstance(entry.get("gguf"), str) else None,
            "served": served if isinstance(served, str) else None,
            "aliases": [a for a in (aliases or []) if isinstance(a, str)],
            "args": model_args(entry),
            "start_script": bool(entry.get("start_script")),
            "preferred_warm": (entry.get("preferred_warm") is True
                               or entry.get("warm") == "preferred"),
            "measured_tok_s": entry.get("measured_tok_s") if isinstance(entry.get("measured_tok_s"), (int, float)) else None,
            "measured_note": entry.get("measured_note") if isinstance(entry.get("measured_note"), str) else "",
        })
    return models


def grouped_models(models):
    """One entry per model, grouped by the selected engine, not fallback profiles."""
    names = ENGINE_NAMES
    groups, seen = {}, set()
    for model in models:
        if model["id"] in seen:
            continue
        seen.add(model["id"])
        engine = model.get("engine", "unknown")
        groups.setdefault(engine, []).append(model)
    return [(names.get(engine, engine), sorted(entries,
             key=lambda m: (m["label"].casefold(), m["id"])))
            for engine, entries in sorted(groups.items(),
                key=lambda pair: names.get(pair[0], pair[0]).casefold())]


def parse_systemctl_show(text):
    """Parse `systemctl show` blocks into {unit: {field: value}}."""
    states = {}
    if not isinstance(text, str):
        return states
    for block in text.strip().split("\n\n"):
        fields = {}
        for line in block.splitlines():
            if "=" in line:
                key, value = line.split("=", 1)
                fields[key] = value
        unit = fields.get("Id")
        if unit:
            states[unit] = fields
    return states


def _health_context(document):
    """Context in tokens from any backend shape the tray may probe.

    Handles Basalt/Strata status, Maya health, llama.cpp/NInfer /props
    (default_generation_settings.n_ctx), NInfer /stats (capacity.max_context)
    and OpenAI /v1/models entries (context_length/context_window/max_model_len).
    """
    if not isinstance(document, dict):
        return None
    candidates = [document]
    rows = document.get("data")
    if isinstance(rows, list):
        candidates.extend(row for row in rows if isinstance(row, dict))
    for source in candidates:
        for key in ("max_context", "cache_max_tokens", "context_length",
                    "context_window", "max_model_len", "n_ctx"):
            value = source.get(key)
            if type(value) is int and value > 0:
                return value
        context = source.get("context")
        if isinstance(context, dict):
            for key in ("native", "max_positions", "elastic_kv_ceiling"):
                value = context.get(key)
                if type(value) is int and value > 0:
                    return value
        default = source.get("default_generation_settings")
        if isinstance(default, dict):
            value = default.get("n_ctx")
            if type(value) is int and value > 0:
                return value
        capacity = source.get("capacity")
        if isinstance(capacity, dict):
            value = capacity.get("max_context")
            if type(value) is int and value > 0:
                return value
        meta = source.get("meta")
        if isinstance(meta, dict):
            value = meta.get("n_ctx")
            if type(value) is int and value > 0:
                return value
    return None


def _served_id(document):
    if not isinstance(document, dict):
        return None
    candidates = [document]
    rows = document.get("data")
    if isinstance(rows, list):
        candidates.extend(row for row in rows if isinstance(row, dict))
    for source in candidates:
        for key in ("model", "served", "model_id", "model_alias", "id"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _match_model(models, served, active_units=None, hint=None):
    """Rows matching a backend's served id by id, served or alias.

    The alias space collides (the maya row and the llama.cpp DeepSeek row
    both answer to deepseek-v4.1-flash), so when several rows match, prefer
    the one whose unit systemd reports active, then the active.json hint
    row, then registry order."""
    if not served:
        return None
    matches = [
        model for model in models
        if served in (model.get("id"), model.get("served")) or served in model.get("aliases", [])]
    if len(matches) > 1:
        if isinstance(active_units, (set, frozenset)) and active_units:
            narrowed = [m for m in matches if m.get("unit") in active_units]
            if narrowed:
                matches = narrowed
        if isinstance(hint, str) and hint:
            narrowed = [m for m in matches if m.get("id") == hint]
            if narrowed:
                matches = narrowed
    return matches[0] if matches else None


def parse_active_state(active_doc, models, unit_states, health, status=None):
    """Combine registry, systemd, active.json and backend observations.

    systemd is authoritative when it answered. active.json is only the boot
    restore hint, so a stale entry never makes a stopped model look loaded.
    """
    models = models if isinstance(models, list) else []
    health = health if isinstance(health, dict) else None
    status = status if isinstance(status, dict) else None
    backend = health or status
    backend_context = _health_context(health) or _health_context(status)
    served = _served_id(health) or _served_id(status)

    active_models = []
    if isinstance(unit_states, dict):
        active_models = [
            model for model in models
            if unit_states.get(model.get("unit"), {}).get("ActiveState") in ACTIVE_STATES
        ]

    hint = active_doc.get("id") if isinstance(active_doc, dict) else None
    chosen = None
    state = "none"
    if active_models:
        chosen = next((m for m in active_models if m.get("id") == hint), active_models[0])
        state = "active"
    elif backend is not None:
        chosen = _match_model(
            models, served,
            active_units={m.get("unit") for m in active_models if m.get("unit")}
            if active_models and isinstance(unit_states, dict) else None,
            hint=hint if isinstance(hint, str) else None)
        if chosen is None and isinstance(hint, str):
            chosen = next((m for m in models if m.get("id") == hint), None)
        state = "unverified" if unit_states is None else "unmanaged"
    elif isinstance(unit_states, dict) and hint:
        # systemd answered, nothing is active, and no backend answers: stopped.
        return {
            "id": None, "label": None, "engine": None, "context": backend_context,
            "loaded": False, "status": "none", "served": served,
        }

    if chosen is None and backend is None:
        return {
            "id": None, "label": None, "engine": None, "context": None,
            "loaded": False, "status": "none", "served": None,
        }

    loaded = True
    if health and health.get("loaded") is False:
        state = "starting"
        loaded = False
    if chosen is None:
        return {
            "id": served, "label": None, "engine": "unknown",
            "context": backend_context, "loaded": loaded,
            "status": state, "served": served,
        }
    return {
        "id": chosen.get("id"),
        "label": chosen.get("label"),
        "engine": chosen.get("engine") or "unknown",
        "context": backend_context or chosen.get("context"),
        "loaded": loaded,
        "status": state,
        "served": served,
    }


def format_header(state):
    """One non-clickable menu line: the engine in use and its context.

    The model itself is not named here; the ● prefix on its row marks it.
    """
    if not isinstance(state, dict) or not state.get("id"):
        return "Loaded: none — no local model running"
    engine_key = state.get("engine") or "unknown"
    engine = ENGINE_NAMES.get(engine_key, engine_key)
    context = state.get("context")
    context_text = f" — {context} ctx" if isinstance(context, int) and context > 0 else ""
    extra = state.get("co_loaded")
    extra_text = (f" — {extra + 1} models loaded"
                  if type(extra) is int and extra > 0 else "")
    # Owner preference 2026-12-05: the menu header shows the ENGINE and the
    # context only; the SPEED lives in the tray icon's tooltip (the desktop
    # widget), refreshed periodically.
    base = f"Engine: {engine}{context_text}{extra_text}"
    if state.get("status") == "starting":
        return base + " (loading — backend not ready)"
    if state.get("status") == "unmanaged":
        return base + " (unmanaged)"
    if state.get("status") == "discovered":
        return base + " (not in the list)"
    if state.get("status") == "unverified":
        return base + " (status unverified)"
    return base


def gate_fields(status=None, fallback=None):
    """Merge gate status with the older state-probe admission fields.

    Missing or malformed keys degrade to safe defaults; an unreachable
    status is treated as unavailable and the state-probe values win.
    """
    primary = status if isinstance(status, dict) and status.get(
        "reachable") is not False else {}
    secondary = fallback if isinstance(fallback, dict) else {}

    def number(*names):
        for source in (primary, secondary):
            for name in names:
                value = source.get(name)
                if type(value) is int and value >= 0:
                    return value
                if isinstance(value, str) and value.isdigit():
                    return int(value)
        return 0

    reason = primary.get("reason") or secondary.get("reason") or ""
    paused = (primary.get("paused", secondary.get("paused")) is True
              or (isinstance(reason, str) and "paus" in reason.lower()))
    disabled = (primary.get("disabled", secondary.get("disabled")) is True
                or (isinstance(reason, str) and "disabl" in reason.lower()))
    return {
        "active": number("active_slots", "active"),
        "max": number("effective_max_slots", "max_slots", "max") or 1,
        "queued": number("queue", "queued"),
        "paused": paused,
        "disabled": disabled,
    }


def append_gate_header(header_text, status=None, fallback=None):
    """Add gate counters and paused/disabled markers to a header line."""
    gate = gate_fields(status, fallback)
    text = (f"{header_text}  ·  {gate['active']}/{gate['max']} active")
    if gate["queued"]:
        text += f", {gate['queued']} queued"
    if gate["paused"]:
        text += "  ·  paused"
    if gate["disabled"]:
        text += "  ·  disabled"
    return text


def read_queue():
    """Deferred-load tickets, plus the ones finished since the last read."""
    try:
        rows = json.loads(QUEUE_PATH.read_text()).get("tickets") or []
    except (OSError, ValueError, TypeError):
        return [], []
    rows = [r for r in rows if isinstance(r, dict) and r.get("id")]
    pending = [r for r in rows if r.get("status") in {"queued", "running"}]
    return rows, pending


def truncate_label(label, limit=LABEL_LIMIT):
    """Menu-safe label: one line, bounded length, visible ellipsis."""
    text = " ".join(str(label or "").split())
    if limit < 2:
        return text[:max(0, limit)]
    if len(text) <= limit:
        return text
    return text[:limit - 1].rstrip() + "…"


def menu_row_label(entry, loaded, favorite=False, placement=None):
    """Label for one model row: dot prefix, stale-fallback strip, honest marker,
    and the measured speed so the owner knows what to expect (owner request
    2026-12-05). Speeds come from validated measurements recorded in the
    registry, never from guesses.

    ES3: pinned favorites get a star, a registry-preferred warm row gets a
    hollow diamond, and the placement (GPU/split/CPU/unloaded) is a short
    suffix that never truncates the speed reading."""
    prefix = "● " if loaded else ""
    if favorite:
        prefix += "★ "
    elif entry.get("preferred_warm"):
        prefix += "◇ "
    label = re.sub(r"\s*\(Basalt default, Strata fallback\)", "", entry.get("label", ""))
    gguf = entry.get("gguf")
    if entry.get("enabled") is False and gguf and not Path(gguf).exists():
        label += " (GGUF removed)"
    if isinstance(placement, str) and placement:
        label += f" · {placement}"
    note = entry.get("measured_note")
    speed = entry.get("measured_tok_s")
    if isinstance(speed, (int, float)) and speed > 0:
        suffix = f" — ~{speed:g} t/s (benchmark)"
        return truncate_label(prefix + label, LABEL_LIMIT - len(suffix)) + suffix
    if isinstance(note, str) and note:
        return truncate_label(prefix + label + " — " + note)
    return truncate_label(prefix + label + " — -")


def loaded_model_ids(models, unit_states, state):
    """Ids that currently hold a loaded model, tolerating more than one.

    systemd is the source for listed rows; the probed state adds the id it
    observed when systemd did not answer (unmanaged backend).
    """
    ids = set()
    if isinstance(state, dict) and state.get("id") and state.get("loaded"):
        ids.add(state["id"])
    if isinstance(unit_states, dict):
        for model in models:
            fields = unit_states.get(model.get("unit")) or {}
            if fields.get("ActiveState") in ACTIVE_STATES:
                ids.add(model["id"])
    return ids


def row_click_action(entry_loaded, any_loaded):
    """Click contract (owner decision 2026-12-06): a loaded row unloads
    itself; an unloaded row always SWITCHES to that model (unload the
    resident first, then load it). Coexistence is still available through
    the explicit "Add alongside" menu item, never as the default click —
    two full-size models almost never fit together on this 16 GB card.
    `any_loaded` is kept in the signature for callers and tests: it no
    longer changes the click action.
    """
    if entry_loaded:
        return "unload"
    return "switch"


def unload_outcome(code, output):
    """Classify a stop command without calling skipped media a total failure."""
    text = (output or "").strip()
    lowered = text.lower()
    if code == 0:
        return "ok"
    if re.search(r"\b(failed|refusing|did not stop|error)\b", lowered):
        return "failed"
    if any(word in lowered for word in ("skipped", "not reachable", "left untouched", "busy")):
        return "partial"
    return "failed"


# Free VRAM (owner request 2026-12-05): systemd units whose processes may
# hold VRAM outside the managed models and may be stopped/started from the
# tray. Mirrors the CLI's FREEVRAM_UNITS allowlist in local-model
# (name → unit); everything else the holders probe reports (browser, FDM,
# unknown pids) stays report-only, exactly as the CLI refuses it.
VRAM_FREE_UNITS = {
    "sunshine": "app-dev.lizardbyte.app.Sunshine.service",
    "hex": "hex.service",
}


def parse_is_active(text, units):
    """{unit: state word} from one `systemctl --user is-active unit…` run.

    is-active prints one word per unit, in argument order; a missing word
    (truncated output, older systemd) maps to "unknown"."""
    words = [line.strip() for line in (text or "").splitlines() if line.strip()]
    return {
        unit: (words[index] if index < len(words) else "unknown")
        for index, unit in enumerate(units)
    }


def vram_startable_rows(unit_states, holder_names=()):
    """Start-only descriptors for allowlisted units that are stopped.

    A unit that already appears among the holders is rendered as its stop
    row instead (the caller filters these out again), and a running unit
    that holds no VRAM needs no row at all."""
    rows = []
    for name, unit in VRAM_FREE_UNITS.items():
        if name in holder_names:
            continue
        if (unit_states or {}).get(unit) in ACTIVE_STATES:
            continue
        rows.append({"name": name, "unit": unit, "active": False})
    return rows


def freevram_rows(state):
    """Ordered Free VRAM menu row descriptors (pure, headless-testable).

    Input is the tray-state dict (with its `vram_holders`/`vram_startable`
    keys from local-model-tray-state) or a bare holders list. Each output
    row is {label, tooltip, enabled, verb, name} with verb in
    {"stop", "start", None}: stoppable+unguarded holders are clickable
    stops, guarded ones are disabled with the reason, non-stoppable
    holders (browser and friends) are report-only, and allowlisted units
    that are stopped get a start row."""
    if isinstance(state, dict):
        holders = state.get("vram_holders")
        startable = state.get("vram_startable")
    else:
        holders, startable = state, []
    holders = [h for h in (holders or []) if isinstance(h, dict)]
    startable = [s for s in (startable or []) if isinstance(s, dict)]
    holder_names = {h.get("name") for h in holders
                    if isinstance(h.get("name"), str)}
    rows = []
    for holder in holders:
        name = holder.get("name")
        if not isinstance(name, str) or not name:
            continue
        mib = holder.get("mib")
        mib_text = (f"{mib} MiB" if isinstance(mib, (int, float)) and mib >= 0
                    else "unknown VRAM")
        unit = holder.get("unit")
        unit_text = f" ({unit})" if isinstance(unit, str) and unit else ""
        guard = holder.get("guard")
        if holder.get("stoppable") is not True:
            parkable = holder.get("parkable") is True
            rows.append({
                "label": truncate_label(
                    f"{name} — {mib_text}"
                    + (" (parks on load)" if parkable else "")),
                "tooltip": ("Closes and reopens automatically when a load "
                            "needs this VRAM" if parkable
                            else "not auto-stoppable"),
                "enabled": False, "verb": None, "name": name})
        elif guard:
            reason = ("Moonlight session active"
                      if guard == "moonlight-active" else f"busy: {guard}")
            rows.append({
                "label": truncate_label(f"{name} — {mib_text} (busy)"),
                "tooltip": f"Not stopping: {reason}{unit_text}",
                "enabled": False, "verb": None, "name": name})
        else:
            rows.append({
                "label": truncate_label(f"{name} — {mib_text} (free: click)"),
                "tooltip": f"Run local-model freevram stop {name} --yes{unit_text}",
                "enabled": True, "verb": "stop", "name": name})
    for entry in startable:
        name = entry.get("name")
        unit = entry.get("unit")
        if not isinstance(name, str) or not name or name in holder_names:
            continue
        if isinstance(unit, str) and unit:
            rows.append({
                "label": truncate_label(f"{name} — start ({unit})"),
                "tooltip": f"Run local-model freevram start {name}",
                "enabled": True, "verb": "start", "name": name})
    if not rows:
        rows.append({"label": "No foreign VRAM holders",
                     "tooltip": "", "enabled": False, "verb": None,
                     "name": None})
    return rows


def decide_autocheck(check):
    """Same pure decision as local-model-switcher.decide_autocheck (WI-3).

    Duplicated here on purpose: the tray does not load the switcher (the
    switcher loads THIS module for its helpers, so importing back would be
    a cycle). Keep the two in sync; t32 pins both. Input is the pinned JSON
    of `local-model freevram check <id> --json`; returns
    (decision, explanation) with decision in {"proceed", "prompt-free",
    "prompt-choice", "block"}. A gap inside the check's `tolerance` is
    estimate noise: cmd_switch tries the load and restores the old model on
    failure. Malformed or missing input -> "proceed": a failed check must
    never block or change the old behavior.
    """
    if not isinstance(check, dict):
        return "proceed", ""
    try:
        shortfall = max(0, int(check.get("shortfall") or 0))
        tolerance = max(0, int(check.get("tolerance") or 0))
        model = str(check.get("model") or "model")
        rows = [row for row in (check.get("coverable") or [])
                if isinstance(row, dict)]
        others = [name for name in (check.get("running_others") or [])]
    except (TypeError, ValueError, AttributeError):
        return "proceed", ""
    block = check.get("budget_block") or check.get("ram_block")
    if isinstance(block, str) and block:
        return "block", block
    if shortfall <= 0:
        return "proceed", ""
    if shortfall <= tolerance:
        # Estimate noise: never park desktop apps for a gap the switch
        # tolerance already accepts; cmd_switch tries the load and rolls back.
        return "proceed", ""
    free_rows = [row for row in rows if row.get("guard") is None]
    freeable = sum(int(row.get("mib") or 0) for row in free_rows)
    unmeasured = any(
        int(row.get("mib") or 0) <= 0 and row.get("measured") is not True
        for row in free_rows)
    if freeable < shortfall and not unmeasured:
        blocked = ", ".join(
            f"{row.get('name')} ({row.get('guard')})" for row in rows
            if row.get("guard") and row.get("name")) \
            or "the busy desktop apps"
        explanation = (
            f"{model} is {shortfall} MiB short even after unloading the "
            f"running models and freeing everything freeable. The desktop "
            f"VRAM holders are busy ({blocked}); lower the model's context "
            "or close the other apps holding VRAM, then try again.")
        return "block", explanation
    names = ", ".join(
        f"{row.get('name')} ({row.get('mib')} MiB)"
        if int(row.get("mib") or 0) > 0 else str(row.get("name"))
        for row in free_rows if row.get("name")) \
        or "the desktop VRAM holders"
    explanation = (
        f"{model} needs {shortfall} MiB more than will be free. Freeing "
        f"{names} covers it; they close now and reopen automatically after the load.")
    return ("prompt-free" if not others else "prompt-choice"), explanation


MAKE_ROOM_EXPLANATION = (
    "Make room && load reclaims cold RAM from idle local services and "
    "temporarily pauses the idle Loki CPU backend only when it is verified "
    "safe. Loki reloads after the load if headroom permits; GPU placement "
    "and the safety reserve stay unchanged.")


def make_room_offer(check):
    """True only for a genuine, reclaimable RAM deficit.

    The button must never appear for an unrelated block: a pure VRAM
    shortfall, a manual reservation, unreadable samples or an unverifiable
    budget all keep the dialog informational."""
    if not isinstance(check, dict):
        return False
    try:
        ram_shortfall = int(check.get("ram_shortfall") or 0)
    except (TypeError, ValueError):
        return False
    if ram_shortfall <= 0:
        return False
    block = check.get("ram_block") or check.get("budget_block")
    if not isinstance(block, str) or not block.strip():
        return False
    text = block.casefold()
    if "system ram" not in text:
        return False
    if "gpu budget short" in text:
        return False
    for unrelated in ("cannot verify reserved memory",
                      "cannot read available system ram"):
        if unrelated in text:
            return False
    held = re.search(r"([\d,]+)\s*mib reserved for other work", text)
    if held and int(held.group(1).replace(",", "")) > 0:
        return False
    return True


def make_room_arguments(model_id, existing=()):
    """Exact controller call: one switch with --make-room, keeping the drain
    flags already chosen. `--make-room` is exclusive with --fit/--free-vram/
    --queue, so only drain flags survive."""
    preserved = [flag for flag in (existing or ())
                 if isinstance(flag, str) and "drain" in flag]
    return ["switch", model_id, "--yes", *preserved, "--make-room"]


def ask_block_choice(plan, parent=None):
    """Blocked-load dialog: Queue / Review / Close, plus Make room && load
    only when the block is a reclaimable RAM deficit. Returns
    "make-room" | "queue" | "review" | "cancel"."""
    text = plan.get("explanation") or ""
    make_room = plan.get("make_room") is True
    if make_room:
        text += "\n\n" + MAKE_ROOM_EXPLANATION
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Information)
    box.setWindowTitle("Memory check")
    box.setText(text)
    make_button = (box.addButton("Make room && load",
                                 QMessageBox.ButtonRole.AcceptRole)
                   if make_room else None)
    queue_button = box.addButton("Queue for later",
                                 QMessageBox.ButtonRole.ActionRole)
    review = box.addButton("Review memory", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Close)
    if make_button is not None:
        box.setDefaultButton(make_button)
    box.exec()
    if make_button is not None and box.clickedButton() == make_button:
        return "make-room"
    if box.clickedButton() == review:
        return "review"
    if box.clickedButton() == queue_button:
        return "queue"
    return "cancel"


def tooltip_text(state):
    """Exact desktop-widget tooltip text, pure so it can be verified.

    With several residents the header names the primary one; the tooltip now
    also says how many more are loaded, so a multi-load session is visible
    without opening the menu.
    """
    if not isinstance(state, dict) or not state.get("id"):
        return "Local Models — no model running"
    speed = state.get("tok_s")
    line = state.get("label") or state.get("id") or "model"
    try:
        extra = int(state.get("co_loaded") or 0)
    except (TypeError, ValueError):
        extra = 0
    suffix = f" (+{extra} more loaded)" if extra > 0 else ""
    if state.get("status") == "starting":
        return f"Local Models\n{line} — loading…{suffix}"
    if isinstance(speed, (int, float)) and speed > 0:
        return f"Local Models\n{line} — {speed:.1f} tok/s (live){suffix}"
    measured = state.get("measured_tok_s")
    if isinstance(measured, (int, float)) and measured > 0:
        return f"Local Models\n{line} — ~{measured:g} tok/s (measured){suffix}"
    if state.get("measured_note"):
        return f"Local Models\n{line} — {state['measured_note']}{suffix}"
    return f"Local Models\n{line} loaded{suffix}"


def switch_plan(model_id, check):
    """Pure plan for a row click: no Qt, no process, fully testable.

    Returns {decision, explanation, flags, needs_dialog}. `flags` is the
    local-model argv tail, or None when the check says the load cannot fit.
    Only a real shortfall beyond the controller's switch tolerance asks the
    owner to choose; every other outcome is a direct `switch --yes`.
    """
    decision, explanation = decide_autocheck(check)
    if decision == "block":
        return {"decision": decision, "explanation": explanation,
                "flags": None, "needs_dialog": False,
                "make_room": make_room_offer(check)}
    flags = ["switch", model_id, "--yes"]
    if decision in ("prompt-free", "prompt-choice"):
        # Owner decision 2026-12-14: one click makes room automatically.
        flags.append("--free-vram")
    return {"decision": decision, "explanation": explanation,
            "flags": flags, "needs_dialog": False,
            "make_room": False}


# --------------------------------------------------------------------------
# ES3 favorites, search, placement and explicit actions (pure, testable)

def load_favorites(path=FAVORITES_PATH):
    """Pinned model ids in owner order; missing/corrupt state means none."""
    document = load_json(path)
    rows = document.get("ids") if isinstance(document, dict) else None
    if not isinstance(rows, list):
        return []
    favorites = []
    for model_id in rows:
        if isinstance(model_id, str) and model_id and model_id not in favorites:
            favorites.append(model_id)
    return favorites


def save_favorites(ids, path=FAVORITES_PATH):
    """Atomically persist the pinned ids; failure keeps the old menu state."""
    ordered = []
    for model_id in ids or []:
        if isinstance(model_id, str) and model_id and model_id not in ordered:
            ordered.append(model_id)
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps({"schema": 1, "ids": ordered}, indent=1))
        os.replace(temporary, target)
    except OSError:
        return ordered
    return ordered


def toggle_favorite(model_id, favorites, path=FAVORITES_PATH):
    """Pin or unpin one model id and persist it; returns the new order."""
    if not isinstance(model_id, str) or not model_id:
        return list(favorites or [])
    current = [m for m in (favorites or []) if isinstance(m, str)]
    if model_id in current:
        current = [m for m in current if m != model_id]
    else:
        current.append(model_id)
    return save_favorites(current, path)


def filter_models(models, query):
    """Case-insensitive AND search over label, id, engine, served id and
    aliases. An empty query returns every row unchanged (registry order)."""
    rows = [m for m in (models or []) if isinstance(m, dict) and m.get("id")]
    text = " ".join(str(query or "").split()).casefold()
    if not text:
        return rows
    terms = text.split()
    matches = []
    for model in rows:
        haystack = " ".join(str(part) for part in (
            model.get("label"), model.get("id"), model.get("engine"),
            model.get("served"), " ".join(model.get("aliases") or []),
        ) if part).casefold()
        if all(term in haystack for term in terms):
            matches.append(model)
    return sorted(matches, key=lambda m: (
        str(m.get("label") or "").casefold(), str(m.get("id"))))


def ordered_model_sections(models, loaded_ids, favorites):
    """ES3 order: running workloads first, then pinned favorites, then the
    remaining rows grouped by engine. No row is rendered twice, so a pinned
    resident appears once (in Running now), and pinning never hides a model
    from search."""
    rows = [m for m in (models or []) if isinstance(m, dict) and m.get("id")]
    loaded = set(loaded_ids or ())
    pinned_order = {model_id: index
                    for index, model_id in enumerate(favorites or [])}
    running = [m for m in rows if m["id"] in loaded]
    pinned = [m for m in rows if m["id"] in pinned_order and m["id"] not in loaded]
    pinned.sort(key=lambda m: (pinned_order[m["id"]],
                               str(m.get("label") or "").casefold()))
    shown = loaded | set(pinned_order)
    rest = [m for m in rows if m["id"] not in shown]
    return running, pinned, grouped_models(rest)


def _int_arg(args, names):
    """First integer value for any of `names`, including explicit 0."""
    if not isinstance(args, list):
        return None
    for index, token in enumerate(args):
        if not isinstance(token, str):
            continue
        name, sep, inline = token.partition("=")
        if name not in names:
            continue
        value = inline if sep else (args[index + 1] if index + 1 < len(args) else "")
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
    return None


def placement_label(entry, loaded):
    """Honest static placement: GPU, split (some layers off the card), CPU or
    unloaded. Only arguments can prove CPU/split; vram_mib alone proves GPU."""
    if not loaded:
        return "unloaded"
    if not isinstance(entry, dict):
        return "unknown"
    args = entry.get("args") if isinstance(entry.get("args"), list) else []
    layers = _int_arg(args, {"-ngl", "--n-gpu-layers", "--gpu-layers"})
    if layers == 0:
        return "CPU"
    if isinstance(layers, int) and 0 < layers < 99:
        return "split"
    if any(str(a) in {"--cpu", "--no-gpu"} for a in args):
        return "CPU"
    fit = next((str(a).partition("=")[2] or
                (args[index + 1] if index + 1 < len(args) else "")
                for index, a in enumerate(args)
                if str(a).partition("=")[0] == "--fit"), "")
    if str(fit).strip().lower() not in {"", "off", "false", "0", "no"}:
        return "split"
    if isinstance(entry.get("vram_mib"), (int, float)) and entry["vram_mib"] > 0:
        return "GPU"
    return "unknown"


def waiting_note(model_id, tickets=(), gate=None):
    """Why a model is waiting: its deferred tickets and the shared gate queue.

    Pure text for the row tooltip; empty when nothing is waiting."""
    notes = []
    for ticket in tickets or []:
        if not isinstance(ticket, dict) or ticket.get("model") != model_id:
            continue
        if ticket.get("status") not in {"queued", "running"}:
            continue
        detail = (ticket.get("note") or ticket.get("detail")
                  or ticket.get("status"))
        created = ticket.get("created")
        waited = ""
        if isinstance(created, (int, float)) and created > 0:
            minutes = int(max(0, time.time() - created) // 60)
            waited = f" ({minutes}m)"
        notes.append(f"Deferred load{waited}: {detail}")
    queued = (gate or {}).get("queued") if isinstance(gate, dict) else 0
    if isinstance(queued, int) and queued > 0:
        notes.append(f"{queued} request(s) waiting at local-admit")
    return "\n".join(notes)


def replacement_plan(selected_id, replacement_id, models, loaded_ids):
    """Explicit Replace selected: swap out exactly one resident.

    This calls the controller's atomic `replace <id> --from <resident>` verb.
    It never falls back to `switch`: another resident is never evicted just
    because this one could not be replaced.
    """
    rows = {m["id"]: m for m in (models or [])
            if isinstance(m, dict) and m.get("id")}
    target = rows.get(replacement_id)
    selected = rows.get(selected_id)
    if target is None:
        return {"steps": [], "error": "unknown replacement model"}
    if selected is None:
        return {"steps": [], "error": "unknown selected model"}
    if target.get("enabled") is False:
        return {"steps": [], "error": "replacement is disabled"}
    if replacement_id in set(loaded_ids or ()):
        return {"steps": [], "error": "replacement is already resident"}
    return {"steps": [["replace", replacement_id, "--from", selected_id,
                       "--yes"]],
            "replace_all": False,
            "note": f"Replaces only {selected_id}; every other resident stays."}


def run_alone_plan(model_id):
    """Explicit Run alone: the controller's atomic `run-alone` verb stops
    every other resident and keeps this one. No stop-all side effects on
    media servers, and no separate chained commands."""
    return [["run-alone", model_id, "--yes"]]


def recent_error_lines(path=TRAY_LOG, limit=5):
    """Tail of the tray action log that looks like a failure, newest last."""
    try:
        lines = Path(path).read_text(errors="replace").splitlines()
    except OSError:
        return []
    pattern = re.compile(r"\b(error|failed|failure|refusing|traceback|exception)\b",
                         re.IGNORECASE)
    hits = [line.strip() for line in lines
            if line.strip() and pattern.search(line)]
    return hits[-limit:] if limit > 0 else []



# --------------------------------------------------------------------------
# Bounded observations

def http_json(url, key=None, timeout=HEALTH_TIMEOUT_S):
    """Return a dict body, a small {'_http': 200} shim, or None. Never raises."""
    request = urllib.request.Request(url)
    if key:
        request.add_header("Authorization", "Bearer " + key)
    try:
        with OPENER.open(request, timeout=timeout) as response:
            raw = response.read(65536)
            status = response.status
    except (urllib.error.URLError, OSError, ValueError):
        return None
    if not raw:
        return {"_http": status}
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        return {"_http": status}
    return body if isinstance(body, dict) else {"_http": status}


def read_backend_key():
    try:
        return KEY_FILE.read_text().strip() or None
    except OSError:
        return None


def read_unit_states(units):
    """One bounded systemctl call for every registry unit."""
    units = [unit for unit in dict.fromkeys(units or []) if unit]
    if not units:
        return {}
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", "--property=Id,ActiveState", *units],
            capture_output=True, text=True, timeout=UNIT_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    return parse_systemctl_show(result.stdout)


def effective_ports(models, unit_states=None, active_doc=None):
    """Ports worth probing for live state, in priority order.

    `local-model add` residents serve on a secondary port recorded in the
    ports state, not their registry port; the active unit's own effective
    port (multi-load residents, maya's 8080) comes first, the active-doc
    hint row next, and the primary 18080 stays the fallback."""
    if unit_states is None:
        unit_states = read_unit_states([m.get("unit") for m in models])
    if active_doc is None:
        active_doc = load_json(ACTIVE)
    secondary_ports = read_secondary_ports()
    ports = []
    for model in models:
        if (isinstance(unit_states, dict)
                and unit_states.get(model.get("unit"), {}).get("ActiveState") in ACTIVE_STATES
                and isinstance(model.get("port"), int)):
            port = effective_row_port(model, secondary_ports)
            if isinstance(port, int) and port not in ports:
                ports.append(port)
    hint_row = next((m for m in models if isinstance(active_doc, dict)
                     and m.get("id") == active_doc.get("id")), None)
    if hint_row and isinstance(hint_row.get("port"), int):
        port = effective_row_port(hint_row, secondary_ports)
        if isinstance(port, int) and port not in ports:
            ports.append(port)
    if MODEL_PORT not in ports:
        ports.append(MODEL_PORT)
    return ports


def enrich_backend(health, port):
    """Top up a terse /health (e.g. NInfer/llama.cpp status only) with the
    engine's own /props, /stats or /v1/models context and served id."""
    if not isinstance(health, dict) or not isinstance(port, int):
        return health
    merged = dict(health)
    if _health_context(merged) and _served_id(merged):
        return merged
    key = read_backend_key()
    for path in ("/props", "/stats", "/v1/models"):
        if _health_context(merged) and _served_id(merged):
            break
        doc = http_json(f"http://127.0.0.1:{port}{path}", key=key,
                        timeout=HEALTH_TIMEOUT_S)
        if not isinstance(doc, dict):
            continue
        if not _health_context(merged):
            value = _health_context(doc)
            if value:
                merged["context_length"] = value
        if not _served_id(merged):
            value = _served_id(doc)
            if value:
                merged["model"] = value
    return merged


def probe_state(models, unit_states=None):
    """Ground truth for the header: units first, then the backend."""
    ports = effective_ports(models, unit_states)
    active_doc = load_json(ACTIVE)
    secondary_ports = read_secondary_ports()
    health = None
    health_port = None
    for port in ports[:3]:
        health = http_json(f"http://127.0.0.1:{port}/health",
                           timeout=HEALTH_TIMEOUT_S)
        if health:
            health_port = port
            break
    if health and health_port:
        health = enrich_backend(health, health_port)
    status_doc = None
    if (health and health.get("service") == "basalt"
            and not (_health_context(health) and _served_id(health))):
        # Basalt /health normally has both; a partial/older response is topped up here.
        status_doc = http_json(f"http://127.0.0.1:{MODEL_PORT}/v1/status",
                               key=read_backend_key(), timeout=STATUS_TIMEOUT_S)
    state = parse_active_state(active_doc, models, unit_states, health, status_doc)
    # Maya reports its live speed on /metrics; surface it in the header.
    row = next((m for m in models if m.get("id") == state.get("id")), None)
    if row and row.get("engine") == "maya" and state.get("loaded"):
        port = effective_row_port(row, secondary_ports)
        if isinstance(port, int):
            metrics = http_json(f"http://127.0.0.1:{port}/metrics", timeout=3)
        speed = None
        if isinstance(metrics, dict):
            now = (metrics.get("tiers") or {}).get("now") or {}
            speed = now.get("tok_s")
        if isinstance(speed, (int, float)) and speed > 0:
            state["tok_s"] = speed
    return state


# --------------------------------------------------------------------------
# Tray application

MIDNIGHT = """
/* Neon-on-navy skin drawn from the engine-switcher app icon: tile
   #293965>#0b102b, edge #6275af, ice #388cff>#39e5ff>#8dffe1, iris
   #ffabf5>#be8aff>#6565ff. Style only — widgets and layout unchanged. */
QDialog, QMessageBox { background:#0d1530; }
QMenu { background:#101a38; border:1px solid rgba(98,117,175,0.55);
    border-radius:10px; padding:4px; }
QScrollArea, QScrollArea > QWidget > QWidget, QTabWidget::pane { background:#0d1530; border:none; }
QFrame#gateStrip, QFrame#teamCard {
    background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1a2749, stop:1 #131d3c);
    border:1px solid rgba(98,117,175,0.4); border-radius:10px; padding:6px;
}
QTabBar::tab, QToolButton { padding:10px; background:#0d1530; border:none; border-radius:8px; }
QTabBar::tab:selected, QToolButton:hover, QToolButton:focus { background:#173757; color:#39e5ff; }
QTabBar::tab:selected { border-bottom:2px solid #39e5ff; }
QToolButton:disabled { color:#b0bfdc; }
QWidget { color:#f1f5ff; font-size:15px; }
QLabel#brand { font-size:19px; font-weight:bold; color:#ffffff; }
QLabel#hint { color:#b0bfdc; font-size:13px; }
QPushButton, QComboBox, QLineEdit {
    background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1d2c52, stop:1 #162244);
    border:1px solid rgba(98,117,175,0.45); border-radius:9px; padding:10px 15px;
}
QPushButton:hover, QComboBox:hover, QLineEdit:hover {
    background:#173757; border-color:#39e5ff; color:#39e5ff;
}
QPushButton:pressed { background:#12203f; }
QComboBox QAbstractItemView {
    background:#101a38; border:1px solid rgba(98,117,175,0.55);
    selection-background-color:#173757; selection-color:#39e5ff; outline:none;
}
QPushButton#primary {
    background:qlineargradient(x1:0, y1:0, x2:1, y2:0.35, stop:0 #388cff, stop:0.6 #39e5ff, stop:1 #8dffe1);
    color:#060b22; font-weight:bold; border:1px solid transparent;
}
QPushButton#primary:hover { border:1px solid #8dffe1; }
QPushButton:disabled, QPushButton#primary:disabled {
    background:#1b2949; color:#8898bc; border:1px solid transparent;
}
QMenu::item { padding:10px 15px; border-radius:7px; background:transparent; color:#f1f5ff; }
QMenu::item:selected { background:#173757; color:#39e5ff; }
QMenu::separator { height:1px; background:rgba(98,117,175,0.35); margin:4px 8px; }
QWidget:focus { border:1px solid #be8aff; }
QTableWidget { background:#0e1734; border:1px solid rgba(98,117,175,0.35); border-radius:10px;
    selection-background-color:#173757; selection-color:#39e5ff; }
QTableWidget::item { padding:6px; border-bottom:1px solid rgba(98,117,175,0.16); }
QTableWidget::item:hover { background:#13224a; }
QHeaderView::section {
    background:qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #1c2c54, stop:1 #152246);
    color:#b0bfdc; border:none; border-bottom:1px solid rgba(57,229,255,0.35);
    padding:10px; font-weight:bold;
}
QProgressBar { background:#1b2949; border:none; border-radius:4px; max-height:6px; }
QProgressBar::chunk {
    background:qlineargradient(x1:0, y1:0, x2:1, y2:0.4, stop:0 #388cff, stop:0.65 #39e5ff, stop:1 #8dffe1);
    border-radius:4px;
}
QProgressBar#gpu::chunk {
    background:qlineargradient(x1:0, y1:0, x2:1, y2:0.4, stop:0 #ffabf5, stop:0.45 #be8aff, stop:1 #6565ff);
    border-radius:4px;
}
QScrollBar:vertical { background:transparent; width:10px; margin:2px; }
QScrollBar::handle:vertical { background:rgba(98,117,175,0.45); border-radius:5px; min-height:30px; }
QScrollBar::handle:vertical:hover { background:rgba(57,229,255,0.6); }
QScrollBar:horizontal { background:transparent; height:10px; margin:2px; }
QScrollBar::handle:horizontal { background:rgba(98,117,175,0.45); border-radius:5px; min-width:30px; }
QScrollBar::handle:horizontal:hover { background:rgba(57,229,255,0.6); }
QScrollBar::add-line, QScrollBar::sub-line { width:0; height:0; }
"""


def build_tray_menu(menu, open_models, settings, quit_tray):
    menu.addAction("Models…").triggered.connect(lambda: open_models())
    menu.addAction("Settings…").triggered.connect(settings)
    menu.addSeparator()
    menu.addAction("Quit Engine Switcher").triggered.connect(quit_tray)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Local Models")
    app.setQuitOnLastWindowClosed(False)
    runtime = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.RuntimeLocation)
    lock = QLockFile(str(Path(runtime) / "local-model-tray.lock"))
    if not lock.tryLock(0):
        return 0
    icons = Path.home() / ".local/share/icons/hicolor/scalable/apps"
    app.setDesktopFileName("local-model-tray")
    app.setWindowIcon(QIcon(str(icons / "engine-switcher.svg")))
    icon = QIcon(str(icons / "engine-switcher-tray.svg"))
    if icon.isNull():
        image = QPixmap(64, 64)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setBrush(QColor("#5294e2"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(2, 2, 60, 60, 12, 12)
        painter.setPen(QColor("white"))
        painter.setFont(QFont("sans-serif", 23, QFont.Weight.Bold))
        painter.drawText(image.rect(), Qt.AlignmentFlag.AlignCenter, "AI")
        painter.end()
        icon = QIcon(image)
    tray = QSystemTrayIcon(icon, app)
    tray.setToolTip("Local Models — click to switch")
    menu = QMenu()
    menu.setStyleSheet(MIDNIGHT)
    switcher = QProcess(app)
    stopper = QProcess(app)
    stopper.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
    # ES3: an action outlives the tray icon; the app quits only after it.
    quit_state = {"pending": False}

    try:
        TRAY_LOG.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    def log_unload(message):
        try:
            with TRAY_LOG.open("a") as handle:
                handle.write(message.rstrip() + "\n")
        except OSError:
            pass

    def read_process_output(process):
        """Process stdout, tolerating a QProcess already destroyed at quit."""
        try:
            return bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        except RuntimeError:
            return ""

    def command_output(process):
        return read_process_output(process).strip()

    def notify(title, body):
        tray.showMessage(title, body[:MESSAGE_LIMIT])

    def busy():
        if stopper.state() != QProcess.ProcessState.NotRunning:
            tray.showMessage("Local Models", "An action is already running.")
            return True
        return False

    def start_action(arguments, title):
        stopper.setProperty("unload_title", title)
        stopper.start("/usr/bin/python3", [LOCAL_MODEL, *arguments])

    def start_unload(arguments, title):
        if busy():
            return
        start_action(list(arguments), title)

    def hide_tray():
        """ES3: an action outlives the icon. The process keeps running and the
        app quits only once the current action has finished."""
        quit_state["pending"] = True
        tray.hide()
        if stopper.state() == QProcess.ProcessState.NotRunning:
            app.quit()
            return
        try:
            TRAY_LOG.open("a").write("tray hidden; finishing the current action before exit\n")
        except OSError:
            pass

    def unload_all():
        answer = QMessageBox.question(
            None, "Unload all models",
            "Stop registered models, including verified external servers, and "
            "release idle ComfyUI/Maestro weights? Finish other chats first. "
            "Visual servers stay open. Busy visual jobs and unrelated apps are left alone.")
        if answer != QMessageBox.StandardButton.Yes:
            return
        start_unload(["stop-all", "--yes"], "Unload all models")

    def unload_one(model_id, label):
        answer = QMessageBox.question(
            None, f"Unload {truncate_label(label)}",
            f"Stop {model_id} and unload its model from memory?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        start_unload(["stop", model_id, "--yes"], f"Unload {model_id}")

    def unload_discovered(pid, label):
        """Stop an engine the registry does not know (deep scan's targeted
        pass): it ends the VRAM holder and its server wrapper."""
        if not isinstance(pid, int):
            return
        answer = QMessageBox.question(
            None, "Stop engine",
            f"Stop {truncate_label(label)}?\n\nThis ends the process holding "
            "its VRAM (it is not in the models list).")
        if answer != QMessageBox.StandardButton.Yes:
            return
        start_unload(["scan", "--yes", "--only-pid", str(pid)], f"Stop {label}")

    def add_model(model_id):
        # Explicit coexistence path, never the default row click.
        # `local-model add` runs the fit gate itself and refuses with a clear
        # message before touching anything; the refusal surfaces here.
        start_unload(["add", model_id, "--yes"], f"Add {model_id}")

    def add_prompt():
        """Opt-in multi-load: choose a model to place beside the resident."""
        if busy():
            return
        entries = [m for m in registry_models(load_json(REGISTRY) or {})
                   if m.get("enabled")]
        if not entries:
            tray.showMessage("Local Models", "No enabled models to add.")
            return
        labels = [m["label"] for m in entries]
        choice, ok = QInputDialog.getItem(
            None, "Add alongside", "Model to load beside the resident:",
            labels, 0, False)
        if not ok:
            return
        add_model(entries[labels.index(choice)]["id"])

    def unload_done(code, status):
        output = command_output(stopper)
        title = stopper.property("unload_title") or "Unload"
        outcome = unload_outcome(code, output)
        log_unload(f"{title}: exit {code}\n{output}")
        if outcome == "ok":
            notify("Local Models", output or f"{title}: done.")
        elif outcome == "partial":
            notify("Local Models — partly unloaded",
                   (output or "Some engines were skipped.") +
                   "\n\nSkipped engines were unreachable or busy; the rest completed.")
        else:
            notify(f"Local Models — {title.lower()} failed",
                   output or f"{title}: exit {code}")
        # The rows and tooltip must reflect the freed (or restarted) VRAM
        # on the next menu open without waiting for the next 12 s tick.
        refresh_tooltip()
        if quit_state["pending"]:
            QTimer.singleShot(1200, app.quit)

    stopper.finished.connect(unload_done)
    stopper.errorOccurred.connect(
        lambda error: tray.showMessage("Local Models", stopper.errorString()))

    def switch():
        # KDE may send two Trigger events for a single double-click.
        if switcher.state() != QProcess.ProcessState.NotRunning:
            return
        switcher.start("/usr/bin/python3", [
            str(HOME / ".local/bin/local-model-switcher")])

    def launch(program, arguments):
        if not QProcess.startDetached(program, arguments):
            tray.showMessage("Local Models", f"Could not launch {program}.")

    switcher.errorOccurred.connect(
        lambda error: tray.showMessage("Local Models", switcher.errorString()))

    # The memory pre-check runs in its own process and never waits on the UI
    # thread (ES3). Only one check is in flight; a click on another row is
    # coalesced to the newest request and the stale result is discarded.
    checker = QProcess(app)
    check_state = {"model": None, "label": None, "in_flight": False,
                   "latest": None}

    def apply_switch_plan(model_id, label, plan):
        if plan["decision"] == "block":
            choice = ask_block_choice(plan)
            if choice == "make-room":
                start_unload(make_room_arguments(model_id),
                             f"Make room for {model_id}")
            elif choice == "review":
                review_memory()
            elif choice == "queue":
                start_unload(["switch", model_id, "--yes", "--queue"],
                             f"Queue {model_id}")
            return
        flags = plan["flags"]
        if plan.get("needs_dialog") or "--free-vram" in flags:
            notify("Local Models",
                   plan.get("explanation")
                   or f"Making room and loading {truncate_label(label)}…")
        start_unload(flags, f"Switch to {truncate_label(label)}")

    def launch_check(model_id, label):
        check_state.update(model=model_id, label=label,
                           in_flight=True, latest=None)
        checker.start("/usr/bin/python3", [LOCAL_MODEL,
                                           "freevram", "check", model_id, "--json"])

    def check_done(code, status):
        model_id = check_state["model"]
        label = check_state["label"]
        output = read_process_output(checker)
        check_state["in_flight"] = False
        latest = check_state["latest"]
        if latest:
            # Newest click wins; this older answer is stale and discarded.
            check_state["latest"] = None
            launch_check(*latest)
            return
        check = None
        if code == 0:
            try:
                check = json.loads(output.strip())
            except ValueError:
                check = None
        if not isinstance(model_id, str) or not model_id:
            return
        apply_switch_plan(model_id, label or model_id,
                          switch_plan(model_id, check))

    checker.finished.connect(check_done)

    def request_autocheck(model_id, label):
        """Row click on an unloaded model: switch straight to it.

        Owner decision 2026-12-06: one click must load the model, replacing
        any resident. Pre-check (WI-3) only decides whether a dialog is
        needed: "block" -> information dialog, no action; prompt-free /
        prompt-choice -> recommendation-first three-button dialog; anything
        else (fits, or a small gap inside the switch tolerance, or a failed
        check) -> `local-model switch <id> --yes` immediately through the
        tray's own stopper process. The check is asynchronous (ES3), repeat
        clicks on the same row coalesce, and a newer click supersedes an
        older in-flight check.
        """
        if busy():
            return
        if check_state["in_flight"]:
            if check_state["model"] == model_id:
                notify("Local Models", "This model is already being checked.")
                return
            check_state["latest"] = (model_id, label)
            return
        launch_check(model_id, label)

    # --- desktop widget (tray tooltip): live accuracy between menu opens ---
    # Owner request 2026-12-05: the tooltip is the widget the owner watches;
    # it must show the loaded model and its speed (when the engine reports
    # one) and must not go stale after loads/unloads done outside the menu.
    # A helper process probes state (bounded, no Qt) every REFRESH_INTERVAL_S.

    REFRESH_INTERVAL_S = 12000  # ms

    def apply_tooltip(state):
        tray.setToolTip(tooltip_text(state))

    def review_memory():
        launch("/usr/bin/python3", [
            str(HOME / ".agents/scripts/adaptive-inference/memory_view.py")])

    refresher = QProcess(app)
    refresher.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

    # systemd truth for the multi-resident count runs in a separate process;
    # the GUI thread never waits on systemctl (ES3 no blocking probes).
    units_probe = QProcess(app)
    units_cache = {"states": None, "pending": None}

    def request_units(units):
        wanted = [unit for unit in dict.fromkeys(units or []) if unit]
        if units_probe.state() != QProcess.ProcessState.NotRunning:
            units_cache["pending"] = wanted
            return
        if not wanted:
            units_cache["states"] = {}
            return
        units_probe.start("systemctl", [
            "--user", "show", "--property=Id,ActiveState", *wanted])

    def units_done(code, status):
        pending = units_cache.get("pending")
        units_cache["pending"] = None
        if code != 0:
            units_cache["states"] = None  # unknown: only the probed row counts
        else:
            text = read_process_output(units_probe)
            units_cache["states"] = parse_systemctl_show(text)
        if pending is not None:
            request_units(pending)

    units_probe.finished.connect(units_done)

    def refresh_tooltip():
        if refresher.state() != QProcess.ProcessState.NotRunning:
            return  # a probe is already in flight; skip this tick
        refresher.start("/usr/bin/python3",
                        [str(HOME / ".local/bin/local-model-tray-state")])

    def refresh_done(code, status):
        output = read_process_output(refresher)
        try:
            state = json.loads(output.strip().splitlines()[-1])
        except (ValueError, IndexError, AttributeError):
            return  # keep the previous tooltip; a failed probe is not an update
        # The probe names the primary resident; count the others from the
        # last asynchronous systemd answer so the widget shows a multi-load
        # session between menu opens without blocking this slot.
        try:
            rows = registry_models(load_json(REGISTRY) or {})
            state["co_loaded"] = max(
                0, len(loaded_model_ids(rows, units_cache["states"], state)) - 1)
        except Exception:
            pass
        freevram_state["data"] = state
        apply_tooltip(state)
        try:
            rows, _pending = read_queue()
            for ticket in rows:
                if (ticket.get("status") in {"completed", "failed", "expired"}
                        and not ticket.get("notified")):
                    ticket["notified"] = True
                    ok = ticket.get("status") == "completed"
                    notify(f'Deferred load {"done" if ok else "not started"}',
                           f'{ticket.get("model")}: {ticket.get("detail") or ticket.get("status")}')
            if rows != read_queue()[0]:
                QUEUE_PATH.write_text(json.dumps({"schema": 1, "tickets": rows}, indent=1))
        except OSError:
            pass

    refresher.finished.connect(refresh_done)
    refresh_timer = QTimer(app)
    refresh_timer.setInterval(REFRESH_INTERVAL_S)
    refresh_timer.timeout.connect(refresh_tooltip)
    refresh_timer.start()
    QTimer.singleShot(1500, refresh_tooltip)

    # Latest tray-state output feeds the Free VRAM rows; the 12 s probe
    # (and the refresh after every stop/start action, see unload_done)
    # keeps them current without a second timer.
    freevram_state = {"data": None}

    def cached_view():
        """Registry rows plus the last asynchronously probed state. This is
        the ONLY input to the menu: opening it never runs systemctl, HTTP or
        a CLI subprocess (ES3: no blocking menu probes)."""
        models = registry_models(load_json(REGISTRY))
        data = freevram_state.get("data")
        data = data if isinstance(data, dict) else None
        state = dict(data) if data else {
            "id": None, "label": None, "engine": None,
            "context": None, "loaded": False, "status": "none"}
        loaded = loaded_model_ids(models, units_cache["states"], state)
        return models, loaded, data

    def choose_entry(entries, title, prompt):
        if not entries:
            return None
        labels = [f'{m["label"]} ({m["id"]})' for m in entries]
        choice, ok = QInputDialog.getItem(
            None, title, prompt, labels, 0, False)
        if not ok:
            return None
        return entries[labels.index(choice)]

    def add_model_row(target, entry, loaded, loaded_ids, favorites, tickets,
                      gate, secondary_ports):
        placement = placement_label(entry, loaded)
        pinned = entry["id"] in favorites
        action = target.addAction(menu_row_label(
            entry, loaded, favorite=pinned, placement=placement))
        action.setEnabled(entry["enabled"])
        tooltip = entry.get("notes", "")
        tooltip = (tooltip + "\n\n" if tooltip else "") + \
            f"Placement: {placement}"
        if loaded and entry["enabled"]:
            tooltip += "\n\nClick to stop this model and unload it from memory."
            port = effective_row_port(entry, secondary_ports)
            if isinstance(port, int) and port != entry.get("port"):
                tooltip += f"\nServing on 127.0.0.1:{port}."
        elif not loaded and entry["enabled"] and loaded_ids:
            other = ", ".join(sorted(loaded_ids))
            tooltip += f"\n\nClick to unload {other} and load this model in its place."
        wait = waiting_note(entry["id"], tickets, gate)
        if wait:
            tooltip += "\n\n" + wait
        action.setToolTip(tooltip)
        if row_click_action(loaded, bool(loaded_ids)) == "unload":
            action.triggered.connect(
                lambda checked=False, mid=entry["id"],
                       text=entry["label"]: unload_one(mid, text))
        else:
            action.triggered.connect(
                lambda checked=False, mid=entry["id"],
                       text=entry["label"]: request_autocheck(mid, text))

    def favorite_prompt(models):
        if not models:
            notify("Local Models", "No models to pin.")
            return
        favorites = load_favorites()
        labels = [("★ " if m["id"] in favorites else "    ")
                  + f'{m["label"]} ({m["id"]})' for m in models]
        choice, ok = QInputDialog.getItem(
            None, "Pin or unpin a model",
            "Pinned rows appear first and stay searchable:", labels, 0, False)
        if not ok:
            return
        entry = models[labels.index(choice)]
        updated = toggle_favorite(entry["id"], favorites)
        state = "Pinned" if entry["id"] in updated else "Unpinned"
        notify("Local Models", f'{state} {entry["label"]}.')

    def replace_prompt(models, loaded_ids):
        if not loaded_ids:
            notify("Local Models", "Nothing is loaded to replace.")
            return
        residents = [m for m in models if m["id"] in loaded_ids]
        selected = choose_entry(residents, "Replace selected",
                                "Resident to replace:")
        if selected is None:
            return
        targets = [m for m in models
                   if m.get("enabled") and m["id"] not in loaded_ids]
        replacement = choose_entry(
            targets, "Replace selected",
            f"Load instead of {selected['label']}:")
        if replacement is None:
            return
        plan = replacement_plan(selected["id"], replacement["id"],
                                models, loaded_ids)
        if plan.get("error"):
            notify("Local Models", plan["error"])
            return
        steps = "\n".join("local-model " + " ".join(args)
                          for args in plan["steps"])
        answer = QMessageBox.question(
            None, "Replace selected",
            f"{plan['note']}\n\n{steps}\n\nContinue?")
        if answer != QMessageBox.StandardButton.Yes:
            return
        start_unload(plan["steps"][0],
                     f'Replace {selected["id"]} with {replacement["id"]}')

    def run_alone_prompt(models, loaded_ids):
        targets = [m for m in models
                   if m.get("enabled") and m["id"] not in loaded_ids]
        entry = choose_entry(targets, "Run alone",
                             "Model to run by itself:")
        if entry is None:
            return
        answer = QMessageBox.question(
            None, "Run alone",
            f'Stop every other resident model and keep {entry["id"]} as the '
            'only one?\n\nOnly registered residents are stopped; media '
            'servers, desktop apps and unsaved work are untouched.')
        if answer != QMessageBox.StandardButton.Yes:
            return
        start_unload(run_alone_plan(entry["id"])[0],
                     f'Run {entry["id"]} alone')

    def populate(menu):
        """Build the separate management window from the cached observation."""
        models, loaded_ids, data = cached_view()
        favorites = load_favorites()
        tickets, pending = read_queue()
        secondary_ports = read_secondary_ports()
        admission = (data or {}).get("admission") if isinstance(data, dict) else None
        state = dict(data) if data else {
            "id": None, "label": None, "engine": None,
            "context": None, "loaded": False, "status": "none"}
        # Refresh cached truth in the background for the NEXT open; nothing
        # below waits for systemctl, the controller or the gate.
        request_units([m.get("unit") for m in models])
        refresh_tooltip()
        # Discovered engines (owner request 2026-12-06): anything running
        # outside the registry gets a read-only stop row under Running now.
        discovered = [d for d in ((data or {}).get("discovered") or [])
                      if isinstance(d, dict)]
        if not state.get("id") and discovered:
            d0 = discovered[0]
            state["id"] = f"discovered:{d0.get('pid')}"
            state["engine"] = d0.get("engine")
            state["status"] = "discovered"
        state["co_loaded"] = max(0, len(loaded_ids) - 1)
        header_text = (format_header(state) if data is not None
                       else "Local Models — reading state…")
        header_text = append_gate_header(header_text, None, admission)
        menu.addSection("Running now")
        header = menu.addAction(header_text)
        header.setEnabled(False)
        header_font = header.font()
        header_font.setBold(True)
        header.setFont(header_font)
        header.setToolTip("Derived from the last background probe: systemd, "
                          "active.json, the backend health probe and the "
                          "local-admit control API. Opening the menu never "
                          "blocks on these.")
        gate = gate_fields(None, admission)
        running, _, _ = ordered_model_sections(
            models, loaded_ids, favorites)
        menu.addSeparator()
        if pending:
            for ticket in tickets:
                if ticket.get("status") not in {"queued", "running"}:
                    continue
                wait = int(max(0, time.time() - float(ticket.get("created") or 0)) // 60)
                label = (f'Waiting: {ticket.get("model")} · {ticket.get("mode")} · '
                         f'{"running" if ticket.get("status") == "running" else f"{wait}m"}'
                         + (f' · {ticket.get("note")}' if ticket.get("note") else ""))
                action = menu.addAction(truncate_label(label))
                action.setToolTip("Click to cancel this deferred load")
                action.triggered.connect(
                    lambda checked=False, ticket_id=ticket.get("id"):
                        start_unload(["queue", "clear", str(ticket_id), "--yes"],
                                     "Cancel deferred load"))
            retry = menu.addAction("Retry deferred loads now")
            retry.triggered.connect(
                lambda checked=False: start_unload(["queue", "run", "--yes"],
                                                   "Retry deferred loads"))
        for row in discovered:
            engine = row.get("engine_label") or row.get("engine") or "unknown"
            parts = [str(engine)]
            if row.get("model"):
                parts.append(str(row["model"]))
            if isinstance(row.get("mib"), (int, float)):
                parts.append(f"{int(row['mib'])} MiB")
            if isinstance(row.get("tok_s"), (int, float)):
                parts.append(f"{row['tok_s']:.1f} tok/s")
            label = " — ".join(parts)
            action = menu.addAction(truncate_label(label))
            if row.get("report_only") or engine == "unknown":
                action.setToolTip("Review memory use without interrupting this process.")
                action.triggered.connect(review_memory)
                continue
            action.setToolTip(
                f"pid {row.get('pid')}"
                + (f", serving on 127.0.0.1:{row['port']}" if row.get("port") else "")
                + "\nClick to stop this engine and free its VRAM "
                  "(local-model scan --yes --only-pid)")
            action.triggered.connect(
                lambda checked=False, pid=row.get("pid"), text=label:
                    unload_discovered(pid, text))
        covered = bool(state.get("id")) and state["id"] in loaded_ids and any(
            entry["id"] == state["id"] and entry["enabled"] for entry in models)
        if (state.get("id")
                and state.get("status") in {"active", "starting", "unmanaged"}
                and not covered):
            label = state.get("label") or state["id"]
            unload = menu.addAction(f"Unload {truncate_label(label)}")
            unload.setToolTip(
                f"Run local-model stop {state['id']} --yes (does not kill the port)")
            unload.triggered.connect(
                lambda checked=False, mid=state["id"], text=label: unload_one(mid, text))
        for entry in running:
            add_model_row(menu, entry, True, loaded_ids, favorites, tickets,
                          gate, secondary_ports)
        if not running and not discovered and not pending:
            menu.addAction("Nothing loaded — all models idle").setEnabled(False)
        menu.addSeparator()
        menu.addSection("Preferences")
        menu.addAction("Pin or unpin a model…").triggered.connect(
            lambda checked=False: favorite_prompt(models))
        menu.addSeparator()
        # One Teams entry (owner request 2026-12-07): the window shows every
        # team, its models, and one-click batch loading. Keeping team rows out
        # of the menu stops the top of the menu growing with every preset.
        teams_row = menu.addAction("Teams…")
        teams_row.setToolTip("Open the teams window: load a whole co-resident "
                             "team in one batch, or a phase team's brain/pool.")
        teams_row.triggered.connect(
            lambda: launch("/usr/bin/python3",
                           [str(HOME / ".local/bin/local-model-teams")]))
        menu.addAction("Review RAM && VRAM…").triggered.connect(review_memory)
        errors_menu = menu.addMenu("Recent errors")
        errors = recent_error_lines()
        if errors:
            for line in errors:
                row = errors_menu.addAction(truncate_label(line, 100))
                row.setEnabled(False)
        else:
            errors_menu.addAction("No recent errors").setEnabled(False)
        errors_menu.addSeparator()
        errors_menu.addAction("Open tray log").triggered.connect(
            lambda: launch("/usr/bin/xdg-open", [str(TRAY_LOG)]))
        menu.addSeparator()
        # Free VRAM: what outside the managed models holds VRAM right now.
        # Rows come from the cached probe, so they never block the menu.
        menu.addSection("Free VRAM")
        if data is None:
            menu.addAction("Reading state…").setEnabled(False)
        else:
            for row in freevram_rows(data):
                action = menu.addAction(row["label"])
                action.setEnabled(row["enabled"])
                if row["tooltip"]:
                    action.setToolTip(row["tooltip"])
                if row["enabled"] and row["verb"] == "stop":
                    action.triggered.connect(
                        lambda checked=False, name=row["name"]: start_unload(
                            ["freevram", "stop", name, "--yes"],
                            f"Free VRAM ({name})"))
                elif row["enabled"] and row["verb"] == "start":
                    action.triggered.connect(
                        lambda checked=False, name=row["name"]: start_unload(
                            ["freevram", "start", name], f"Restart {name}"))
        refresh_now = menu.addAction("Refresh now")
        refresh_now.setToolTip("Re-probe the loaded model and VRAM holders")
        refresh_now.triggered.connect(lambda checked=False: refresh_tooltip())
        menu.addSeparator()
        # ES3 explicit manual actions, never hidden behind a row click.
        menu.addSection("Tools")
        actions_menu = menu.addMenu("Model actions")
        actions_menu.addAction("Switch to a model…").triggered.connect(
            lambda checked=False: switch_prompt(models, loaded_ids))
        actions_menu.addAction("Replace selected…").triggered.connect(
            lambda checked=False: replace_prompt(models, loaded_ids))
        actions_menu.addAction("Add alongside (never evicts)…").triggered.connect(
            lambda checked=False: add_prompt())
        actions_menu.addAction("Run alone…").triggered.connect(
            lambda checked=False: run_alone_prompt(models, loaded_ids))
        unload = menu.addAction("Unload all models (LLM, ComfyUI, Maestro)")
        unload.setToolTip("Free local-model, ComfyUI and Maestro model memory; busy jobs are skipped")
        unload.triggered.connect(unload_all)
        menu.addSeparator()
        menu.addAction("Capacity / resources…").triggered.connect(
            lambda: launch("/usr/bin/konsole", [
                "--hold", "-e", LOCAL_MODEL, "capacity"]))
        menu.addAction("Open agent chat").triggered.connect(
            lambda: launch("/usr/bin/xdg-open", ["http://127.0.0.1:49374"]))
        menu.addAction("Open live status").triggered.connect(
            lambda: launch("/usr/bin/konsole", [
                "--hold", "-e", "/usr/bin/watch", "--interval", "5", "--no-title",
                str(HOME / ".local/bin/local-model"), "status"]))

    def settings():
        from PyQt6.QtWidgets import QDialog, QVBoxLayout, QTabWidget, QWidget, QToolButton, QScrollArea
        dialog = QDialog()
        dialog.setWindowTitle("Engine Switcher · Settings and tools")
        dialog.resize(720, 510)
        dialog.setStyleSheet(MIDNIGHT)
        tabs = QTabWidget()
        QVBoxLayout(dialog).addWidget(tabs)
        actions = QMenu(dialog)
        populate(actions)
        group = None
        for action in actions.actions():
            if action.isSeparator():
                if not action.text():
                    continue
                page = QWidget()
                group = QVBoxLayout(page)
                group.setAlignment(Qt.AlignmentFlag.AlignTop)
                scroll = QScrollArea()
                scroll.setWidgetResizable(True)
                scroll.setWidget(page)
                tabs.addTab(scroll, action.text())
                continue
            button = QToolButton()
            button.setDefaultAction(action)
            if action.menu():
                button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            group.addWidget(button)
        dialog.exec()

    def switch_prompt(models, loaded_ids):
        targets = [m for m in models
                   if m.get("enabled") and m["id"] not in loaded_ids]
        entry = choose_entry(targets, "Switch model",
                             "Load this model (replaces the resident):")
        if entry is None:
            return
        request_autocheck(entry["id"], entry["label"])

    build_tray_menu(menu, switch, settings, hide_tray)
    def refresh_view():
        request_units([m.get("unit") for m in registry_models(load_json(REGISTRY) or {})])
        refresh_tooltip()

    menu.aboutToShow.connect(refresh_view)
    tray.setContextMenu(menu)
    def activate(reason):
        if reason in (QSystemTrayIcon.ActivationReason.Trigger,
                      QSystemTrayIcon.ActivationReason.DoubleClick):
            switch()

    tray.activated.connect(activate)
    tray.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""One-shot tray state probe: prints the loaded-model state as JSON.

Used by local-model-tray's periodic refresh (the desktop widget must be
accurate between menu opens). Pure helpers from local-model-tray; no Qt
event loop, no display needed. Fails silent (exit 0, no output) on any
probe error so the tray just keeps its previous tooltip.

Discovery (engine guess, served model, live tok/s, sample identity) comes
from the shared adaptive-inference/discovery module, so this probe and the
model widget report the same sample ID. Paths are portable: LOCAL_MODEL_BIN
and LOCAL_MODEL_TRAY override the usual ~/.local/bin locations.
"""
import json
import os
import re
import subprocess
import sys
import urllib.request
from importlib.machinery import SourceFileLoader
from pathlib import Path

VRAM_PROBE_TIMEOUT_S = 5.0
VRAM_UNIT_TIMEOUT_S = 3.0


def _import_discovery():
    """Portable import of the shared sampler (repo, env, agents, XDG)."""
    here = Path(__file__).resolve().parent
    candidates = [here.parent / "adaptive-inference", here / "adaptive-inference"]
    for env in ("ES_ADAPTIVE_DIR", "ES_ADAPTIVE_INFERENCE"):
        if os.environ.get(env):
            candidates.append(Path(os.environ[env]).expanduser())
    candidates.append(Path.home() / ".agents" / "scripts" / "adaptive-inference")
    xdg = os.environ.get("XDG_DATA_HOME")
    candidates.append((Path(xdg) if xdg else Path.home() / ".local/share")
                      / "adaptive-inference")
    for directory in candidates:
        module_path = directory / "discovery.py"
        if module_path.is_file():
            sys.path.insert(0, str(directory))
            import discovery
            return discovery
    return None


def _import_tray():
    """The tray module, from an env override, ~/.local/bin or PATH."""
    candidate = (discovery.command_path("local-model-tray", "LOCAL_MODEL_TRAY")
                 if discovery else None)
    if candidate is None:
        for fallback in (Path.home() / ".local/bin/local-model-tray",
                         Path("/usr/local/bin/local-model-tray"),
                         Path("/usr/bin/local-model-tray")):
            if fallback.is_file():
                candidate = fallback
                break
    return (SourceFileLoader("lmt_probe", str(candidate)).load_module()
            if candidate else None)


def _local_model():
    if discovery:
        found = discovery.command_path("local-model", "LOCAL_MODEL_BIN")
        if found is not None:
            return str(found)
    if os.environ.get("LOCAL_MODEL_BIN"):
        candidate = Path(os.environ["LOCAL_MODEL_BIN"]).expanduser()
        if candidate.is_file():
            return str(candidate)
    for candidate in (Path.home() / ".local/bin/local-model",
                      Path("/usr/local/bin/local-model"),
                      Path("/usr/bin/local-model")):
        if candidate.is_file():
            return str(candidate)
    return "local-model"      # last resort: PATH lookup by the caller


def _import_speeds():
    """The shared passive-speed module (repo checkout, ~/.local/bin, env)."""
    candidates = []
    if os.environ.get("LOCAL_MODEL_SPEEDS_MODULE"):
        candidates.append(Path(os.environ["LOCAL_MODEL_SPEEDS_MODULE"]).expanduser())
    candidates.append(Path(__file__).resolve().parent / "local_model_speeds.py")
    candidates.append(Path.home() / ".local/bin/local_model_speeds.py")
    for candidate in candidates:
        if candidate.is_file():
            try:
                return SourceFileLoader("local_model_speeds", str(candidate)).load_module()
            except Exception:
                continue
    return None


discovery = _import_discovery()
speeds = _import_speeds()
LOCAL_MODEL = _local_model()
# A speed line in any engine's log: kept for callers that still import it
# here; the reading itself is shared through discovery.
SPEED_RE = discovery.SPEED_RE if discovery else re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens?/s|tokens? per second|t/s)", re.I)
PROBE_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

try:
    tray = _import_tray()
    if tray is None:
        raise OSError("tray module not found")
    models = tray.registry_models(tray.load_json(tray.REGISTRY))
    # Unit states are read once and shared with the speed watcher below,
    # so the watcher never triggers a second systemctl round-trip.
    unit_states = tray.read_unit_states([m.get("unit") for m in models])
    state = tray.probe_state(models, unit_states)
except Exception:
    sys.exit(0)


def vram_holders():
    """Stoppable/report-only VRAM holders from the CLI's pinned --json
    contract: {"holders": [{name, pid, mib, unit, stoppable, guard}]}.
    Fail-silent: a missing CLI, nonzero exit or unparseable body yields []
    so the tray renders "No foreign VRAM holders" instead of erroring."""
    try:
        result = subprocess.run(
            [LOCAL_MODEL, "freevram", "list", "--json"],
            capture_output=True, text=True, timeout=VRAM_PROBE_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    try:
        document = json.loads(result.stdout)
    except (ValueError, UnicodeError):
        return []
    if isinstance(document, dict):
        holders = document.get("holders")
    elif isinstance(document, list):
        holders = document
    else:
        holders = None
    if not isinstance(holders, list):
        return []
    return [h for h in holders if isinstance(h, dict)]


def vram_startable():
    """Allowlisted free-VRAM units that are stopped and startable again.

    One bounded `systemctl --user is-active` call over the tray's
    VRAM_FREE_UNITS allowlist; the holders-vs-start-row dedup happens in
    the tray's freevram_rows(). Fail-silent to [] like every probe here."""
    units = list(tray.VRAM_FREE_UNITS.values())
    if not units:
        return []
    try:
        result = subprocess.run(
            ["systemctl", "--user", "is-active", *units],
            capture_output=True, text=True, timeout=VRAM_UNIT_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return tray.vram_startable_rows(
        tray.parse_is_active(result.stdout, units))


engine = (tray.ENGINE_NAMES.get(state.get("engine") or "unknown",
                                state.get("engine") or "unknown")
          if isinstance(state, dict) else "unknown")


def _cmdline(pid: int) -> str:
    return discovery.cmdline(pid) if discovery else ""


def _parent_pid(pid: int):
    return discovery.parent_pid(pid) if discovery else None


def _listening_ports(pid: int) -> list[int]:
    """Listening TCP ports owned by pid (shared discovery helper)."""
    return discovery.listening_ports(pid) if discovery else []


def _model_label(port: int):
    """Served model id from the engine's own API (shared discovery helper)."""
    return discovery.served_model(port) if discovery else None


def _log_candidates(pid: int, cmdline: str, parent_cmdline: str) -> list[str]:
    """Log locations for an engine, including a hand-launched Maya config."""
    return (discovery.log_candidates(pid, cmdline, parent_cmdline)
            if discovery else [])


def _live_tok_s(engine: str, pid: int, cmdline: str,
                parent_cmdline: str = "", extra_logs: tuple[str, ...] = ()):
    """Last plausible decode speed from the engine's own logs (preserved
    from the previous implementation; now one shared reader)."""
    return (discovery.live_tok_s(engine, pid, cmdline, parent_cmdline, extra_logs)
            if discovery else None)


def discovered_engines() -> list[dict]:
    """Engines running outside the registry: one row per unknown VRAM holder,
    with engine guess, served model and live tok/s. Fail-silent.

    Identity and log reading come from the shared discovery module, so these
    rows and the model widget describe the same engine the same way.
    """
    if discovery is None:
        return []
    try:
        lm = SourceFileLoader("lm_probe", LOCAL_MODEL).load_module()
        view = lm.deep_free_view(lm.models())
        visual = {}
        for directory in discovery.adaptive_dirs():
            if (directory / "visual_activity.py").is_file():
                sys.path.insert(0, str(directory))
                from visual_activity import snapshot as visual_snapshot
                visual = visual_snapshot() or {}
                break
    except Exception:
        return []
    rows: list[dict] = []
    for h in view["unknown"]:
        pid = h["pid"]
        media = next((info for info in visual.values() if pid in info["pids"]), None)
        if media:
            rows.append({"pid": pid, "name": media["label"], "engine": "media",
                         "engine_label": media["label"], "model": media["state"],
                         "mib": h.get("mib"), "report_only": True})
            continue
        cmdline = _cmdline(pid)
        engine = discovery.detect_engine(cmdline) or "unknown"
        ppid = _parent_pid(pid)
        parent_cmdline = _cmdline(ppid) if ppid else ""
        ports = _listening_ports(pid)
        if not ports and ppid:
            # The VRAM holder is often the engine child; the serving port
            # belongs to its server.py parent.
            ports = _listening_ports(ppid)
        model = next((label for p in ports
                      for label in [_model_label(p)] if label), None)
        rows.append({
            "pid": pid,
            "name": h.get("name") or h.get("comm"),
            "engine": engine,
            "engine_label": tray.ENGINE_NAMES.get(engine, engine),
            "mib": h.get("mib"),
            "port": ports[0] if ports else None,
            "model": model,
            "tok_s": _live_tok_s(engine, pid, cmdline, parent_cmdline),
        })
    return rows


def admission_state():
    """Sanitized local-admit snapshot for the tray header, or None.

    Reads the 0600 control token locally and the loopback control API only.
    Never includes prompts, keys or per-request text.
    """
    token_path = Path.home() / ".local/state/adaptive/admit.token"
    try:
        token = token_path.read_text().strip()
    except OSError:
        return None
    if not token:
        return None
    request = urllib.request.Request(
        "http://127.0.0.1:18091/metrics",
        headers={"Authorization": "Bearer " + token})
    try:
        with PROBE_OPENER.open(request, timeout=2) as response:
            data = json.load(response)
    except (OSError, ValueError):
        return None
    leases = data.get("leases") or {}
    queue = data.get("queue") or {}
    policy = data.get("policy") or {}
    slots = data.get("slots") or {}
    rates = data.get("streams") or data.get("rates") or {}
    return {
        "active": slots.get("used", leases.get("active", 0)),
        "max_slots": slots.get("effective_max", policy.get("max_slots", 1)),
        "queued": queue.get("depth", 0),
        "mean_stream_tps": rates.get("mean_stream_tps"),
        "generation": data.get("generation"),
    }


out = {
    "id": state.get("id"),
    "label": state.get("label"),
    "engine": state.get("engine"),
    "engine_label": engine,
    "context": state.get("context"),
    "status": state.get("status"),
    "loaded": bool(state.get("loaded")),
    "tok_s": state.get("tok_s"),
    "served": state.get("served"),
}
# measured speed fallback for the tooltip (no live reading from this engine)
row = next((m for m in models if m.get("id") == state.get("id")), None)
if row:
    out["measured_tok_s"] = row.get("measured_tok_s")
    out["measured_note"] = row.get("measured_note")
# Free VRAM rows (owner request 2026-12-05). Guarded: any failure here
# degrades to empty lists and never touches the keys above.
try:
    out["vram_holders"] = vram_holders()
    out["vram_startable"] = vram_startable()
except Exception:
    out["vram_holders"] = []
    out["vram_startable"] = []
# Discovered engines outside the registry (owner request 2026-12-06):
# the widget shows every engine that actually runs, whatever serves it.
try:
    out["discovered"] = discovered_engines()
except Exception:
    out["discovered"] = []
try:
    out["admission"] = admission_state()
except Exception:
    out["admission"] = None
# Shared hardware-sample identity (ES2): the tray probe and the model widget
# both call the discovery sampler, so one sample is identifiable in both.
try:
    out["sample_id"] = discovery.current_sample_id() if discovery else None
except Exception:
    out["sample_id"] = None
# A registered engine (e.g. GLM in Maya) has no discovered row, but its own
# config names the log that carries live decode tok/s. Read that when the
# registry probe has no speed, so the widget stays accurate either way.
if out.get("id") and out.get("tok_s") is None:
    try:
        raw_models = (tray.load_json(tray.REGISTRY) or {}).get("models") or []
        row = next((m for m in raw_models if m.get("id") == out["id"]), None)
        # Xolotl/Strata-style entries name their engine config under
        # engine_config; Maya uses maya_config. Both carry the serve log.
        cfg = row.get("maya_config") or row.get("engine_config")
        if cfg:
            log = json.loads(Path(cfg).read_text()).get("log")
            if isinstance(log, str):
                out["tok_s"] = _live_tok_s("maya", 0, "", "", (log,))
    except Exception:
        pass
# An engine started by hand (or one the registry has never heard of) has no
# registry id: let the discovered engine drive the widget header/tooltip so
# speed shows no matter how the model was loaded.
if not out.get("id"):
    first = next((d for d in out["discovered"] if d.get("pid")), None)
    if first:
        out["id"] = f"discovered:{first['pid']}"
        out["label"] = first.get("model") or first.get("name")
        out["engine"] = first.get("engine")
        out["engine_label"] = tray.ENGINE_NAMES.get(
            first.get("engine"), first.get("engine"))
        out["status"] = "discovered"
        out["tok_s"] = first.get("tok_s")
# Passive speed watcher (owner request 2026-12-13): sample each resident
# engine's own /metrics counters and persist a rolling window, so the Models
# console can show observed-under-load speed next to the registry benchmark.
# Read-only with respect to the engines; a failed probe never writes.
if speeds:
    try:
        doc = speeds.load()
        updated = False
        watch = tray.effective_ports(models, unit_states)[:3]
        for row in out.get("discovered") or []:
            port = row.get("port")
            if isinstance(port, int) and port not in watch:
                watch.append(port)
        for port in watch:
            sample = speeds.totals_sample(speeds.fetch_metrics(port))
            if sample is None:
                continue
            speeds.record(doc, sample)
            updated = True
        if updated:
            speeds.save(doc)
    except Exception:
        pass
print(json.dumps(out))

#!/usr/bin/env python3
"""One-model-at-a-time controller for the local workstation.

Plain operator tool, not a service: it starts and stops the systemd user units
listed in ~/.config/local-models/models.json so that only one local model owns
the GPU at a time.

Rules built in:
  * stop/switch need --yes, because unloading a model needs owner approval;
  * start never stops anything, it refuses instead;
  * a model whose registry entry is disabled is never started;
  * memory is checked before anything is unloaded, not after;
  * success means the unit is active, the port answers, and the backend reports
    the alias we asked for -- a 200 from some other process is not success;
  * the gateway allowlist follows the resident model, so a request for any
    other model id fails with a clear error instead of being silently
    answered by whatever happens to be loaded;
  * `add` loads a model alongside the resident on a secondary port when
    measured peaks say both fit; it never unloads anything to make room;
  * the tray's row click uses `switch` (unload incumbent, then load) — the
    explicit "Add a model alongside resident" menu item is the only GUI
    path that calls `add`; `replace --from` and `run-alone` stop only the
    residents they name (never an unselected one) and need the same --yes;
  * a load is judged on joint RAM+VRAM feasibility before anything is
    released; a missing sample is reported as unknown and blocks, never
    treated as zero, and post-release readings must stabilize first;
  * the last active model is restored at boot by local-model-boot.service.
"""
from __future__ import annotations

import fcntl
import hashlib
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from local_model_profiles import resolve_model, profile_argv
from datetime import datetime, timezone, timedelta
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HOME = Path.home()
REGISTRY = Path(os.environ.get(
    "LOCAL_MODELS_JSON", str(HOME / ".config/local-models/models.json")))
STATE_DIR = Path.home() / ".local/state/local-model"
LOG = STATE_DIR / "switch.log"
LOCK = STATE_DIR / "lock"
# The admission sidecar polls `local-model capacity --json` about once a second
# and that probe takes the same global lock for ~0.3 s. An immediate
# LOCK_NB failure made tray unloads/switches fail at random with "another
# local-model command is in progress". Mutating commands now wait briefly for
# the probe to finish instead of failing (owner request 2026-12-08).
LOCK_WAIT_S = float(os.environ.get("LOCAL_MODEL_LOCK_WAIT_S", "20"))
NGLOVERRIDE = STATE_DIR / "args-override.json"
ACTIVE = STATE_DIR / "active.json"
LAST_USED = STATE_DIR / "last-used.json"
RESERVATIONS = STATE_DIR / "reservations.json"
# Multi-load (owner-approved option B): the primary resident keeps its
# registry port (18080); each added resident gets the lowest free secondary
# port, recorded in ports/<id>.json for local-model-exec to honor.
PORTS_DIR = STATE_DIR / "ports"
SECONDARY_PORT_FIRST = 18083
SECONDARY_PORT_LAST = 18099
ADD_VRAM_HEADROOM_MIB = 512
BIFROST_CONFIG = HOME / ".local/share/bifrost-local/config.json"
BIFROST_UNIT = "bifrost-local.service"
OPENCODE_CONFIG = HOME / ".config/opencode/opencode.json"
# Paradev's OpenCode config dir holds a symlink to OPENCODE_CONFIG; opencode's
# serve instance watches that directory (not the symlink target), so picker
# updates there are what make a running server reload its model list.
OPENCODE_CONFIG_LINK = HOME / ".paradev/hooks/opencode/opencode.json"
def _vram_reserve_mib() -> int:
    """VRAM_RESERVE_MIB, read exactly once at module import (never per
    command): env LOCAL_MODEL_VRAM_RESERVE_MIB wins, then the optional
    top-level `vram_reserve_mib` key in the registry JSON, else 256."""
    raw = _os.environ.get("LOCAL_MODEL_VRAM_RESERVE_MIB", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    try:
        value = json.loads(REGISTRY.read_bytes()).get("vram_reserve_mib")
        if type(value) is int and value >= 0:
            return value
    except (OSError, ValueError):
        pass
    return 256


VRAM_RESERVE_MIB = _vram_reserve_mib()


def _ram_reserve_mib() -> int:
    """Host RAM kept free before a load: env wins, then registry top-level
    `ram_reserve_mib`, else 8192 MiB. The 2026-12-07 OOM killed the agent
    server at 52 GiB RSS; a model gate alone is not enough headroom."""
    raw = _os.environ.get("LOCAL_MODEL_RAM_RESERVE_MIB", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    try:
        value = json.loads(REGISTRY.read_bytes()).get("ram_reserve_mib")
        if type(value) is int and value >= 0:
            return value
    except (OSError, ValueError):
        pass
    return 8192


RAM_RESERVE_MIB = _ram_reserve_mib()


def _switch_tolerance_mib() -> int:
    """How far a projected VRAM shortfall may be ignored for a switch.

    Owner decision 2026-12-06: registry estimates and driver/graphics use
    overshoot by up to ~1 GiB, so a small gap must not block a switch. The
    engine's real allocation is the ground truth and cmd_switch restores the
    outgoing model if the destination does not actually start. Env wins, then
    the registry's top-level `switch_shortfall_tolerance_mib`, else 1024.
    """
    raw = _os.environ.get("LOCAL_MODEL_SWITCH_TOLERANCE_MIB", "").strip()
    if raw:
        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
    try:
        value = json.loads(REGISTRY.read_bytes()).get("switch_shortfall_tolerance_mib")
        if type(value) is int and value >= 0:
            return value
    except (OSError, ValueError):
        pass
    return 1024


# Owner decision 2026-12-01: a projected VRAM shortfall no longer hard-refuses
# a switch. The unload happens, the load is attempted anyway (the engine's own
# allocation is the ground truth, not this estimate), and the previous model
# is restored automatically if the destination does not fit.
# Owner decision 2026-12-02: only attempt when the shortfall is within estimate
# noise. A larger projected shortfall is a real "will not fit": refuse before
# unloading and name the processes holding VRAM, instead of interrupting the
# resident model for a load that cannot succeed.
# Owner decision 2026-12-06: raised the noise band to 1 GiB (the gap that kept
# blocking GLM <-> hy4 switching) and exposed it to freevram check / the GUIs.
VRAM_SHORTFALL_RETRY = True
SWITCH_TOLERANCE_MIB = _switch_tolerance_mib()
VRAM_SHORTFALL_TOLERANCE_MIB = SWITCH_TOLERANCE_MIB
STOP_TIMEOUT_S = 120
START_TIMEOUT_S = 600
# `systemctl start --no-block` can return before systemd moves the unit out of
# "inactive"; do not call that a failed start until this grace has elapsed.
START_GRACE_S = 8
LOG_ROTATE_BYTES = 2 * 1024 * 1024
ALLOW_UNKNOWN_DRAIN = False

# Freevram (owner request 2026-12-05): desktop holders of VRAM the owner has
# consented to stopping through systemd, and nothing else. A holder counts as
# stoppable only when its /proc cgroup is (under) the unit's ControlGroup or
# its pid is the unit's MainPID — never by comm alone. Brave, FDM, unknown
# python apps and every registry unit stay report-only forever. Each entry
# needs a matching rule in freevram_guard(); unlisted guard rules mean None.
FREEVRAM_UNITS = {
    "sunshine": {"unit": "app-dev.lizardbyte.app.Sunshine.service"},
    "hex": {"unit": "hex.service"},
}
# Owner decision 2026-12-14: one-button "Free & load" parks owner-approved
# desktop apps that hold VRAM, loads the model, then reopens them. Only
# processes whose executable identity matches one of these apps are ever
# signaled, and every parked app is reopened after the load (success or
# failure). ComfyUI and Maestro keep their servers running and release their
# own weights through their documented APIs (non-destructive, idle only).
PARK_SESSION_APPS = {
    "brave": "Brave",
    "cursor": "Cursor",
    "grokbuild": "grokbuild",
    "paradev": "Paradev",
}
PARK_MEDIA_APPS = {"comfyui": "ComfyUI", "maestro": "Maestro"}
PARK_TIMEOUT_S = float(os.environ.get("LOCAL_MODEL_PARK_TIMEOUT_S", "25"))
# Sunshine's Moonlight control/stream ports: established connections here
# mean a remote session is live and its host must not be stopped.
MOONLIGHT_PORTS = (47984, 47989, 48010)

# Admission control (T12/T13/T04): the sidecar exposes a local, token-protected
# control API. All calls use urllib directly so this CLI never depends on the
# client wrapper. A missing token or a dead control port is reported as unknown
# (reachable:false), never as a healthy zero-slot gate.
ADMIT_CONTROL = os.environ.get("LOCAL_ADMIT_CONTROL", "http://127.0.0.1:18091")
ADMIT_TOKEN_PATH = Path(os.environ.get(
    "LOCAL_ADMIT_TOKEN", "~/.local/state/adaptive/admit.token")).expanduser()
ADMIT_TIMEOUT_S = 3.0
PROC_DIR = Path("/proc")

# External-app detection (T13) is read-only: reported units and processes are
# never stopped by `external list`. Only the two owner-consented freevram units
# can be called stoppable; their guards still apply.
EXTERNAL_UNITS = {
    "hex": {"unit": "hex.service"},
    "sunshine": {"unit": FREEVRAM_UNITS["sunshine"]["unit"]},
    "haru-voice": {"unit": "haru-voice.service"},
}
# Conservative cmdline patterns: matched against the executable (argv[0]) or
# an explicit venv path only. A `find .../.var/app/com.usebottles.bottles` or a
# shell command merely mentioning an app name is not a holder.
EXTERNAL_PROC_PATTERNS = (
    ("bottles", re.compile(r"(?:^|/)(?:bottles|com\.usebottles\.bottles)(?:/|$)",
                           re.IGNORECASE)),
    ("maestro", re.compile(r"(?:^|/)maestro(?:/|$)", re.IGNORECASE)),
    ("comfyui", re.compile(r"(?:^|/)comfyui(?:/|$)", re.IGNORECASE)),
)
EXTERNAL_VENV_RE = re.compile(
    r"(?:^|[\s/])venvs/(bottles|maestro|comfyui)(?:/|$)", re.IGNORECASE)
# Phase preflight load-time estimate: fixed stop/start overhead plus a
# weight-loading term proportional to the model's declared VRAM footprint.
PREFLIGHT_STOP_S = 30
PREFLIGHT_START_S = 60
PREFLIGHT_S_PER_MIB = 0.01

# Owner request 2026-12-06: "unload all" must also reach engines the registry
# has never heard of. NVML names every process holding VRAM; the only
# engine-agnostic way to make an unknown process release its model is to end
# it. Policy: managed registry units stay stop/stop-all's job; allowlisted
# units (sunshine/hex) keep their own guards and are only reported here;
# interactive desktop apps matching DEEP_FREE_KEEP are never touched; unknown
# VRAM holders at or above DEEP_FREE_VRAM_MIB are stopped (SIGTERM, then
# SIGKILL, with a detected server wrapper beside them); giants of system RAM
# are only reported — a VM or a long browser session is not ours to kill on
# a guess.
DEEP_FREE_VRAM_MIB = 512
DEEP_FREE_RAM_MIB = 8192
DEEP_FREE_KEEP = re.compile(
    r"^(kwin.*|xwayland|xorg.*|plasmashell|gnome-shell|pipewire.*|wireplumber|"
    r"dbus.*|systemd.*|xdg-desktop-portal.*|gvfs.*|kdeconnect.*|"
    r"firefox.*|chrome.*|chromium.*|msedge|brave|opera|vivaldi.*|thorium.*|"
    r"code|electron.*|obsidian|discord|slack|telegram.*|teams|steam.*|spotify|"
    r"remmina|kate|kwrite|dolphin|konsole|kitty|alacritty|wezterm|yakuake|"
    r"java.*|jetbrains.*|vaults|nextcloud|dropbox|sunshine|hex|"
    r"local-model.*|local-model-tray)$",
    re.IGNORECASE)
# A process beside the VRAM holder that looks like a model-server wrapper: it
# should die with its engine, or the engine's port would keep being answered.
DEEP_FREE_WRAPPER = re.compile(
    r"(server\.py|llama-server|llama-cli|vllm|sglang|ollama|serve/server\.py|"
    r"maya\.py|maya\.sh|basalt|xolotl|polystrata|strata)", re.IGNORECASE)

# No environment proxy: a stray http_proxy would answer our probes and make a
# dead or wrong backend look healthy.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def env() -> dict:
    e = dict(os.environ)
    e.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    e.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
    return e


def registry() -> dict:
    raw = REGISTRY.read_bytes()
    expected = os.environ.get("LOCAL_MODEL_SNAPSHOT_SHA256")
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("registry changed during locked operation")
    data = json.loads(raw)
    seen: set[str] = set()
    data["models"] = [resolve_model(m) for m in data["models"]]
    for model in data["models"]:
        if model.get("engine") in {"basalt", "tandem"}:
            profile_argv(data, model)  # Reject bad launch contracts before any unload.
        mid = model["id"]
        if mid in seen:
            raise SystemExit(f"registry error: duplicate id {mid}")
        seen.add(mid)
        if not (0 < int(model["port"]) < 65536):
            raise SystemExit(f"registry error: bad port for {mid}")
        if model["unit"].split("@")[-1].removesuffix(".service") != mid and "@" in model["unit"]:
            raise SystemExit(
                f"registry error: unit {model['unit']} does not match id {mid}; "
                "the template instance name must equal the registry id"
            )
    return data


def models() -> dict:
    return {m["id"]: m for m in registry()["models"]}


def systemctl(*args: str, timeout: int = 150) -> subprocess.CompletedProcess:
    # Never let a wedged manager block an operator command forever.
    try:
        return subprocess.run(
            ["systemctl", "--user", *args], capture_output=True, text=True,
            env=env(), timeout=timeout
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(
            ["systemctl", "--user", *args], 124, "", f"systemctl timed out after {timeout}s")


def unit_state(unit: str) -> str:
    """active / inactive / unknown / error. Anything but inactive is treated
    as 'possibly running', so a broken manager can never look like a free GPU."""
    rc = systemctl("is-active", "--quiet", unit).returncode
    if rc == 0:
        return "active"
    if rc == 3:
        return "inactive"
    if rc == 4:
        return "unknown"
    return "error"


def unit_active(unit: str) -> bool:
    """True for any state that still owns the unit: activating counts (it may be
    executing/allocating), deactivating counts until it is really gone."""
    return unit_active_state(unit) in {"active", "activating", "reloading", "deactivating"}


def unit_active_state(unit: str) -> str:
    """Full systemd ActiveState (active / activating / deactivating / failed /
    inactive / reloading / maintenance). unit_state() collapses activating to
    inactive, which is why a start still waiting on ExecStartPost used to look
    like an exited unit."""
    result = systemctl("show", "-p", "ActiveState", "--value", unit)
    state = result.stdout.strip()
    if result.returncode != 0 or not state:
        return "unknown"
    return state


def manager_readable() -> bool:
    return systemctl("show-environment").returncode == 0


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# Owner policy 2026-12-05: an unload frees the model whatever app owns it —
# Maya, Basalt, llama.cpp, a manual start, anything. A tray unload must never
# fail just because the server was started outside the tray or the engine
# cannot report in-flight requests.

def port_pids(port: int) -> list[int]:
    """PIDs of this user's processes listening on the port (ss -ltnp)."""
    try:
        result = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    pids: list[int] = []
    for line in result.stdout.splitlines():
        parts = line.split()
        # The colon in the match keeps ":8080" from also matching ":18080".
        if len(parts) >= 4 and parts[3].endswith(f":{port}"):
            pids += [int(p) for p in re.findall(r"pid=(\d+)", line)]
    return pids


def pids_matching_cmdline(markers: list[str]) -> list[int]:
    """PIDs whose command line contains one of the markers (our user only)."""
    hits: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if any(marker and marker in cmd for marker in markers):
            hits.append(int(entry.name))
    return hits


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def terminate_pids(pids: list[int], model_id: str, reason: str) -> bool:
    """SIGTERM, then SIGKILL whatever remains. Returns True when all are gone."""
    me = os.getpid()
    targets = sorted({int(p) for p in pids if int(p) != me and int(p) > 1})
    if not targets:
        return True
    for sig, name, grace in ((signal.SIGTERM, "SIGTERM", 8), (signal.SIGKILL, "SIGKILL", 4)):
        if not targets:
            break
        for pid in targets:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError) as exc:
                log({"action": "force_free", "model": model_id, "reason": reason,
                     "signal": name, "pid": pid, "error": str(exc)})
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            targets = [p for p in targets if _pid_alive(p)]
            if not targets:
                break
            time.sleep(0.5)
        if targets and sig == signal.SIGTERM:
            log({"action": "force_free", "model": model_id, "reason": reason,
                 "stage": "sigterm not enough, escalating to sigkill", "pids": targets})
    log({"action": "force_free", "model": model_id, "reason": reason,
         "pids": sorted(set(pids)), "freed": not targets})
    return not targets


def _maya_markers(model: dict) -> list[str]:
    """Cmdline markers for a maya row: its server (--config), its start
    script, and its engine child (--pack). The engine child does not own the
    serving port, so the port sweep alone would orphan it."""
    markers = [str(model.get(f)) for f in ("maya_config", "maya_start_script") if model.get(f)]
    cfg = model.get("maya_config")
    if cfg and os.path.isfile(cfg):
        try:
            with open(cfg) as f:
                args = json.load(f).get("args") or []
            if "--pack" in args[:-1]:
                markers.append(str(args[args.index("--pack") + 1]))
        except (OSError, ValueError, TypeError):
            pass
    return markers


def force_free_model(model: dict, dry_run: bool) -> bool:
    """Kill whatever still serves this model: the port's listener plus, for
    maya, its engine child by cmdline markers."""
    if dry_run:
        owned = port_open(model["port"])
        print(f"would force-free port {model['port']} (owned: {owned})")
        return True
    port = int(model["port"])
    state_port = read_port_state(model["id"])
    ports = [port] + ([state_port] if state_port and state_port != port else [])
    pids: list[int] = []
    for p in ports:
        pids += port_pids(p)
    # Script-driven engines (xolotl/polystrata/…) can carry their own cmdline
    # markers for engine children that do not own the serving port.
    pids += pids_matching_cmdline(list(model.get("engine_markers") or []))
    if model.get("engine") == "maya":
        pids += pids_matching_cmdline(_maya_markers(model))
    ok = terminate_pids(pids, model["id"], "port/marker sweep after unload request")
    deadline = time.monotonic() + 10
    while ok and time.monotonic() < deadline and port_open(port):
        time.sleep(1)
    return ok and not port_open(port)


def health_ok(port: int) -> bool:
    try:
        with OPENER.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def vram_free_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15,
        )
        return int(out.stdout.strip().splitlines()[0])
    except Exception:
        return None


def gpu_memory() -> dict | None:
    """Total/used/free device memory in MiB, or None when unreadable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15, check=True,
        )
        row = out.stdout.strip().splitlines()[0]
        total, used, free = (int(value.strip()) for value in row.split(","))
        return {"total_mib": total, "used_mib": used, "free_mib": free,
                "source": "nvidia-smi"}
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def ram_memory() -> dict | None:
    """MemTotal/MemAvailable in MiB, or None; never a fabricated zero."""
    values: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                values["total_mib"] = int(line.split()[1]) // 1024
            elif line.startswith("MemAvailable:"):
                values["available_mib"] = int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    if "total_mib" not in values or "available_mib" not in values:
        return None
    values["source"] = "/proc/meminfo"
    return values


def ram_available_mib() -> int | None:
    """MemAvailable in MiB, or None when the sample is missing/unreadable.

    Never fabricate a value: `unknown` must stay distinguishable from a real
    zero so the joint fit gate can fail closed instead of reporting a fake
    shortage (or, worse, crediting free memory that was never sampled).
    """
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


DRAIN_TIMEOUT_S = 60
DRAIN_POLL_S = 2


def processing_slots(model: dict) -> int | None:
    """Best-effort in-flight request count before an unload.

    llama.cpp and Strata expose /slots with a per-slot is_processing flag;
    unsupported engines or invalid responses report None, never a false all-clear.
    """
    if model.get("engine") == "basalt":
        return basalt_processing(model)
    if model.get("engine") not in {"llama.cpp", "strata"}:
        return None
    key = backend_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{model['port']}/slots", headers=headers)
        with OPENER.open(req, timeout=3) as r:
            slots = json.load(r)
        if not isinstance(slots, list) or not slots:
            return None
        if any(not isinstance(slot, dict)
               or not isinstance(slot.get("is_processing"), bool) for slot in slots):
            return None
        return sum(1 for slot in slots if slot["is_processing"])
    except (urllib.error.URLError, ValueError, OSError):
        return None


def basalt_processing(model: dict) -> int | None:
    # Basalt /slots omits waiters; /v1/status includes busy + queued for parallel=1.
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{model['port']}/v1/status",
            headers={"Authorization": f"Bearer {backend_key()}"})
        with OPENER.open(req, timeout=3) as response:
            data = json.load(response)
        count = data["activity"]["in_flight"]
        if data.get("service") != "basalt" or type(count) is not int or count < 0:
            return None
        return count
    except (urllib.error.URLError, OSError, ValueError, KeyError, TypeError):
        return None


def model_health_ok(model: dict) -> bool:
    if model.get("engine") == "tandem":
        return False
    if model.get("engine") != "basalt":
        return health_ok(model["port"])
    try:
        with OPENER.open(f"http://127.0.0.1:{model['port']}/health", timeout=2) as r:
            data = json.load(r)
        return (data.get("service") == "basalt" and data.get("loaded") is True
                and data.get("loading") is False)
    except (urllib.error.URLError, OSError, ValueError, TypeError, AttributeError):
        return False


def live_slots(model: dict) -> int | None:
    """Concurrency the engine itself reports on /slots (passive read).

    llama.cpp and Strata expose one entry per parallel request slot, which
    is how many agents may work on the model at once. Any other engine, an
    unreachable port or an odd response is None — never a fabricated 1.
    """
    if model.get("engine") not in {"llama.cpp", "strata"}:
        return None
    key = backend_key()
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{model['port']}/slots", headers=headers)
        with OPENER.open(req, timeout=2) as response:
            slots = json.load(response)
    except (urllib.error.URLError, ValueError, OSError, KeyError, TypeError):
        return None
    if not isinstance(slots, list) or not slots:
        return None
    return len(slots)


def _timestamp_value(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).timestamp()
        except ValueError:
            return None
    return None


def last_used_from_log() -> dict:
    """Latest successful load/switch time per model from the action log."""
    used = {}
    try:
        lines = LOG.read_text(errors="replace").splitlines()
    except OSError:
        return used
    for line in lines:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("ok") is not True:
            continue
        stamp = event.get("time")
        when = _timestamp_value(stamp)
        if when is None:
            continue
        action = event.get("action")
        ids = []
        if action in {"start", "switch", "add", "team_load", "replace", "run-alone"}:
            mid = event.get("model")
            if isinstance(mid, str) and mid:
                ids = [mid]
        elif action == "team_up" and isinstance(event.get("members"), list):
            ids = [m for m in event["members"] if isinstance(m, str) and m]
        for mid in ids:
            old = _timestamp_value(used.get(mid))
            if old is None or when > old:
                used[mid] = stamp if isinstance(stamp, str) else when
    return used


def read_last_used() -> dict:
    try:
        data = json.loads(LAST_USED.read_text())
        if isinstance(data, dict):
            return {mid: stamp for mid, stamp in data.items()
                    if isinstance(mid, str) and _timestamp_value(stamp) is not None}
    except (OSError, ValueError):
        pass
    return last_used_from_log()


def record_last_used(model_id: str) -> None:
    """Remember when a model was last loaded for the picker's default order."""
    try:
        used = read_last_used()
        used[model_id] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        temporary = LAST_USED.with_suffix(".tmp")
        temporary.write_text(json.dumps(used, sort_keys=True))
        os.replace(temporary, LAST_USED)
    except OSError as exc:
        log({"action": "record_last_used", "model": model_id, "ok": False, "error": str(exc)})


def record_active(model_id: str) -> None:
    """Remember the last successfully started model for boot restore."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        ACTIVE.write_text(json.dumps(
            {"id": model_id, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
    except OSError as exc:
        log({"action": "record_active", "model": model_id, "ok": False, "error": str(exc)})
    record_last_used(model_id)


def last_active() -> str:
    """Boot default: the last model the owner actually ran, else Gemma."""
    default = "gemma-4-26b"
    try:
        data = json.loads(ACTIVE.read_text())
        mid = data.get("id")
        return mid if mid else default
    except (OSError, ValueError):
        return default


def read_active_document() -> dict:
    """active.json as a dict, or {} when missing/unreadable."""
    try:
        data = json.loads(ACTIVE.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def record_active_multi(primary: str, residents: list[str]) -> None:
    """Record a multi-resident session: `id` stays the primary (so boot
    restore and stop-all's hint keep working unmodified); `residents` lists
    everything currently serving; `primary` names the 18080 owner."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        ACTIVE.write_text(json.dumps({
            "id": primary, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "residents": list(residents), "primary": primary}))
    except OSError as exc:
        log({"action": "record_active", "model": primary, "ok": False, "error": str(exc)})


def port_state_path(model_id: str) -> Path:
    return PORTS_DIR / f"{model_id}.json"


def read_port_state(model_id: str) -> int | None:
    """Secondary port assigned by `add` for this session, or None."""
    try:
        value = json.loads(port_state_path(model_id).read_text()).get("port")
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return value if type(value) is int and 0 < value < 65536 else None


def write_port_state(model_id: str, port: int) -> None:
    PORTS_DIR.mkdir(parents=True, exist_ok=True)
    port_state_path(model_id).write_text(json.dumps(
        {"port": int(port), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))


def clear_port_state(model_id: str) -> None:
    try:
        port_state_path(model_id).unlink()
    except OSError:
        pass


def allocate_secondary_port(residents: list[str]) -> int | None:
    """Lowest free port in 18083-18099 for an added resident.

    Skips ports a live listener already owns and ports claimed by any port
    state file (running or stale). Called under the manager flock, so
    concurrent allocations are serialized.
    """
    taken: set[int] = set()
    if PORTS_DIR.is_dir():
        for path in PORTS_DIR.glob("*.json"):
            try:
                value = json.loads(path.read_text()).get("port")
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if type(value) is int:
                taken.add(value)
    for port in range(SECONDARY_PORT_FIRST, SECONDARY_PORT_LAST + 1):
        if port not in taken and not port_open(port):
            return port
    return None


def gateway_matches(allowed: list[str]) -> bool:
    """Verify live discovery, not merely the config file on disk."""
    try:
        key = (Path.home() / ".local/share/bifrost-local/app-keys/"
               "opencode-local-llama.key").read_text().strip()
        request = urllib.request.Request(
            "http://127.0.0.1:18081/v1/models",
            headers={"Authorization": f"Bearer {key}"})
        with OPENER.open(request, timeout=2) as response:
            data = json.load(response)
        actual = {entry["id"] for entry in data["data"]}
        return actual == {f"local-llama/{alias}" for alias in allowed}
    except (OSError, ValueError, KeyError, TypeError):
        return False


def resident_specs(regged: dict, residents: list[str]) -> tuple[list[dict], str]:
    """Gateway routing facts per resident: (provider, port, allowed aliases).

    The resident still serving its registry port (no port-state file) keeps
    the primary provider `local-llama` and its registry aliases; every added
    resident gets its own provider `local-llama-<port>` with exactly its
    served alias. When no resident holds 18080 (the primary was stopped and
    an added resident was promoted), the promoted resident keeps its own
    provider and the primary provider is left untouched (its backend is
    down, so nothing routes to it).
    """
    specs: list[dict] = []
    gateway_primary = None
    for resident in residents:
        if read_port_state(resident) is None and gateway_primary is None:
            gateway_primary = resident
    if gateway_primary is None:
        gateway_primary = residents[0]
    for resident in residents:
        model = regged[resident]
        state_port = read_port_state(resident)
        port = state_port if state_port is not None else int(model["port"])
        if resident == gateway_primary and state_port is None:
            served = expected_id(model)
            specs.append({
                "id": resident, "provider": "local-llama", "port": port,
                "allowed": [served] + [a for a in model.get("aliases", [])
                                       if a != served]})
        else:
            specs.append({
                "id": resident, "provider": f"local-llama-{port}", "port": port,
                "allowed": [expected_id(model)]})
    return specs, gateway_primary


def discovery_matches(specs: list[dict], forbidden: list[str] | None,
                      actual: set[str]) -> bool:
    """Pure discovery comparison behind gateway_matches_multi.

    For every expected (provider, aliases) pair the discovery entries under
    that provider must be exactly the expected set; providers this sync
    removed must have no entries left. The primary provider is only enforced
    while a resident keeps it, so a departed primary never fails a sync for
    the survivors (its backend is down; nothing routes there).
    """
    expected: dict[str, set[str]] = {}
    for spec in specs:
        expected.setdefault(spec["provider"], set()).update(
            f"{spec['provider']}/{alias}" for alias in spec["allowed"])
    seen: dict[str, set[str]] = {}
    for model_id in actual:
        provider = model_id.partition("/")[0]
        seen.setdefault(provider, set()).add(model_id)
    for provider, wanted in expected.items():
        if seen.get(provider) != wanted:
            return False
    for provider in set(forbidden or []):
        if seen.get(provider):
            return False
    return True


def gateway_matches_multi(specs: list[dict],
                          forbidden: list[str] | None = None) -> bool:
    """Verify live discovery per provider, not merely the config file on disk."""
    try:
        key = (Path.home() / ".local/share/bifrost-local/app-keys/"
               "opencode-local-llama.key").read_text().strip()
        request = urllib.request.Request(
            "http://127.0.0.1:18081/v1/models",
            headers={"Authorization": f"Bearer {key}"})
        with OPENER.open(request, timeout=2) as response:
            data = json.load(response)
        actual = {str(entry["id"]) for entry in data["data"]}
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return discovery_matches(specs, forbidden, actual)


def sync_gateway(model: dict) -> str:
    """Restrict Bifrost's model allowlists to the resident model.

    Without this, a request for a non-resident id would be silently answered
    by whichever model happens to be loaded (llama.cpp ignores the model
    field). With a successfully applied sync, wrong IDs fail with a clear
    403. A sync failure must not be reported as end-to-end readiness.

    Registry aliases (model["aliases"], e.g. the gemma "deep" class alias) are
    allowed alongside the resident id; the backend still serves the resident
    model and reports its true id, so an alias adds a name, not a substitute.
    """
    resident = expected_id(model)
    allowed = [resident] + [a for a in model.get("aliases", []) if a != resident]
    picker_key = sync_opencode_models(allowed, model)
    if picker_key is None:
        log({"action": "sync_picker", "model": resident, "ok": False,
             "error": "picker sync failed (see earlier sync_picker record)"})
    else:
        retargeted = retarget_sessions(picker_key)
        if retargeted > 0:
            log({"action": "retarget_sessions", "ok": True, "count": retargeted,
                 "model": picker_key})
        elif retargeted < 0:
            log({"action": "retarget_sessions", "ok": False, "model": picker_key})
    try:
        config = json.loads(BIFROST_CONFIG.read_text())
        lists = 0
        # The primary provider must point at THIS resident's port. Historical
        # bug (2026-12-05): only allowlists were synced, so after a resident
        # on a non-18080 port (maya/8080) the next 18080 resident inherited a
        # dead base_url — "API wasn't available" with the model healthy.
        base = f"http://127.0.0.1:{int(model['port'])}"
        net = config["providers"]["local-llama"].setdefault("network_config", {})
        if net.get("base_url") != base:
            net["base_url"] = base
            lists += 1
        for key in config["providers"]["local-llama"].get("keys", []):
            if key.get("models", []) != allowed:
                key["models"] = list(allowed)
                lists += 1
        for vk in config.get("governance", {}).get("virtual_keys", []):
            for pc in vk.get("provider_configs", []):
                if (pc.get("provider") == "local-llama"
                        and pc.get("allowed_models", []) != allowed):
                    pc["allowed_models"] = list(allowed)
                    lists += 1
        if not lists and gateway_matches(allowed):
            return "already-current"
        if lists:
            temporary = BIFROST_CONFIG.with_suffix(".json.sync-tmp")
            with open(temporary, "w", opener=lambda path, flags: os.open(
                    path, flags, 0o600)) as stream:
                stream.write(json.dumps(config, indent=2))
            temporary.replace(BIFROST_CONFIG)
        result = systemctl("restart", BIFROST_UNIT)
        if result.returncode != 0:
            log({"action": "sync_gateway", "model": resident, "ok": False,
                 "error": result.stderr.strip()[:200]})
            return "restart-failed"
        deadline = time.monotonic() + 15
        while not gateway_matches(allowed):
            if time.monotonic() >= deadline:
                log({"action": "sync_gateway", "model": resident, "ok": False,
                     "error": "live discovery did not match resident aliases"})
                return "verification-failed"
            time.sleep(0.5)
        log({"action": "sync_gateway", "model": resident, "ok": True,
             "allowed": allowed, "updated_lists": lists})
        return "synced"
    except (OSError, ValueError, KeyError) as exc:
        log({"action": "sync_gateway", "model": resident, "ok": False,
             "error": str(exc)[:200]})
        return "error"


def config_has_secondary_providers() -> bool:
    """True when Bifrost still carries any appended local-llama-<port> block."""
    try:
        config = json.loads(BIFROST_CONFIG.read_text())
    except (OSError, ValueError):
        return False
    return any(name != "local-llama" and name.startswith("local-llama-")
               for name in config.get("providers", {}))


def sync_gateway_multi(regged: dict, residents: list[str],
                       primary: str | None = None) -> str:
    """Gateway sync for one or more residents.

    With a single resident on its registry port and no leftover secondary
    provider this delegates to sync_gateway, keeping the single-model flow
    byte-identical. Otherwise the primary provider keeps its allowlist and
    every added resident gets a `local-llama-<port>` provider (base_url from
    its port-state file) plus one virtual-key provider_config entry;
    providers whose resident left are removed. A sync failure is reported
    but never unloads anything and never breaks the primary resident.
    """
    if not residents:
        return "synced"
    if (len(residents) == 1 and read_port_state(residents[0]) is None
            and not config_has_secondary_providers()):
        return sync_gateway(regged[primary or residents[0]])
    specs, gateway_primary = resident_specs(regged, residents)
    picker = sync_opencode_models_multi(specs, regged, gateway_primary)
    if picker is None:
        log({"action": "sync_picker", "model": gateway_primary, "ok": False,
             "error": "picker sync failed (see earlier sync_picker record)"})
    else:
        default_key, resident_keys = picker
        retargeted = retarget_sessions_multi(default_key, resident_keys)
        if retargeted > 0:
            log({"action": "retarget_sessions", "ok": True, "count": retargeted,
                 "model": default_key})
        elif retargeted < 0:
            log({"action": "retarget_sessions", "ok": False, "model": default_key})
    try:
        config = json.loads(BIFROST_CONFIG.read_text())
        providers = config["providers"]
        template = json.loads(json.dumps(providers["local-llama"]))
        lists = 0
        removed: list[str] = []
        wanted = {spec["provider"] for spec in specs}
        for spec in specs:
            if spec["provider"] == "local-llama":
                # Same base_url rule as sync_gateway: the primary provider
                # always points at the resident that owns it (2026-12-05 fix).
                base = f"http://127.0.0.1:{spec['port']}"
                net = providers["local-llama"].setdefault("network_config", {})
                if net.get("base_url") != base:
                    net["base_url"] = base
                    lists += 1
                for key in providers["local-llama"].get("keys", []):
                    if key.get("models", []) != spec["allowed"]:
                        key["models"] = list(spec["allowed"])
                        lists += 1
                continue
            # Reuse the PRIMARY provider's key id: Bifrost resolves virtual-key
            # key_ids against already-registered key entities, and a freshly
            # appended provider's new key id is not resolvable at governance
            # sync time (verified: "could not resolve keys" fatal). Both
            # backends share the same api-key value anyway.
            key_id = next(iter(providers["local-llama"].get("keys", [])), {}).get(
                "id", "local-gemma-backend")
            block = providers.get(spec["provider"])
            if block is None:
                # Appended block mirrors the primary provider's shape; only
                # base_url, the key allowlist and the key id differ.
                block = json.loads(json.dumps(template))
                block["network_config"]["base_url"] = \
                    f"http://127.0.0.1:{spec['port']}"
                entry = block["keys"][0] if block.get("keys") else {}
                entry.update({"name": "local-no-secret",
                              "value": "local-no-secret",
                              "models": list(spec["allowed"]),
                              "weight": 1, "id": key_id})
                block["keys"] = [entry]
                block["concurrency_and_buffer_size"] = {
                    "concurrency": 1, "buffer_size": 2}
                providers[spec["provider"]] = block
                lists += 1
            else:
                for key in block.get("keys", []):
                    if key.get("models", []) != spec["allowed"]:
                        key["models"] = list(spec["allowed"])
                        lists += 1
        for name in sorted(n for n in providers
                           if n != "local-llama"
                           and n.startswith("local-llama-")
                           and n not in wanted):
            del providers[name]
            removed.append(name)
            lists += 1
        for vk in config.get("governance", {}).get("virtual_keys", []):
            configs = vk.get("provider_configs", [])
            for spec in specs:
                if spec["provider"] == "local-llama":
                    for pc in configs:
                        if (pc.get("provider") == "local-llama"
                                and pc.get("allowed_models", []) != spec["allowed"]):
                            pc["allowed_models"] = list(spec["allowed"])
                            lists += 1
                else:
                    existing = next((pc for pc in configs
                                     if pc.get("provider") == spec["provider"]),
                                    None)
                    if existing is None:
                        configs.append({
                            "provider": spec["provider"], "weight": 1,
                            "allowed_models": list(spec["allowed"]),
                            "key_ids": [key_id]})
                        lists += 1
                    elif existing.get("allowed_models", []) != spec["allowed"]:
                        existing["allowed_models"] = list(spec["allowed"])
                        lists += 1
            kept = [pc for pc in configs if pc.get("provider") not in removed]
            if len(kept) != len(configs):
                vk["provider_configs"] = kept
                lists += 1
        if not lists and gateway_matches_multi(specs, removed):
            return "already-current"
        if lists:
            temporary = BIFROST_CONFIG.with_suffix(".json.sync-tmp")
            with open(temporary, "w", opener=lambda path, flags: os.open(
                    path, flags, 0o600)) as stream:
                stream.write(json.dumps(config, indent=2))
            temporary.replace(BIFROST_CONFIG)
        result = systemctl("restart", BIFROST_UNIT)
        if result.returncode != 0:
            log({"action": "sync_gateway_multi", "residents": residents,
                 "ok": False, "error": result.stderr.strip()[:200]})
            return "restart-failed"
        deadline = time.monotonic() + 15
        while not gateway_matches_multi(specs, removed):
            if time.monotonic() >= deadline:
                log({"action": "sync_gateway_multi", "residents": residents,
                     "ok": False,
                     "error": "live discovery did not match resident aliases"})
                return "verification-failed"
            time.sleep(0.5)
        log({"action": "sync_gateway_multi", "residents": residents, "ok": True,
             "providers": sorted(wanted | {"local-llama"}), "removed": removed,
             "updated_lists": lists})
        return "synced"
    except (OSError, ValueError, KeyError) as exc:
        log({"action": "sync_gateway_multi", "residents": residents,
             "ok": False, "error": str(exc)[:200]})
        return "error"


def sync_opencode_models_multi(specs: list[dict], regged: dict,
                               gateway_primary: str
                               ) -> tuple[str, set[str]] | None:
    """Mirror multi-resident state into opencode.json's bifrost-local provider.

    Generalization of sync_opencode_models: one entry per enabled registry
    model, enabled only while it is resident; a resident's row points at its
    own provider prefix (`local-llama` or `local-llama-<port>`); the
    gateway-primary keeps its alias rows; the default model follows the
    gateway primary. Publishing (atomic replace + symlink re-assert) is
    identical to the single-resident sync.

    Returns (default entry key, resident entry keys) or None on failure.
    """
    source = OPENCODE_CONFIG_LINK if (OPENCODE_CONFIG_LINK.is_symlink()
                                      or OPENCODE_CONFIG_LINK.exists()) \
        else OPENCODE_CONFIG
    try:
        real = Path(os.path.realpath(source))
        data = json.loads(source.read_text())
        entries = data["providers"]["bifrost-local"]["models"]
    except (OSError, ValueError, KeyError) as exc:
        log({"action": "sync_picker", "model": gateway_primary, "ok": False,
             "error": str(exc)[:120]})
        return None

    def mapped_of(entry: dict) -> str:
        model_id = str(entry.get("modelID", ""))
        return model_id.partition("/")[2] if "/" in model_id else model_id

    try:
        enabled = {mid: m for mid, m in models().items()
                   if m.get("enabled")}
    except (OSError, ValueError, KeyError, SystemExit):
        enabled = {}
    provider_of: dict[str, str] = {}
    for spec in specs:
        for alias in spec["allowed"]:
            provider_of[alias] = spec["provider"]
    default_model = expected_id(regged[gateway_primary]) \
        if gateway_primary in regged else gateway_primary

    changed = False
    # One row per enabled registry model; resident rows enabled and pointing
    # at their own provider, everything else disabled on the primary prefix.
    for mid, m in enabled.items():
        mapped = expected_id(m)
        key = next((k for k, v in entries.items()
                    if k == mid or mapped_of(v) == mapped), None)
        if key is None:
            entries[mid] = {"modelID": f"local-llama/{mapped}",
                            "name": m.get("label", mid)}
            key = mid
            changed = True
        entry = entries[key]
        want_id = f"{provider_of.get(mapped, 'local-llama')}/{mapped}"
        if entry.get("modelID") != want_id:
            entry["modelID"] = want_id
            changed = True
        want_disabled = mapped not in provider_of
        if bool(entry.get("disabled", False)) != want_disabled:
            if want_disabled:
                entry["disabled"] = True
            else:
                entry.pop("disabled", None)
            changed = True
    # Alias rows of the gateway-primary model (e.g. gemma's A9 "deep"): one
    # picker row per registry alias, enabled only while that alias is
    # allowed. Added residents carry no alias rows.
    primary_spec = next((spec for spec in specs
                         if spec["provider"] == "local-llama"), None)
    alias_ids: list[str] = []
    if primary_spec is not None:
        model = regged[primary_spec["id"]]
        served = expected_id(model)
        alias_ids = [a for a in model.get("aliases", []) if a != served]
        alias_labels = model.get("alias_labels", {})
        for a in alias_ids:
            akey = next((k for k, v in entries.items() if mapped_of(v) == a),
                        None)
            if akey is None:
                akey = a
                entries[akey] = {"modelID": f"local-llama/{a}",
                                 "name": alias_labels.get(
                                     a, f"{a} · local ({model.get('label', served)})")}
                changed = True
            entry = entries[akey]
            for field, value in model.get("picker_alias_defaults", {}).items():
                if field not in entry:
                    entry[field] = value
                    changed = True
            if entry.get("modelID") != f"local-llama/{a}":
                entry["modelID"] = f"local-llama/{a}"
                changed = True
            if bool(entry.get("disabled", False)):
                entry.pop("disabled", None)
                changed = True
    # Drop entries that no longer correspond to an enabled registry model
    # or to one of the gateway-primary's aliases.
    for key in [k for k, v in entries.items()
                if not any(k == mid or mapped_of(v) == expected_id(m)
                           for mid, m in enabled.items())
                and not any(mapped_of(v) == a for a in alias_ids)]:
        del entries[key]
        changed = True
    # Default model: the gateway-primary's entry, so new chats follow it.
    default_key = next((k for k, v in entries.items()
                        if not v.get("disabled")
                        and (k == default_model
                             or mapped_of(v) == default_model)), None)
    if default_key and data.get("model") != f"bifrost-local/{default_key}":
        data["model"] = f"bifrost-local/{default_key}"
        changed = True
    resident_keys = {k for k, v in entries.items()
                     if not v.get("disabled") and mapped_of(v) in provider_of}
    if default_key is None:
        log({"action": "sync_picker", "model": default_model, "ok": False,
             "error": "no enabled picker entry for the gateway primary"})
        return None
    if not changed:
        return default_key, resident_keys
    temporary = real.with_name(real.name + ".picker-tmp")
    try:
        with open(temporary, "w", opener=lambda path, flags: os.open(
                path, flags, 0o600)) as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, real)
        # Re-assert the symlink over the watched dir entry so a running
        # opencode serve reloads; harmless when no link exists.
        if OPENCODE_CONFIG_LINK.parent.is_dir():
            link_tmp = OPENCODE_CONFIG_LINK.with_name(
                OPENCODE_CONFIG_LINK.name + ".link-tmp")
            try:
                os.symlink(str(real), link_tmp)
            except FileExistsError:
                link_tmp.unlink()
                os.symlink(str(real), link_tmp)
            os.replace(link_tmp, OPENCODE_CONFIG_LINK)
    except OSError as exc:
        log({"action": "sync_picker", "model": default_model, "ok": False,
             "error": str(exc)[:120]})
        return None
    log({"action": "sync_picker", "model": default_model, "ok": True,
         "models": sorted(entries)})
    return default_key, resident_keys


def sync_opencode_models(allowed: list[str], model: dict) -> str | None:
    """Mirror model residency into opencode.json's bifrost-local provider.

    The web UI's model picker reads this file. OpenCode cannot gray out an
    unavailable model — a `disabled` entry is hidden from the picker — so the
    design is: keep an entry for every registry-enabled local model, mark the
    non-resident ones disabled, and point the top-level default model at the
    resident entry so every new chat starts on the loaded model. Entries keep
    their existing shape (modelID/name/limit); only membership, the disabled
    flag and the default change. local-model owns the bifrost-local.models
    block plus the default; other top-level keys are untouched.

    Returns the resident entry key (the id sessions should be pinned to), or
    None when the config could not be read or written.

    The running serve instance loads this config once at startup and only
    reloads on filesystem events in its watched config dir (the Paradev hooks
    dir, which holds a symlink to this file). So a change is published by
    (1) atomically replacing the real file, then (2) atomically re-asserting
    the symlink — the rename events make the live server reload its model
    list without a restart.
    """
    source = OPENCODE_CONFIG_LINK if (OPENCODE_CONFIG_LINK.is_symlink()
                                      or OPENCODE_CONFIG_LINK.exists()) \
        else OPENCODE_CONFIG
    try:
        real = Path(os.path.realpath(source))
        data = json.loads(source.read_text())
        entries = data["providers"]["bifrost-local"]["models"]
    except (OSError, ValueError, KeyError) as exc:
        log({"action": "sync_picker", "model": expected_id(model), "ok": False,
             "error": str(exc)[:120]})
        return None

    def maps_to(entry: dict, name: str) -> bool:
        mapped = str(entry.get("modelID", "")).removeprefix("local-llama/")
        return mapped == name

    try:
        enabled = {mid: m for mid, m in models().items()
                   if m.get("enabled")}
    except (OSError, ValueError, KeyError, SystemExit):
        enabled = {}
    resident = expected_id(model)

    changed = False
    # Refresh entries for every registry-enabled model; non-resident ones
    # are disabled rather than removed, so the catalog tracks the registry.
    for mid, m in enabled.items():
        mapped = expected_id(m)
        key = next((k for k, v in entries.items()
                    if k == mid or maps_to(v, mapped)), None)
        if key is None:
            entries[mid] = {"modelID": f"local-llama/{mapped}",
                           "name": m.get("label", mid)}
            key = mid
            changed = True
        want_disabled = mapped not in allowed
        entry = entries[key]
        if bool(entry.get("disabled", False)) != want_disabled:
            if want_disabled:
                entry["disabled"] = True
            else:
                entry.pop("disabled", None)
            changed = True
    # Alias entries (e.g. gemma's A9 "deep"): one picker row per registry
    # alias, enabled only while the owning model is resident. Without this
    # the drop loop below deleted the alias row on every switch (defect
    # found 2026-12-02 during the A9 live test).
    alias_ids = [a for a in model.get("aliases", []) if a != resident]
    alias_labels = model.get("alias_labels", {})
    for a in alias_ids:
        akey = next((k for k, v in entries.items() if maps_to(v, a)), None)
        if akey is None:
            akey = a
            entries[akey] = {"modelID": f"local-llama/{a}",
                             "name": alias_labels.get(
                                 a, f"{a} · local ({model.get('label', resident)})")}
            changed = True
        want_disabled = a not in allowed
        entry = entries[akey]
        for field, value in model.get("picker_alias_defaults", {}).items():
            if field not in entry:
                entry[field] = value
                changed = True
        if bool(entry.get("disabled", False)) != want_disabled:
            if want_disabled:
                entry["disabled"] = True
            else:
                entry.pop("disabled", None)
            changed = True
    # Drop entries that no longer correspond to an enabled registry model
    # or to one of the resident's aliases.
    for key in [k for k, v in entries.items()
                if not any(k == mid or maps_to(v, expected_id(m))
                           for mid, m in enabled.items())
                and not any(maps_to(v, a) for a in alias_ids)]:
        del entries[key]
        changed = True
    # Default model: always the resident entry, so new chats follow the load.
    resident_key = next((k for k, v in entries.items()
                         if not v.get("disabled")
                         and (k == resident or maps_to(v, resident))), None)
    if resident_key and data.get("model") != f"bifrost-local/{resident_key}":
        data["model"] = f"bifrost-local/{resident_key}"
        changed = True
    if not changed:
        return resident_key
    temporary = real.with_name(real.name + ".picker-tmp")
    try:
        with open(temporary, "w", opener=lambda path, flags: os.open(
                path, flags, 0o600)) as stream:
            stream.write(json.dumps(data, indent=2) + "\n")
        os.replace(temporary, real)
        # Re-assert the symlink over the watched dir entry so a running
        # opencode serve reloads; harmless when no link exists.
        if OPENCODE_CONFIG_LINK.parent.is_dir():
            link_tmp = OPENCODE_CONFIG_LINK.with_name(
                OPENCODE_CONFIG_LINK.name + ".link-tmp")
            try:
                os.symlink(str(real), link_tmp)
            except FileExistsError:
                link_tmp.unlink()
                os.symlink(str(real), link_tmp)
            os.replace(link_tmp, OPENCODE_CONFIG_LINK)
    except OSError as exc:
        log({"action": "sync_picker", "model": resident, "ok": False,
             "error": str(exc)[:120]})
        return None
    log({"action": "sync_picker", "model": resident, "ok": True,
         "models": sorted(entries)})
    return resident_key


def opencode_server_port() -> int | None:
    """Loopback port of the running opencode serve instance, or None."""
    try:
        out = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True,
                             timeout=5).stdout
        for line in out.splitlines():
            if 'users:(("opencode"' in line:
                return int(line.split()[3].rsplit(":", 1)[-1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def retarget_sessions_multi(default_key: str | None,
                            resident_keys: set[str]) -> int:
    """Point stale sessions at the default resident model.

    Multi-resident rule: retarget a session only if its pinned picker entry
    is no longer resident-enabled — sessions pinned to a still-resident
    model (primary, added resident, or the primary's alias rows) stay put.
    With a single resident this is exactly the old behavior. Best-effort:
    any failure returns -1 and is logged, never fatal to the switch.
    """
    if not default_key:
        return 0
    port = opencode_server_port()
    if not port:
        return -1
    try:
        import base64
        import urllib.error
        import urllib.request
        password = json.loads(
            OPENCODE_CONFIG_LINK.parent.joinpath("service.json").read_text()
        )["password"]
        headers = {
            "Authorization": "Basic " + base64.b64encode(
                f"opencode:{password}".encode()).decode(),
            "Content-Type": "application/json",
        }
        base = f"http://127.0.0.1:{port}"
        req = urllib.request.Request(f"{base}/api/session?limit=100",
                                     headers=headers)
        sessions = json.loads(urllib.request.urlopen(req, timeout=5).read())["data"]
        retargeted = 0
        for session in sessions:
            current = session.get("model") or {}
            if (current.get("providerID") != "bifrost-local"
                    or current.get("id") in resident_keys):
                continue
            body = json.dumps({
                "model": {"providerID": "bifrost-local", "id": default_key},
            }).encode()
            req = urllib.request.Request(
                f"{base}/api/session/{session['id']}/model", data=body,
                headers=headers, method="POST")
            urllib.request.urlopen(req, timeout=5)
            retargeted += 1
        return retargeted
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return -1


def retarget_sessions(resident_key: str | None) -> int:
    """Single-resident wrapper: every non-resident pin moves to the resident."""
    return retarget_sessions_multi(resident_key,
                                   {resident_key} if resident_key else set())


def drain_requests(model: dict) -> str:
    """Wait, bounded, for in-flight requests to finish before an unload.

    Timeout is not permission to interrupt: the caller must refuse the stop
    when a request is still in flight.
    """
    seen = processing_slots(model)
    if seen is None:
        log({"action": "drain", "model": model["id"], "result": "unknown"})
        return "unknown"
    if seen == 0:
        log({"action": "drain", "model": model["id"], "result": "idle"})
        return "idle"
    deadline = time.monotonic() + DRAIN_TIMEOUT_S
    while seen > 0 and time.monotonic() < deadline:
        time.sleep(DRAIN_POLL_S)
        seen = processing_slots(model)
        if seen is None:
            return "unknown"
    if seen > 0:
        log({"action": "drain", "model": model["id"], "result": "timeout",
             "still_processing": seen})
        return f"timeout with {seen} request(s) still in flight"
    log({"action": "drain", "model": model["id"], "result": "drained"})
    return "drained"


def log(event: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    try:
        if LOG.exists() and LOG.stat().st_size > LOG_ROTATE_BYTES:
            LOG.replace(LOG.with_suffix(".log.1"))
    except OSError:
        pass
    event = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
    with LOG.open("a") as f:
        f.write(json.dumps(event) + "\n")


def running(regged: dict) -> list[str]:
    return [m["id"] for m in regged.values() if unit_active(m["unit"])]


def describe(model: dict) -> str:
    state = unit_active_state(model["unit"])
    label = {"active": "running", "activating": "starting",
             "deactivating": "stopping", "reloading": "reloading",
             "failed": "failed"}.get(state, "stopped")
    flag = "" if model.get("enabled") else "  [disabled]"
    return (
        f"{model['id']:<22} {label:<8} port {model['port']:<6} "
        f"VRAM ~{model['vram_mib'] / 1024:.1f} GiB  {model['label']}{flag}"
    )


def cmd_list(regged: dict) -> int:
    for model in regged.values():
        print(describe(model))
    print()
    print("gateway: http://127.0.0.1:18081/v1  (model ids stay local-llama/<alias>)")
    return 0


def backend_key() -> str | None:
    """The credential the model server itself requires. Read from the registry's
    api_key_file; never printed. Only the local operator account can read it."""
    try:
        path = registry().get("api_key_file")
    except (OSError, ValueError, KeyError):
        return None
    if not path:
        return None
    try:
        return Path(path).read_text().strip() or None
    except OSError:
        return None


def served_model(port: int = 18080) -> str | None:
    """What the backend says it is serving. llama-server ignores the requested
    model name, so this is the only honest answer."""
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models")
    key = backend_key()
    if key:
        request.add_header("Authorization", "Bearer " + key)
    try:
        with OPENER.open(request, timeout=2) as r:
            data = json.load(r)
        return ",".join(m.get("id", "?") for m in data.get("data", [])) or None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def status_units(regged: dict) -> dict:
    """Bounded, read-only owner snapshot. Missing observations stay unknown."""
    units = list(dict.fromkeys(m["unit"] for m in regged.values()))
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show",
             "--property=Id,ActiveState,MainPID,ControlGroup,MemoryCurrent", *units],
            capture_output=True, text=True, env=env(), timeout=4,
        )
    except (OSError, subprocess.TimeoutExpired):
        return {}
    if result.returncode:
        return {}
    states = {}
    for block in result.stdout.strip().split("\n\n"):
        fields = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if fields.get("Id"):
            states[fields["Id"]] = fields
    return states


def observed_engine(model: dict, owner: dict) -> str:
    """Corroborate owner executable/mapped backend; never infer from GPU usage."""
    configured = model.get("engine", "unknown")
    pid = owner.get("MainPID", "0")
    if not pid.isdigit() or int(pid) <= 0:
        return f"{configured} (configured; process unverified)"
    try:
        proc = Path("/proc") / pid
        exe = (proc / "exe").resolve(strict=True).name
        cgroup = (proc / "cgroup").read_text()
        expected_group = owner.get("ControlGroup", "")
        if not expected_group:
            return f"{configured} (configured; control group unknown)"
        observed_groups = [line.split(":", 2)[2] for line in cgroup.splitlines()
                           if len(line.split(":", 2)) == 3]
        if not any(group == expected_group or group.startswith(expected_group.rstrip("/") + "/")
                   for group in observed_groups):
            return f"{configured} (configured; owner mismatch)"
        mappings = (proc / "maps").read_text()
    except (OSError, IndexError):
        return f"{configured} (configured; process unknown)"
    if configured == "llama.cpp":
        if exe != "llama-server":
            return f"{configured} (configured; executable mismatch)"
        backends = [label for library, label in
                    (("libggml-vulkan", "Vulkan"), ("libggml-cuda", "CUDA"))
                    if library in mappings]
        backend = " + ".join(backends) if backends else "no GPU backend"
        return f"llama.cpp / {backend} library mapped (execution/offload not sampled)"
    return f"{configured} (configured; owner PID {pid}; backend unverified)"


def cmd_status(regged: dict) -> int:
    owners = status_units(regged)
    active = [mid for mid, m in regged.items()
              if owners.get(m["unit"], {}).get("ActiveState") == "active"]
    print(f"LOCAL inference — sampled {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    print("gateway: Bifrost (workstation only; not cloud LiteLLM)")
    free = vram_free_mib()
    print(f"active registered models: {', '.join(active) if active else 'none observed'}")
    if len(owners) != len({m["unit"] for m in regged.values()}):
        print("warning: incomplete systemd observations; resident ownership UNKNOWN")
    print(f"GPU free: {free} MiB" if free is not None else "GPU free: unknown")
    available = ram_available_mib()
    print(f"RAM available: {available} MiB" if available is not None
          else "RAM available: unknown")
    served = served_model()
    if served:
        print(f"backend 18080 serves: {served}")
    for model_id in active:
        m = regged[model_id]
        # An `add` resident serves its secondary port, not the registry port.
        port = read_port_state(model_id) or int(m["port"])
        local_served = served_model(port)
        if local_served and local_served != expected_id(m):
            print(
                f"  warning: unit {model_id} (port {port}) is running but the "
                f"backend reports '{local_served}'. Clients asking for another "
                "model name still get this one."
            )
    for model_id in active:
        m = regged[model_id]
        port = read_port_state(model_id) or int(m["port"])
        probe = dict(m, port=port) if port != int(m["port"]) else m
        ok = model_health_ok(probe)
        print(f"  engine: {observed_engine(m, owners.get(m['unit'], {}))}")
        print(f"  {model_id}: unit {m['unit']} on 127.0.0.1:{port} "
              f"health {'ok' if ok else 'NOT ok'}")
    for mid, m in regged.items():
        state = owners.get(m["unit"], {}).get("ActiveState")
        if state in {"activating", "deactivating", "failed"}:
            print(f"  {mid}: {state} ({m.get('engine', 'unknown')} configured)")
    gateway = health_ok(18081) or port_open(18081)
    print(f"gateway 18081: {'reachable' if gateway else 'down'}")
    if not active and not served:
        print("note: no ready registered model verified; loading, failed, unmanaged "
              "or unobservable engines are possible.")
    if served and not active:
        print("warning: backend is serving without a verified active registry owner.")
    print("identity: HTTP model and unit process sampled separately; socket ownership unverified")
    return 0


def admit_token() -> str | None:
    """Read the control bearer token; never print or log it."""
    try:
        value = ADMIT_TOKEN_PATH.read_text().strip()
    except OSError:
        return None
    return value or None


def admit_control(method: str, path: str, body: dict | None = None,
                  timeout: float = ADMIT_TIMEOUT_S) -> tuple[int, dict]:
    """Call the sidecar control API directly. (0, {"error": ...}) if dead."""
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    token = admit_token()
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(ADMIT_CONTROL.rstrip("/") + path,
                                     data=data, headers=headers, method=method)
    try:
        with OPENER.open(request, timeout=timeout) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as exc:
        status, raw = exc.code, exc.read()
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, {"error": f"control unreachable: {exc}"}
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = {"error": "control returned non-JSON"}
    return status, payload if isinstance(payload, dict) else {}


def _admit_count(payload: dict, key: str) -> int | None:
    value = payload.get(key)
    return value if type(value) is int and value >= 0 else None


def admission_status() -> dict:
    """Live gate snapshot. Unreachable/invalid means unknown, never zero."""
    status, payload = admit_control("GET", "/status")
    unknown = {"reachable": False, "paused": None, "reason": None,
               "active_slots": None, "max_slots": None,
               "effective_max_slots": None, "floor_cap": None,
               "floor_violations": None, "queue": None, "generation": None}
    if status != 200 or payload.get("ok") is not True:
        error = payload.get("error")
        if isinstance(error, dict):
            error = error.get("message") or error.get("code")
        if status:
            detail = str(error or payload.get("reason") or "unexpected response")
            detail = f"HTTP {status}: {detail}"
        else:
            detail = f"control unreachable: {error or 'no answer from control'}"
        unknown["reason"] = detail
        return unknown
    paused = payload.get("paused")
    reason = payload.get("reason")
    return {
        "reachable": True,
        "paused": paused if isinstance(paused, bool) else None,
        "reason": reason if isinstance(reason, str) or reason is None else str(reason),
        "active_slots": _admit_count(payload, "active_slots"),
        "max_slots": _admit_count(payload, "max_slots"),
        "effective_max_slots": _admit_count(payload, "effective_max_slots"),
        "floor_cap": _admit_count(payload, "floor_cap"),
        "floor_violations": _admit_count(payload, "floor_violations"),
        "queue": _admit_count(payload, "queue"),
        "generation": _admit_count(payload, "generation"),
    }


def capacity_admission() -> dict:
    """T04 capacity field from the live gate; unknown when control is dead."""
    snapshot = admission_status()
    if not snapshot.get("reachable"):
        return {"gate": "unknown", "reason": "control unreachable"}
    return {
        "gate": "paused" if snapshot.get("paused") is True else
                "running" if snapshot.get("paused") is False else "unknown",
        "max_slots": snapshot.get("max_slots"),
        "active_slots": snapshot.get("active_slots"),
        "queued": snapshot.get("queue"),
        "floor_cap": snapshot.get("floor_cap"),
        "floor_violations": snapshot.get("floor_violations"),
        "reason": snapshot.get("reason"),
    }


def _admission_action_result(action: str, status: int, payload: dict) -> dict:
    ok = status == 200 and payload.get("ok") is True
    error = payload.get("error")
    if isinstance(error, dict):
        error = error.get("message") or error.get("code")
    result = {
        "action": action,
        "ok": ok,
        "reachable": status != 0,
        "status": status,
        "paused": payload.get("paused")
        if isinstance(payload.get("paused"), bool) else None,
        "reason": payload.get("reason"),
    }
    if not ok:
        result["error"] = str(error or f"control returned HTTP {status or 'no answer'}")
    return result


def admission_pause(reason: str | None = None) -> dict:
    """POST /pause. The gate closes to new leases; existing leases survive."""
    status, payload = admit_control(
        "POST", "/pause", {"reason": reason or "operator request"})
    return _admission_action_result("pause", status, payload)


def admission_resume() -> dict:
    """POST /resume. Reversible; this is the disable restore step."""
    status, payload = admit_control("POST", "/resume", {})
    return _admission_action_result("resume", status, payload)


def cmd_admission(args: list[str], confirmed: bool, dry_run: bool) -> int:
    """`admission status|pause|resume`. Pause/resume need explicit --yes."""
    sub = args[0] if args else ""
    rest = list(args[1:])
    if sub == "status":
        if [a for a in rest if a != "--json"]:
            print("usage: local-model admission status [--json]")
            return 2
        snapshot = admission_status()
        if "--json" in rest:
            print(json.dumps(snapshot, indent=2))
            return 0
        state = ("paused" if snapshot.get("paused") is True else
                 "running" if snapshot.get("paused") is False else "unknown")
        slots = (f"{snapshot.get('active_slots')}/{snapshot.get('effective_max_slots')}"
                 if snapshot.get("reachable") and snapshot.get("active_slots") is not None
                 else "unknown")
        queue = snapshot.get("queue") if snapshot.get("reachable") else "unknown"
        reason = f"; reason: {snapshot.get('reason')}" if snapshot.get("reason") else ""
        print(f"admission: {state}; slots {slots}; queue {queue}{reason}")
        if not snapshot.get("reachable"):
            print(f"warning: {snapshot.get('reason') or 'control unreachable'}")
        return 0
    if sub in {"pause", "resume"}:
        reason = "operator request"
        leftovers = []
        index = 0
        while index < len(rest):
            if rest[index] == "--reason" and sub == "pause":
                if index + 1 >= len(rest):
                    print("--reason needs a value")
                    return 2
                reason = rest[index + 1]
                index += 2
            elif rest[index] == "--json":
                index += 1
            else:
                leftovers.append(rest[index])
                index += 1
        if leftovers:
            print(f"unexpected argument {leftovers[0]!r}")
            return 2
        if not confirmed and not dry_run:
            print(f"refusing: admission {sub} changes the gate; repeat with --yes")
            return 1
        if dry_run:
            print(f"dry run: would {sub} admission"
                  + (f" (reason: {reason})" if sub == "pause" else ""))
            if sub == "pause":
                print("restore: local-model admission resume --yes")
            return 0
        result = admission_pause(reason) if sub == "pause" else admission_resume()
        print(json.dumps(result, indent=2))
        return 0 if result["ok"] else 1
    print("usage: local-model admission {status [--json]|pause [--reason TEXT] [--yes]|resume [--yes]}")
    return 2


def external_vram_by_pid() -> dict[int, int]:
    """Measured compute allocations by pid. Empty means unknown, not zero."""
    try:
        rows = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True).stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    measured = {}
    for row in rows:
        parts = [value.strip() for value in row.split(",")]
        if len(parts) < 2:
            continue
        try:
            pid, mib = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if pid > 0 and mib >= 0:
            measured[pid] = mib
    return measured


def external_unit_fields(name: str, unit: str) -> dict | None:
    """Read-only `systemctl show` for one EXTERNAL_UNITS entry, or None."""
    try:
        result = systemctl("show", "-p", "Id", "-p", "ActiveState",
                           "-p", "MainPID", unit, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines()
                  if "=" in line)
    if fields.get("Id") != unit:
        return None
    try:
        pid = int(fields.get("MainPID") or 0)
    except ValueError:
        pid = 0
    return {"name": name, "unit": unit,
            "active": fields.get("ActiveState") in {"active", "activating", "reloading"},
            "pid": pid or None}


def external_holders() -> list[dict]:
    """Detect (never stop) desktop/visual apps that may hold GPU memory.

    Units come from `systemctl show`, processes from a conservative /proc cmdline
    scan, VRAM only from a measurement. Unmeasurable values stay null.
    """
    measured = external_vram_by_pid()
    holders = []
    for name, spec in EXTERNAL_UNITS.items():
        fields = external_unit_fields(name, spec["unit"])
        if not fields or not (fields["active"] or fields["pid"]):
            continue
        pid = fields["pid"]
        holders.append({
            "name": name,
            "pid": pid,
            "vram_mib": measured.get(pid) if pid else None,
            "unit": spec["unit"],
            "stoppable": name in FREEVRAM_UNITS,
            "guard": freevram_guard(name) if fields["active"] and name in FREEVRAM_UNITS
            else None,
            "source": "systemd",
        })
    seen = {(row["name"], row["pid"]) for row in holders}
    try:
        entries = list(PROC_DIR.iterdir())
    except OSError:
        entries = []
    shell_comms = {"bash", "sh", "dash", "zsh", "fish"}
    for entry in entries:
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in {os.getpid(), os.getppid()}:
            continue
        try:
            if (entry / "comm").read_text().strip() in shell_comms:
                continue
            cmdline = (entry / "cmdline").read_bytes().replace(
                b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "local-model external" in cmdline:
            continue
        targets = cmdline.split(maxsplit=1)[:1]
        venv = EXTERNAL_VENV_RE.search(cmdline)
        if venv:
            targets.append(venv.group(0).strip())
        for name, pattern in EXTERNAL_PROC_PATTERNS:
            if not any(pattern.search(target) for target in targets):
                continue
            if (name, pid) not in seen:
                holders.append({
                    "name": name, "pid": pid, "vram_mib": measured.get(pid),
                    "unit": None, "stoppable": False, "guard": None,
                    "source": "proc-cmdline",
                })
                seen.add((name, pid))
            break
    holders.sort(key=lambda row: (row["name"], row["pid"] or 0))
    return holders


def cmd_external(args: list[str]) -> int:
    """`external list [--json]`: read-only app detection, no GPU actions."""
    if not args or args[0] != "list":
        print("usage: local-model external list [--json]")
        return 2
    rest = [arg for arg in args[1:] if arg != "--json"]
    if rest:
        print(f"unexpected argument {rest[0]!r}")
        return 2
    holders = external_holders()
    if "--json" in args[1:]:
        print(json.dumps({"holders": holders}, indent=2))
        return 0
    print(f"LOCAL external apps — {len(holders)} detected (read-only)")
    if not holders:
        print("none detected")
        return 0
    for row in holders:
        vram = f"{row['vram_mib']} MiB" if row["vram_mib"] is not None else "unknown"
        pid = row["pid"] if row["pid"] is not None else "unknown"
        unit = row["unit"] or "-"
        guard = f" guard={row['guard']}" if row["guard"] else ""
        print(f"{row['name']:<12} pid={pid!s:<8} vram={vram:<10} "
              f"unit={unit:<44} stoppable={'yes' if row['stoppable'] else 'no'}{guard} "
              f"source={row['source']}")
    return 0


def cmd_capacity(regged: dict, json_mode: bool = False) -> int:
    """Read-only capacity snapshot for agents, the tray and the admission gate.

    Never writes and never takes the mutation lock. Unknown readings are null
    plus a reason, not a fabricated zero.
    """
    sampled = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    gpu = gpu_memory()
    ram = ram_memory()
    owners = status_units(regged)
    active = [mid for mid, model in regged.items()
              if owners.get(model["unit"], {}).get("ActiveState") == "active"]
    residents = []
    for mid in active:
        model = regged[mid]
        port = read_port_state(mid) or int(model["port"])
        probe = dict(model, port=port) if port != int(model["port"]) else model
        residents.append({
            "id": mid,
            "port": port,
            "engine": model.get("engine", "unknown"),
            "unit": model["unit"],
            "state": owners.get(model["unit"], {}).get("ActiveState", "unknown"),
            "health": model_health_ok(probe),
            "served": served_model(port),
            "vram_mib": int(model.get("vram_mib") or 0),
            "ram_mib": int(model.get("ram_mib") or 0),
            "slots": int(model.get("slots") or 1),
            "live_slots": live_slots(probe),
            "peak_vram_mib": peak_vram_mib(model),
            "peak_ram_mib": peak_ram_mib(model),
        })
    external = []
    if gpu is not None:
        for holder in foreign_gpu_holders(regged):
            external.append({
                "pid": holder.get("pid"),
                "comm": holder.get("comm"),
                "mib": holder.get("mib"),
                "name": holder.get("name"),
                "unit": holder.get("unit"),
                "stoppable": holder.get("stoppable", False),
                "guard": holder.get("guard"),
            })
    reasons = []
    if gpu is None:
        reasons.append("gpu_unavailable")
    if ram is None:
        reasons.append("ram_unavailable")
    if not owners:
        reasons.append("systemd_observations_unavailable")
    gateway = {"port": 18081,
               "reachable": bool(health_ok(18081) or port_open(18081))}
    team_state = read_team_state()
    if not team_matches(team_state, active):
        team_state = {}
    reservation_rows, reservation_error = read_reservations()
    active_res = active_reservations(reservation_rows)
    reserved_vram, reserved_ram = reserved_totals(active_res)
    if reservation_error:
        reasons.append(reservation_error)
    effective_free = (max(0, gpu["free_mib"] - reserved_vram)
                      if gpu is not None else None)
    effective_ram = (max(0, ram["available_mib"] - reserved_ram)
                     if ram is not None else None)
    payload = {
        "schema": 1,
        "sampled_at": sampled,
        "freshness_s": 0,
        "gpu": gpu,
        "ram": ram,
        "reserve": {"vram_mib": VRAM_RESERVE_MIB, "ram_mib": RAM_RESERVE_MIB},
        "residents": residents,
        "external_gpu": external,
        "reservations": active_res,
        "reservations_source": ("file" if RESERVATIONS.exists() else "none"),
        "reserved": {"vram_mib": reserved_vram, "ram_mib": reserved_ram},
        "effective_free_mib": effective_free,
        "effective_available_mib": effective_ram,
        "gateway": gateway,
        "admission": capacity_admission(),
        "reasons": reasons,
        "team": team_state.get("team"),
        "phase": team_state.get("phase"),
    }
    if json_mode:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"LOCAL capacity — sampled {sampled}")
    if gpu:
        print(f"GPU: {gpu['free_mib']} MiB free / {gpu['total_mib']} MiB total "
              f"({gpu['used_mib']} MiB used)")
    else:
        print("GPU: unknown")
    if ram:
        print(f"RAM: {ram['available_mib']} MiB available / "
              f"{ram['total_mib']} MiB total")
    else:
        print("RAM: unknown")
    print("residents: " + (", ".join(
        f"{r['id']}@{r['port']} ({r['engine']}, "
        f"{'ok' if r['health'] else 'NOT ok'})" for r in residents)
        if residents else "none"))
    if external:
        print("external GPU: " + "; ".join(
            f"{h['comm']} (pid {h['pid']}, {h['mib']} MiB)" for h in external))
    else:
        print("external GPU: none observed")
    print(f"gateway 18081: {'reachable' if gateway['reachable'] else 'down'}")
    if reserved_vram or reserved_ram:
        print(f"reserved: {reserved_vram} MiB VRAM, {reserved_ram} MiB RAM")
        print(f"effective free: {effective_free} MiB VRAM, "
              f"{effective_ram} MiB RAM")
    if team_state.get("team"):
        print(f"team: {team_state['team']} / {team_state.get('phase', 'unknown')}")
    gate = payload["admission"]
    gate_line = f"admission: {gate['gate']}"
    if gate["gate"] != "unknown":
        slots = (f"{gate['active_slots']}/{gate['max_slots']}"
                 if gate["active_slots"] is not None and gate["max_slots"] is not None
                 else "unknown")
        gate_line += f"; slots {slots}; queue {gate['queued']}"
        if gate["floor_violations"]:
            gate_line += f"; floor violations {gate['floor_violations']}"
    if gate.get("reason"):
        gate_line += f"; reason: {gate['reason']}"
    print(gate_line)
    if reasons:
        print("reasons: " + ", ".join(reasons))
    return 0


# --- Team model (desired phase plan; T05, 2026-12-06) ----------------------
# Only one large model fits on this GPU, so a team is a phase plan, not
# co-residency: brain and pool are loaded one at a time through the existing
# switch path. teams.json is desired state; team-state.json records the last
# successfully loaded team/phase. active.json remains the only record of what
# is actually resident.
BUILTIN_TEAM_IDS = ("development", "independent-engineering", "high-speed-execution")
TEAM_PHASE_NAMES = ("brain", "pool")
TEAM_STATE_PHASES = TEAM_PHASE_NAMES + ("co-resident", "down")


class TeamError(ValueError):
    """A refused team request, carrying the CLI exit code to use."""

    def __init__(self, message: str, code: int = 1):
        super().__init__(message)
        self.code = code


def teams_config_path() -> Path:
    return Path(os.environ.get(
        "LOCAL_MODEL_TEAMS_JSON", str(HOME / ".config/local-models/teams.json")))


def team_state_path() -> Path:
    return Path(os.environ.get(
        "LOCAL_MODEL_TEAM_STATE_JSON", str(STATE_DIR / "team-state.json")))


def read_team_state(path: Path | None = None) -> dict:
    """Last successfully loaded team/phase, or {} when missing/unreadable."""
    target = Path(path) if path is not None else team_state_path()
    try:
        data = json.loads(target.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_team_state(team: str, phase: str, model: str, step: int,
                     path: Path | None = None,
                     extra: dict | None = None) -> None:
    """Record actual team/phase only after a verified load. Never active.json."""
    target = Path(path) if path is not None else team_state_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": 1,
        "team": team,
        "phase": phase,
        "model": model,
        "step": int(step),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if isinstance(extra, dict):
        payload.update(extra)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temp, target)


def _team_string(value, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TeamError(f"{label} must be a nonempty string", 2)
    return value


def validate_teams(data) -> dict:
    """Structural checks only. Registry membership is checked at load time so a
    pending or provisional preset can still be listed honestly."""
    if not isinstance(data, dict):
        raise TeamError("teams.json must be a JSON object", 2)
    if data.get("version") != 1:
        raise TeamError("teams.json version must be 1", 2)
    teams = data.get("teams")
    pools = data.get("pools")
    if not isinstance(teams, dict) or not teams:
        raise TeamError("teams.json needs a nonempty 'teams' object", 2)
    if not isinstance(pools, dict) or not pools:
        raise TeamError("teams.json needs a nonempty 'pools' object", 2)
    missing = [team_id for team_id in BUILTIN_TEAM_IDS if team_id not in teams]
    if missing:
        raise TeamError("teams.json is missing built-in team(s): "
                        + ", ".join(missing), 2)
    for pool_id, pool in pools.items():
        if not isinstance(pool, dict):
            raise TeamError(f"pool {pool_id} must be an object", 2)
        _team_string(pool.get("model"), f"pool {pool_id} model")
        for key in ("slots_target", "slots_configured"):
            value = pool.get(key)
            if type(value) is not int or value < 0:
                raise TeamError(
                    f"pool {pool_id} {key} must be a nonnegative integer", 2)
        if pool["slots_target"] < 1:
            raise TeamError(f"pool {pool_id} slots_target must be at least 1", 2)
        if pool["slots_configured"] > pool["slots_target"]:
            raise TeamError(
                f"pool {pool_id} slots_configured exceeds slots_target", 2)
    for team_id, team in teams.items():
        if not isinstance(team, dict):
            raise TeamError(f"team {team_id} must be an object", 2)
        _team_string(team.get("brain"), f"team {team_id} brain")
        pool_key = _team_string(team.get("pool"), f"team {team_id} pool")
        if pool_key not in pools:
            raise TeamError(f"team {team_id} names unknown pool {pool_key}", 2)
        phases = team.get("phases")
        if not isinstance(phases, list) or not phases:
            raise TeamError(f"team {team_id} needs a nonempty phases list", 2)
        for phase in phases:
            if phase not in TEAM_PHASE_NAMES:
                raise TeamError(
                    f"team {team_id} has unknown phase {phase!r}", 2)
        state = team.get("state", "ready")
        if state not in {"ready", "pending", "provisional"}:
            raise TeamError(
                f"team {team_id} state must be ready, pending or provisional", 2)
        mode = team.get("mode", "phase")
        if mode not in {"phase", "co-resident"}:
            raise TeamError(
                f"team {team_id} mode must be phase or co-resident", 2)
        companion = team.get("companion_service")
        if companion is not None and (
            mode != "co-resident" or not isinstance(companion, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*\.service", companion)
        ):
            raise TeamError(f"team {team_id} has an invalid companion service", 2)
        members = team.get("members")
        if members is not None:
            if not isinstance(members, list) or not members:
                raise TeamError(
                    f"team {team_id} members must be a nonempty list", 2)
            for member in members:
                if not isinstance(member, dict):
                    raise TeamError(
                        f"team {team_id} members entries must be objects", 2)
                _team_string(member.get("role"),
                             f"team {team_id} member role")
                _team_string(member.get("model"),
                             f"team {team_id} member model")
    return data


def load_teams(path: Path | None = None) -> dict:
    target = Path(path) if path is not None else teams_config_path()
    try:
        data = json.loads(target.read_text())
    except OSError as exc:
        raise TeamError(f"cannot read {target}: {exc}", 2)
    except ValueError as exc:
        raise TeamError(f"{target} is not valid JSON: {exc}", 2)
    return validate_teams(data)


def team_phase_step(team_id: str, team: dict, phase: str,
                    previous: dict | None = None) -> int:
    """Index in the phase plan. A repeated phase (brain review after pool)
    advances when the previous state was the earlier phase; reloading the same
    team/phase is idempotent."""
    phases = team["phases"]
    if phase not in phases:
        raise TeamError(
            f"team {team_id} has no {phase} phase "
            f"(phases: {' -> '.join(phases)})", 2)
    previous = previous or {}
    prev_step = previous.get("step")
    same = (previous.get("team") == team_id
            and previous.get("phase") == phase
            and type(prev_step) is int
            and 0 <= prev_step < len(phases)
            and phases[prev_step] == phase)
    if same:
        return prev_step
    start = 0
    if (previous.get("team") == team_id and type(prev_step) is int
            and 0 <= prev_step < len(phases)):
        start = prev_step + 1
    for index in range(start, len(phases)):
        if phases[index] == phase:
            return index
    for index in range(0, start):
        if phases[index] == phase:
            return index
    raise TeamError(f"team {team_id} has no {phase} phase", 2)


def team_target(data: dict, team_id: str, phase: str | None,
                previous: dict | None = None) -> dict:
    """Resolve a team/phase request to exactly one model; never a resident set."""
    teams = data["teams"]
    if team_id not in teams:
        raise TeamError(
            f"unknown team {team_id!r} (known: {', '.join(teams)})", 2)
    team = teams[team_id]
    selected = "brain" if phase is None else phase.strip()
    if selected not in TEAM_PHASE_NAMES:
        raise TeamError(f"unknown phase {selected!r} (brain|pool)", 2)
    if selected not in team["phases"]:
        raise TeamError(
            f"team {team_id} has no {selected} phase "
            f"(phases: {' -> '.join(team['phases'])})", 2)
    if selected == "brain":
        pool_id = None
        model_id = team["brain"]
    else:
        pool_id = team["pool"]
        model_id = data["pools"][pool_id]["model"]
    step = team_phase_step(team_id, team, selected, previous)
    return {
        "team": team_id,
        "phase": selected,
        "model": model_id,
        "pool": pool_id,
        "step": step,
        "phases": list(team["phases"]),
    }


def next_team_phase(target: dict) -> str | None:
    """Phase after this load, or None when the plan's cycle is complete."""
    step = target["step"]
    phases = target["phases"]
    return phases[step + 1] if step + 1 < len(phases) else None


def model_qualified(model: dict | None) -> bool:
    """Registry-owned qualification evidence: a passing validation block (or an
    explicit qualified flag). Measured speed alone is not qualification."""
    if not isinstance(model, dict):
        return False
    validation = model.get("validation")
    if (isinstance(validation, dict)
            and str(validation.get("status", "")).lower() == "pass"):
        return True
    return model.get("qualified") is True


def team_member_status(model_id: str, regged: dict) -> dict:
    model = regged.get(model_id)
    return {
        "model": model_id,
        "registered": model is not None,
        "enabled": bool(model and model.get("enabled")),
        "qualified": model_qualified(model),
    }


def team_member_rows(data: dict, team_id: str, regged: dict) -> list[dict]:
    team = data["teams"][team_id]
    brain = team_member_status(team["brain"], regged)
    brain.update(phase="brain", pool=None)
    if "pool" not in team["phases"]:
        return [brain]
    pool_id = team["pool"]
    pool_model = data["pools"][pool_id]["model"]
    pool = team_member_status(pool_model, regged)
    pool.update(phase="pool", pool=pool_id)
    return [brain, pool]


def team_members(data: dict, team_id: str) -> list[dict]:
    """Resolved members for a team. A co-resident team lists its members
    explicitly; a phase team derives brain + pool. Roles are free strings."""
    team = data["teams"][team_id]
    declared = team.get("members")
    if isinstance(declared, list) and declared:
        return [{"role": str(m.get("role")), "model": str(m.get("model"))}
                for m in declared if isinstance(m, dict)
                and isinstance(m.get("model"), str) and m.get("model")]
    pool_id = team["pool"]
    return [
        {"role": "brain", "model": team["brain"]},
        {"role": "pool", "model": data["pools"][pool_id]["model"]},
    ]


def active_resident_ids(active_doc: dict | None = None) -> list[str]:
    """Resident model ids from active.json (multi-load `residents` or `id`)."""
    doc = active_doc if active_doc is not None else read_active_document()
    rows = doc.get("residents")
    if isinstance(rows, list):
        return list(dict.fromkeys(m for m in rows if isinstance(m, str) and m))
    mid = doc.get("id")
    return [mid] if isinstance(mid, str) and mid else []


def preflight_phase(data: dict, team_id: str, team: dict,
                    requested: str | None = None,
                    state: dict | None = None) -> str:
    """Explicit --phase wins; otherwise the phase after the recorded one.

    With no recorded state for this team the default requested phase is brain.
    """
    if requested is not None:
        if requested not in TEAM_PHASE_NAMES:
            raise TeamError(f"unknown phase {requested!r} (brain|pool)", 2)
        if requested not in team["phases"]:
            raise TeamError(f"team {team_id} has no {requested} phase", 2)
        return requested
    state = state or {}
    if state.get("team") == team_id and state.get("phase") in TEAM_PHASE_NAMES:
        try:
            target = team_target(data, team_id, state["phase"], state)
            following = next_team_phase(target)
            if following:
                return following
        except TeamError:
            pass
    return "brain"


def cmd_team_preflight(regged: dict, team_id: str, phase: str | None = None,
                       json_mode: bool = False) -> int:
    """Derived-only load plan: no lock, no systemd writes, no model actions."""
    try:
        data = load_teams()
        if team_id not in data["teams"]:
            raise TeamError(
                f"unknown team {team_id!r} (known: {', '.join(data['teams'])})", 2)
        team = data["teams"][team_id]
        state = read_team_state()
        shape = "co-resident" if team.get("mode") == "co-resident" else "phase"
        if shape == "co-resident":
            load_ids = [m["model"] for m in team_members(data, team_id)]
            selected_phase = "co-resident"
        else:
            selected_phase = preflight_phase(data, team_id, team, phase, state)
            load_ids = [team_target(
                data, team_id, selected_phase,
                state if state.get("team") == team_id else None)["model"]]
    except TeamError as exc:
        print(f"refusing: {exc}")
        return exc.code
    owners = status_units(regged)
    resident = active_resident_ids()
    unload_ids = [mid for mid in resident if mid not in load_ids]
    blockers: list[str] = []
    warnings: list[str] = []
    if any(owners.get(m["unit"], {}).get("ActiveState") not in {"active", "inactive", "failed"}
           for m in regged.values()):
        blockers.append("model ownership unknown or transitioning")
    vram_estimate = 0
    ram_estimate = 0
    to_start = []
    for mid in dict.fromkeys(load_ids):
        model = regged.get(mid)
        if model is None:
            blockers.append(f"{mid} is not registered")
            continue
        if not model.get("enabled"):
            blockers.append(f"{mid} is disabled")
        if not model_qualified(model):
            warnings.append(f"{mid} is not qualified")
        vram = int(model.get("vram_mib") or 0)
        ram = int(model.get("ram_mib") or 0)
        if vram <= 0:
            warnings.append(f"{mid} has no declared vram_mib; estimate excludes it")
        if ram <= 0:
            warnings.append(f"{mid} has no declared ram_mib; estimate excludes it")
        vram_estimate += max(0, vram)
        ram_estimate += max(0, ram)
        if mid not in resident or mid in unload_ids:
            to_start.append(mid)
        else:
            warnings.append(f"{mid} is already resident")
    if team.get("state") == "pending":
        blockers.append(f"team {team_id} is pending: "
                        f"{team.get('pending_reason', 'preset is marked pending')}")
    elif team.get("state") == "provisional":
        warnings.append(f"team {team_id} is provisional: "
                        f"{team.get('provisional_reason', 'not fully qualified')}")
    if companion := team.get("companion_service"):
        state_text = "already active" if unit_active(companion) else "would start"
        warnings.append(f"companion {companion}: {state_text}")
    pool_id = team.get("pool")
    if isinstance(pool_id, str) and state.get("team") != team_id:
        # A pool shared in teams.json is only a problem when a *different*
        # team is the one currently recorded as resident on it.
        for other_id, other in data["teams"].items():
            if other_id == team_id or other.get("pool") != pool_id:
                continue
            members = set()
            if isinstance(other.get("brain"), str):
                members.add(other["brain"])
            if pool_id in data["pools"]:
                members.add(data["pools"][pool_id]["model"])
            for member in other.get("members") or []:
                if isinstance(member, dict) and isinstance(member.get("model"), str):
                    members.add(member["model"])
            in_use = sorted(members & set(resident))
            if in_use:
                warnings.append(f"shared pool {pool_id} in use by team {other_id}: "
                                + ", ".join(in_use))
    snapshot = admission_status()
    queue_impact = {"active_slots": snapshot.get("active_slots"),
                    "queue": snapshot.get("queue"),
                    "paused": snapshot.get("paused")}
    if not snapshot["reachable"]:
        blockers.append(f"admission control unreachable: {snapshot['reason']}")
    elif snapshot["paused"] is True:
        blockers.append("admission gate paused"
                        + (f": {snapshot['reason']}" if snapshot["reason"] else ""))
    elif snapshot["active_slots"] != 0 or snapshot["queue"] != 0:
        warnings.append("inference is busy; the load waits for a free slot")
    if to_start:
        if problem := visual_block():
            blockers.append(problem)
        if not blockers:
            credit = observed_reclaimable_mib(regged, unload_ids) if unload_ids else 0
            ram_credit = observed_reclaimable_ram_mib(regged, unload_ids) if unload_ids else 0
            if credit is None or ram_credit is None:
                warnings.append("outgoing memory is unverified; the load re-checks")
            else:
                required = {key: sum(int(regged[mid].get(key) or 0) for mid in to_start)
                            for key in ("vram_mib", "ram_mib")}
                problem = memory_problem(required, credit, ram_credit)
                if problem:
                    blockers.append(problem)
    time_estimate = (len(unload_ids) * PREFLIGHT_STOP_S
                     + sum(PREFLIGHT_START_S
                           + int(max(0, int((regged.get(mid) or {}).get("vram_mib") or 0))
                                 * PREFLIGHT_S_PER_MIB)
                           for mid in to_start))
    payload = {
        "team": team_id,
        "shape": shape,
        "unload": unload_ids,
        "load": list(dict.fromkeys(load_ids)),
        "vram_estimate_mib": vram_estimate,
        "ram_estimate_mib": ram_estimate,
        "time_estimate_s": time_estimate,
        "queue_impact": queue_impact,
        "blockers": blockers,
        "warnings": warnings,
    }
    if json_mode:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"LOCAL team preflight — {team_id} ({shape}"
          + (f", {selected_phase}" if shape == "phase" else "") + ")")
    print("unload: " + (", ".join(unload_ids) if unload_ids else "none"))
    print("load: " + (", ".join(payload["load"]) if payload["load"] else "none"))
    print(f"estimates: VRAM {vram_estimate} MiB, RAM {ram_estimate} MiB, "
          f"~{time_estimate}s")
    qi = ", ".join(
        f"{key}={('unknown' if value is None else value)}"
        for key, value in queue_impact.items())
    print(f"queue impact: {qi}")
    print("blockers: " + ("; ".join(blockers) if blockers else "none"))
    print("warnings: " + ("; ".join(warnings) if warnings else "none"))
    return 0


def parse_team_preflight_args(values: list[str]) -> tuple[str, str | None, bool]:
    team_id: str | None = None
    phase: str | None = None
    json_mode = False
    index = 0
    while index < len(values):
        value = values[index]
        if value == "--json":
            json_mode = True
        elif value == "--phase":
            if index + 1 >= len(values):
                raise TeamError("--phase needs a value", 2)
            phase = values[index + 1]
            index += 1
        elif value.startswith("-"):
            raise TeamError(f"unknown option {value!r}", 2)
        elif team_id is None:
            team_id = value
        else:
            raise TeamError(f"unexpected argument {value!r}", 2)
        index += 1
    if not team_id:
        raise TeamError("usage: local-model team preflight <team> [--json]", 2)
    return team_id, phase, json_mode


def _yesno(value: bool) -> str:
    return "yes" if value else "no"


def cmd_team_list(regged: dict) -> int:
    """Read-only, lock-free: the three presets as desired state."""
    try:
        data = load_teams()
    except TeamError as exc:
        print(f"teams error: {exc}")
        return exc.code
    print(f"LOCAL teams — desired state {teams_config_path()} "
          f"(version {data['version']})")
    order = [team_id for team_id in (
        "development", "development-coresident", "development-fast",
        "development-fast-coresident", "independent-engineering",
        "high-speed-execution") if team_id in data["teams"]]
    order += [team_id for team_id in data["teams"] if team_id not in order]
    for team_id in order:
        team = data["teams"][team_id]
        rows = team_member_rows(data, team_id, regged)
        pending = team.get("state") == "pending"
        provisional = team.get("state") == "provisional"
        ready = all(row["registered"] and row["enabled"] for row in rows)
        qualified = all(row["qualified"] for row in rows)
        if pending:
            label = "pending"
        elif provisional:
            label = "provisional" if ready else "provisional, not ready"
        elif not ready:
            label = "not ready"
        elif not qualified:
            label = "partial (member unqualified)"
        else:
            label = "ready"
        print()
        print(f"{team_id:<24} [{label}]")
        for row in rows:
            if row["phase"] == "brain":
                member = row["model"]
            else:
                pool = data["pools"][row["pool"]]
                member = (f"{row['pool']} -> {row['model']} "
                          f"(slots {pool['slots_configured']}/{pool['slots_target']})")
            print(f"  {row['phase']:<5} {member}  "
                  f"[registered {_yesno(row['registered'])}, "
                  f"enabled {_yesno(row['enabled'])}, "
                  f"qualified {_yesno(row['qualified'])}]")
        if companion := team.get("companion_service"):
            print(f"  plan  brain + {companion} (fixed-port companion)")
        elif team.get("mode") == "co-resident":
            print("  plan  brain + pool (co-resident batch)")
        else:
            print(f"  plan  {' -> '.join(team['phases'])}")
        if pending and team.get("pending_reason"):
            print(f"  pending: {team['pending_reason']}")
        if provisional and team.get("provisional_reason"):
            print(f"  provisional: {team['provisional_reason']}")
    print()
    print("pools:")
    for pool_id, pool in data["pools"].items():
        print(f"  {pool_id:<8} -> {pool['model']} "
              f"(configured {pool['slots_configured']} / target {pool['slots_target']})")
    return 0


def team_matches(state, active):
    """Saved team intent alone is not evidence of live residency."""
    if not state.get("team") or state.get("phase") == "down":
        return False
    if state.get("phase") != "co-resident":
        return state.get("model") in active
    try:
        doc = load_teams()
        team = doc["teams"][state["team"]]
        expected = {m["model"] for m in team_members(doc, state["team"])}
        companion = team.get("companion_service")
        return bool(expected and expected <= set(active)
                    and (not companion or unit_active(companion)))
    except (TeamError, KeyError, TypeError):
        return False


def cmd_team_status(regged: dict) -> int:
    """Read-only, lock-free: desired team/phase, actual residents, readiness."""
    try:
        data = load_teams()
    except TeamError as exc:
        print(f"teams error: {exc}")
        return exc.code
    state = read_team_state()
    owners = status_units(regged)
    active_states = {"active", "activating", "reloading"}
    actual = [mid for mid, model in regged.items()
              if owners.get(model["unit"], {}).get("ActiveState") in active_states]
    print(f"LOCAL teams — sampled {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    team_id = state.get("team")
    phase = state.get("phase")
    desired_target = None
    if (isinstance(team_id, str) and team_id in data["teams"]
            and phase in TEAM_PHASE_NAMES):
        try:
            desired_target = team_target(data, team_id, phase, state)
        except TeamError:
            desired_target = None
    if desired_target:
        model_id = desired_target["model"]
        print(f"desired: {team_id} / {phase} ({model_id})"
              + (f" since {state['ts']}" if state.get("ts") else ""))
    elif (isinstance(team_id, str) and team_id in data["teams"]
            and phase in ("co-resident", "down")):
        print(f"desired: {team_id} / {phase} ({state.get('model', 'none')})"
              + (f" since {state['ts']}" if state.get("ts") else ""))
    else:
        print("desired: none (no team load recorded)")
    if actual:
        print("actual residents: " + ", ".join(
            f"{mid}@{read_port_state(mid) or int(regged[mid]['port'])} "
            f"({owners.get(regged[mid]['unit'], {}).get('ActiveState', 'unknown')}, "
            f"{regged[mid].get('engine', 'unknown')})" for mid in actual))
    else:
        print("actual residents: none observed")
    if not owners:
        print("warning: systemd observations unavailable; actual residency is UNKNOWN")
    if desired_target and desired_target["model"] not in actual:
        print(f"note: desired {team_id}/{phase} model "
              f"{desired_target['model']} is not resident")
    print()
    for row_team_id in data["teams"]:
        team = data["teams"][row_team_id]
        rows = team_member_rows(data, row_team_id, regged)
        header = f"{row_team_id:<24}"
        if team.get("state") == "pending":
            header += " [pending]"
        elif team.get("state") == "provisional":
            header += " [provisional]"
        elif not all(row["qualified"] for row in rows):
            header += " [partial]"
        if desired_target and row_team_id == team_id:
            header += " <- desired"
        if team.get("mode") == "co-resident":
            header += " [co-resident]"
        print(header.rstrip())
        for row in rows:
            member = (row["model"] if row["phase"] == "brain"
                      else f"{row['pool']} -> {row['model']}")
            print(f"  {row['phase']:<5} {member}  "
                  f"[registered {_yesno(row['registered'])}, "
                  f"enabled {_yesno(row['enabled'])}, "
                  f"qualified {_yesno(row['qualified'])}]")
        if companion := team.get("companion_service"):
            print(f"  voice {companion} ({'active' if unit_active(companion) else 'inactive'})")
        if (team.get("state") == "provisional"
                and team.get("provisional_reason")):
            print(f"  provisional: {team['provisional_reason']}")
    print()
    if desired_target:
        following = next_team_phase(desired_target)
        if following:
            print(f"next phase: {following}")
        else:
            print("next phase: complete (cycle finished; load brain to review "
                  "or start again)")
    elif phase == "co-resident" and not team_matches(state, actual):
        print("next phase: saved team is not fully resident; use team up to load it")
    elif phase == "co-resident":
        print("next phase: co-resident team loaded; use team down to unload")
    elif phase == "down":
        print("next phase: team down; use team up to load it again")
    else:
        print("next phase: brain (no team loaded)")
    return 0


def parse_team_load_args(args: list[str]) -> tuple[str, str | None]:
    team_id = None
    phase = None
    index = 0
    while index < len(args):
        value = args[index]
        if value == "--phase":
            if index + 1 >= len(args):
                raise TeamError("--phase needs brain or pool", 2)
            phase = args[index + 1]
            index += 2
            continue
        if value.startswith("--phase="):
            phase = value.split("=", 1)[1]
            index += 1
            continue
        if value.startswith("-") or team_id is not None:
            raise TeamError(f"unexpected argument {value!r}", 2)
        team_id = value
        index += 1
    if team_id is None:
        raise TeamError("team load needs a team id", 2)
    return team_id, phase


def cmd_team_load(regged: dict, team_id: str, phase: str | None,
                  confirmed: bool, dry_run: bool,
                  teams_doc: dict | None = None,
                  state_path: Path | None = None,
                  switch=None, residents: list[str] | None = None) -> int:
    """Replace the current resident with one phase model through cmd_switch.

    Brain XOR pool: only one large model fits. Dry-run validates and prints the
    plan without touching systemd, the lock or any state file.
    """
    try:
        document = teams_doc if teams_doc is not None else load_teams()
        previous = read_team_state(state_path)
        target = team_target(document, team_id, phase, previous)
    except TeamError as exc:
        print(f"refusing: {exc}")
        return exc.code
    team = document["teams"][team_id]
    if phase is None and team.get("mode") == "co-resident":
        # One click on a co-resident team means the whole team, not a phase.
        return cmd_team_up(regged, team_id, confirmed, dry_run,
                           teams_doc=document, state_path=state_path,
                           switch=switch, residents=residents)
    model_id = target["model"]
    status = team_member_status(model_id, regged)
    facts = (f"registered {_yesno(status['registered'])}, "
             f"enabled {_yesno(status['enabled'])}, "
             f"qualified {_yesno(status['qualified'])}")
    if team.get("state") == "pending":
        reason = team.get("pending_reason") or "the preset is marked pending"
        print(f"refusing: team {team_id} is pending: {reason}")
        print(f"  {target['phase']} model {model_id}: {facts}")
        print("  nothing was changed; flip the preset only after a registry row "
              "and a passing qualification exist")
        return 1
    if not status["registered"]:
        print(f"refusing: team {team_id} {target['phase']} model {model_id} "
              "is not registered in models.json; nothing was changed")
        print(f"  {target['phase']} model {model_id}: {facts}")
        return 1
    model = regged[model_id]
    if not status["enabled"]:
        print(f"refusing: team {team_id} {target['phase']} model {model_id} "
              f"is disabled ({model.get('notes', 'no reason given')}); "
              "nothing was changed")
        return 1
    if team.get("state") == "provisional":
        print(f"note: team {team_id} is provisional: "
              f"{team.get('provisional_reason', 'compact qualification only')}")
    elif not status["qualified"]:
        print(f"note: {model_id} is not role-qualified; loading as experimental")
    current = list(residents) if residents is not None else running(regged)
    current = [mid for mid in current if mid in regged]
    if dry_run:
        print(f"team {team_id} / {target['phase']}: {model_id} "
              f"(step {target['step'] + 1} of {len(target['phases'])}: "
              f"{' -> '.join(target['phases'])})")
        print(f"  model: {facts}; VRAM ~{model['vram_mib']} MiB, "
              f"port 127.0.0.1:{model['port']}")
        print(f"  resident now: {', '.join(current) if current else 'none'}")
        if model_id in current:
            print(f"  would keep {model_id} resident and re-verify the gateway")
        else:
            for mid in current:
                print(f"  would stop {regged[mid]['unit']} ({mid})")
            print(f"  would start {model['unit']} ({model_id})")
        following = next_team_phase(target)
        print(f"  would record team state {team_id} / {target['phase']}"
              + (f"; next phase {following}" if following
                 else "; cycle complete"))
        print("dry run: nothing changed")
        return 0
    switch = switch or cmd_switch
    print(f"team {team_id} / {target['phase']} -> {model_id}")
    result = switch(regged, model_id, confirmed, False)
    if result != 0:
        print(f"team state unchanged: {team_id} keeps its last recorded phase")
        log({"action": "team_load", "team": team_id, "phase": target["phase"],
             "model": model_id, "ok": False, "error": f"switch rc {result}"})
        return result
    try:
        write_team_state(team_id, target["phase"], model_id, target["step"],
                         state_path)
    except OSError as exc:
        print(f"{model_id} is loaded, but team state could not be written: {exc}")
        log({"action": "team_load", "team": team_id, "phase": target["phase"],
             "model": model_id, "ok": False, "error": f"team state: {exc}"})
        return 1
    following = next_team_phase(target)
    print(f"team {team_id}: {target['phase']} loaded ({model_id})"
          + (f"; next phase {following}" if following
             else "; phase cycle complete"))
    log({"action": "team_load", "team": team_id, "phase": target["phase"],
         "model": model_id, "step": target["step"], "ok": True})
    return 0


def cmd_team_up(regged: dict, team_id: str, confirmed: bool, dry_run: bool,
                teams_doc: dict | None = None,
                state_path: Path | None = None, switch=None, add=None,
                residents: list[str] | None = None) -> int:
    """Load every member of a co-resident team in one batch.

    The first member (normally the brain) replaces the resident; each later
    member is added alongside it on a secondary port. Nothing is unloaded on
    a failure after the first member: the team is left partly resident and the
    error says which member failed. Dry-run touches no systemd, lock or state.
    """
    try:
        document = teams_doc if teams_doc is not None else load_teams()
        if team_id not in document["teams"]:
            raise TeamError(f"unknown team {team_id!r}", 2)
        team = document["teams"][team_id]
        if team.get("mode") != "co-resident":
            raise TeamError(
                f"team {team_id} is a phase plan, not a co-resident team; "
                "use team load --phase brain|pool", 2)
        members = team_members(document, team_id)
    except TeamError as exc:
        print(f"refusing: {exc}")
        return exc.code
    if team.get("state") == "pending":
        print(f"refusing: team {team_id} is pending: "
              f"{team.get('pending_reason', 'the preset is marked pending')}")
        return 1
    problems = []
    for member in members:
        status = team_member_status(member["model"], regged)
        if not status["registered"]:
            problems.append(f"{member['role']} {member['model']} is not registered")
        elif not status["enabled"]:
            problems.append(f"{member['role']} {member['model']} is disabled")
        if not status["qualified"]:
            print(f"note: {member['model']} is not role-qualified; "
                  "loading as experimental")
    if problems:
        for problem in problems:
            print(f"refusing: {problem}")
        print("nothing was changed")
        return 1
    current = list(residents) if residents is not None else running(regged)
    current = [mid for mid in current if mid in regged]
    companion = team.get("companion_service")
    companion_active = bool(companion and unit_active(companion))
    if dry_run:
        print(f"team {team_id}: co-resident batch "
              f"({len(members)} members, one batch)")
        for index, member in enumerate(members):
            model_id = member["model"]
            if model_id in current:
                print(f"  {member['role']:<5} {model_id}: already resident")
                continue
            verb = "switch" if index == 0 or not current else "add"
            print(f"  {member['role']:<5} {model_id}: would {verb}")
            current.append(model_id)
        if companion:
            print(f"  voice {companion}: {'already active' if companion_active else 'would start'}")
        print("dry run: nothing changed")
        return 0
    if companion and not companion_active and not confirmed:
        print(f"refusing: starting {companion} requires --yes")
        return 1
    switch = switch or cmd_switch
    add = add or cmd_add
    loaded: list[str] = []
    for index, member in enumerate(members):
        model_id = member["model"]
        if model_id in current:
            print(f"team {team_id} / {member['role']}: {model_id} already resident")
            loaded.append(model_id)
            continue
        uses_switch = index == 0 or not current
        print(f"team {team_id} / {member['role']}: "
              f"{'switch to' if uses_switch else 'add'} {model_id}")
        result = (switch(regged, model_id, confirmed, False) if uses_switch
                  else add(regged, model_id, confirmed, False))
        if result != 0:
            print(f"team {team_id}: {member['role']} {model_id} failed (rc {result})")
            if loaded:
                print("previous team members were left resident: "
                      + ", ".join(loaded))
            else:
                print("the resident was not changed by this batch")
            log({"action": "team_up", "team": team_id,
                 "members": [m["model"] for m in members], "ok": False,
                 "error": f"{member['role']} rc {result}"})
            return result
        loaded.append(model_id)
        current = list(running(regged)) if residents is None else current + [model_id]
    if companion and not companion_active:
        result = systemctl("start", companion)
        if result.returncode or not unit_active(companion):
            print(f"team {team_id}: could not start {companion}: {result.stderr.strip()}")
            return 1
    try:
        write_team_state(team_id, "co-resident",
                         "+".join(m["model"] for m in members), 0, state_path,
                         extra={"mode": "co-resident",
                                "members": [dict(m) for m in members]})
    except OSError as exc:
        print(f"team members are loaded, but team state could not be written: {exc}")
        return 1
    print(f"team {team_id}: co-resident batch loaded "
          f"({', '.join(m['model'] for m in members)})")
    log({"action": "team_up", "team": team_id,
         "members": [m["model"] for m in members], "ok": True})
    return 0


def cmd_team_down(regged: dict, team_id: str, confirmed: bool, dry_run: bool,
                  teams_doc: dict | None = None,
                  state_path: Path | None = None, stop=None,
                  residents: list[str] | None = None) -> int:
    """Stop every resident member of a co-resident team, workers first."""
    try:
        document = teams_doc if teams_doc is not None else load_teams()
        if team_id not in document["teams"]:
            raise TeamError(f"unknown team {team_id!r}", 2)
        members = team_members(document, team_id)
    except TeamError as exc:
        print(f"refusing: {exc}")
        return exc.code
    current = list(residents) if residents is not None else running(regged)
    current = [mid for mid in current if mid in regged]
    todo = [m for m in reversed(members) if m["model"] in current]
    if dry_run:
        if not todo:
            print(f"team {team_id}: no members resident")
        for member in todo:
            print(f"  would stop {member['role']} {member['model']}")
        print("dry run: nothing changed")
        return 0
    stop = stop or cmd_stop
    failed = []
    for member in todo:
        print(f"team {team_id} / {member['role']}: stop {member['model']}")
        result = stop(regged, member["model"], confirmed, False)
        if result != 0:
            failed.append(member["model"])
    if failed:
        print("team down: could not stop " + ", ".join(failed))
        return 1
    try:
        write_team_state(team_id, "down", "none", 0, state_path,
                         extra={"mode": "co-resident",
                                "members": [dict(m) for m in members]})
    except OSError as exc:
        print(f"team members are stopped, but team state could not be written: {exc}")
        return 1
    print(f"team {team_id}: co-resident team down")
    log({"action": "team_down", "team": team_id,
         "members": [m["model"] for m in members], "ok": True})
    return 0


def team_usage() -> str:
    return (
        "usage: local-model team <command>\n\n"
        "  list                          show the presets, members, phase plan,\n"
        "                                pending/provisional status\n"
        "  status                        desired team/phase, actual residents, readiness,\n"
        "                                next phase (read-only)\n"
        "  preflight <team> [--phase brain|pool] [--json]\n"
        "                                derived load/unload plan, estimates and gate\n"
        "                                impact; read-only, changes nothing\n"
        "  load <team> [--phase brain|pool] [--yes] [--dry-run]\n"
        "                                replace the resident with the phase model; brain and\n"
        "                                pool are never resident together\n"
        "  up <team> [--yes] [--dry-run] load a co-resident team in one batch: brain then\n"
        "                                workers on secondary ports, all left resident\n"
        "  down <team> [--yes] [--dry-run] stop the co-resident team's residents\n"
    )


def cmd_team(regged: dict, args: list[str], confirmed: bool,
             dry_run: bool) -> int:
    if not args or args[0] in {"-h", "--help", "help"}:
        print(team_usage())
        return 0
    sub, rest = args[0], args[1:]
    if sub == "list":
        if rest:
            print(team_usage())
            return 2
        return cmd_team_list(regged)
    if sub == "status":
        if rest:
            print(team_usage())
            return 2
        return cmd_team_status(regged)
    if sub == "preflight":
        try:
            team_id, phase, json_mode = parse_team_preflight_args(rest)
        except TeamError as exc:
            print(f"refusing: {exc}")
            return exc.code
        return cmd_team_preflight(regged, team_id, phase, json_mode)
    if sub == "load":
        try:
            team_id, phase = parse_team_load_args(rest)
        except TeamError as exc:
            print(f"refusing: {exc}")
            return exc.code
        return cmd_team_load(regged, team_id, phase, confirmed, dry_run)
    if sub in {"up", "down"}:
        try:
            team_id, phase = parse_team_load_args(rest)
        except TeamError as exc:
            print(f"refusing: {exc}")
            return exc.code
        if phase is not None:
            print(f"refusing: team {sub} takes no --phase")
            return 2
        if sub == "up":
            return cmd_team_up(regged, team_id, confirmed, dry_run)
        return cmd_team_down(regged, team_id, confirmed, dry_run)
    print(team_usage())
    return 2


def read_reservations(path: Path | None = None) -> tuple[list[dict], str | None]:
    """Manual external reservations; unknown/unreadable is a reason, not [].

    Expired rows are returned with active=False (never silently deleted on a
    read). A malformed file returns an explicit error so the gate can fail
    closed rather than believe the card is free.
    """
    path = path or RESERVATIONS
    try:
        raw = json.loads(path.read_text())
    except FileNotFoundError:
        return [], None
    except (OSError, ValueError):
        return [], "reservations_unreadable"
    if not isinstance(raw, dict) or not isinstance(raw.get("reservations"), list):
        return [], "reservations_invalid"
    now = time.time()
    rows = []
    for item in raw["reservations"]:
        if not isinstance(item, dict):
            continue
        until = item.get("until_ts")
        if not isinstance(until, (int, float)):
            continue
        row = dict(item)
        row["active"] = until > now
        rows.append(row)
    return rows, None


def write_reservations(items: list[dict], path: Path | None = None) -> None:
    path = path or RESERVATIONS
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{key: value for key, value in item.items() if key != "active"}
            for item in items]
    path.write_text(json.dumps({"version": 1, "reservations": rows}, indent=1))
    try:
        path.chmod(0o600)
    except OSError:
        pass


def active_reservations(items: list[dict]) -> list[dict]:
    return [item for item in items if item.get("active")]


def reserved_totals(items: list[dict]) -> tuple[int, int]:
    vram = sum(int(item.get("vram_mib") or 0) for item in items)
    ram = sum(int(item.get("ram_mib") or 0) for item in items)
    return vram, ram


def _parse_until(values: dict) -> tuple[float, str]:
    if "--until" in values and "--minutes" in values:
        raise ValueError("use --until or --minutes, not both")
    if "--until" in values:
        parsed = datetime.fromisoformat(values["--until"].replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
    else:
        minutes = int(values.get("--minutes", "60"))
        if minutes <= 0:
            raise ValueError("--minutes must be positive")
        parsed = datetime.now(timezone.utc) + timedelta(minutes=minutes)
    if parsed.timestamp() <= time.time():
        raise ValueError("reservation must end in the future")
    return parsed.timestamp(), parsed.astimezone(timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def cmd_reserve(regged: dict, args: list[str], confirmed: bool,
                dry_run: bool) -> int:
    """Manual external reservations: list/add/remove. No app is launched."""
    sub = args[0] if args else "list"
    rest = list(args[1:])
    items, error = read_reservations()
    if sub == "list":
        if error:
            print(f"reservations error: {error}")
            return 1
        if "--json" in rest:
            print(json.dumps({"version": 1, "reservations": items}, indent=1))
            return 0
        if rest:
            print("usage: local-model reserve list [--json]")
            return 2
        if not items:
            print("no reservations")
            return 0
        for item in items:
            state = "active" if item.get("active") else "expired"
            print(f"{item.get('id'):<28} {state:<7} "
                  f"vram {item.get('vram_mib', 0):>5} MiB "
                  f"ram {item.get('ram_mib', 0):>5} MiB "
                  f"until {item.get('until', '?')}  {item.get('reason', '')}")
        return 0
    if sub == "add":
        values = {}
        for flag in ("--vram", "--ram", "--minutes", "--until", "--reason",
                     "--owner", "--type"):
            while flag in rest:
                index = rest.index(flag)
                if index + 1 >= len(rest):
                    print(f"{flag} needs a value")
                    return 2
                values[flag] = rest[index + 1]
                del rest[index:index + 2]
        if rest:
            print(f"unexpected argument {rest[0]!r}")
            return 2
        if not values.get("--reason"):
            print("refusing: --reason is required for a reservation")
            return 2
        try:
            vram = int(values.get("--vram", "0"))
            ram = int(values.get("--ram", "0"))
        except ValueError:
            print("--vram and --ram must be integers")
            return 2
        if vram < 0 or ram < 0 or (vram == 0 and ram == 0):
            print("refusing: reserve a positive --vram and/or --ram")
            return 2
        try:
            until_ts, until_text = _parse_until(values)
        except (ValueError, TypeError) as exc:
            print(f"refusing: {exc}")
            return 2
        reservation_id = f"res-{int(time.time())}-{os.getpid() % 10000:04d}"
        item = {
            "id": reservation_id,
            "owner": values.get("--owner", "owner"),
            "type": values.get("--type", "manual"),
            "vram_mib": vram,
            "ram_mib": ram,
            "until": until_text,
            "until_ts": until_ts,
            "reason": values["--reason"][:200],
            "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if dry_run:
            print(f"would reserve {vram} MiB VRAM, {ram} MiB RAM until "
                  f"{until_text}: {item['reason']}")
            return 0
        items.append(item)
        try:
            write_reservations(items)
        except OSError as exc:
            print(f"reservation not written: {exc}")
            return 1
        print(f"reserved {reservation_id}: vram {vram} MiB, ram {ram} MiB, "
              f"until {until_text}")
        return 0
    if sub == "remove":
        if len(rest) != 1:
            print("usage: local-model reserve remove <id> --yes")
            return 2
        reservation_id = rest[0]
        if not any(item.get("id") == reservation_id for item in items):
            print(f"no reservation {reservation_id}")
            return 1
        if not confirmed and not dry_run:
            print("refusing: removing a reservation frees capacity; repeat with --yes")
            return 1
        if dry_run:
            print(f"would remove reservation {reservation_id}")
            return 0
        try:
            write_reservations([item for item in items
                                if item.get("id") != reservation_id])
        except OSError as exc:
            print(f"reservation not removed: {exc}")
            return 1
        print(f"removed reservation {reservation_id}")
        return 0
    print("usage: local-model reserve {list|add|remove}")
    return 2


def resident_coresident_team(document: dict, resident: list[str]) -> str | None:
    """Which configured co-resident team, if any, owns a resident model."""
    state = read_team_state()
    best: tuple[int, int, str] | None = None
    for team_id, team in document["teams"].items():
        if team.get("mode") != "co-resident":
            continue
        members = {m["model"] for m in team_members(document, team_id)}
        matches = len(members & set(resident))
        if not matches:
            continue
        score = (1 if state.get("team") == team_id else 0, matches, team_id)
        if best is None or score > best:
            best = score
    return best[2] if best else None


def cmd_disable(regged: dict, confirmed: bool, dry_run: bool,
                 teams_doc: dict | None = None,
                 state_doc: dict | None = None) -> int:
    """`disable --safe`: close the gate, unload a co-resident team, free holds.

    External apps are never touched. The gate is closed first so no new lease
    can start while models are being unloaded; the restore command is always
    printed. Requires --yes unless this is a dry run.
    """
    if not confirmed and not dry_run:
        print("refusing: disable --safe closes the gate and unloads models; "
              "repeat with --yes")
        return 1
    gate = admission_status()
    if gate.get("reachable") and ((gate.get("active_slots") or 0) > 0
                                  or (gate.get("queue") or 0) > 0):
        print("refusing: disable --safe is unsafe while "
              f"{gate.get('active_slots') or 0} lease(s) are active and "
              f"{gate.get('queue') or 0} request(s) are queued; "
              "release/cancel them first")
        return 1
    if dry_run:
        print("dry run: would pause admission (reason: safe-disable)")
    else:
        result = admission_pause("safe-disable")
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            print("refusing: admission gate was not paused; "
                  "nothing was unloaded or released")
            return 1
    problems: list[str] = []
    team_id = None
    resident: list[str] = []
    try:
        document = teams_doc if teams_doc is not None else load_teams()
        active = state_doc if state_doc is not None else read_active_document()
        resident = active_resident_ids(active)
        team_id = resident_coresident_team(document, resident)
    except TeamError as exc:
        print(f"teams error: {exc}")
        problems.append(f"teams unreadable: {exc}")
        document = None
    if document is not None:
        if team_id:
            rc = cmd_team_down(regged, team_id, True, dry_run,
                               teams_doc=document, residents=resident)
            if rc:
                problems.append(f"team {team_id} down failed (rc {rc})")
        else:
            print("no co-resident team is resident")
    items, error = read_reservations()
    if error:
        print(f"reservations error: {error}")
        problems.append(f"reservations unreadable: {error}")
    else:
        active_res = active_reservations(items)
        if not active_res:
            print("no active reservations to release")
        for item in active_res:
            rc = cmd_reserve(regged, ["remove", str(item.get("id"))], True, dry_run)
            if rc:
                problems.append(f"could not remove reservation {item.get('id')}")
    print("restore: local-model admission resume --yes")
    if problems:
        print("disable --safe finished with problems: " + "; ".join(problems))
        return 1
    print("disable --safe complete: gate paused, co-resident team down, "
          "reservations released")
    return 0


def ram_short(problem: str | None) -> bool:
    """True when a fit refusal names a system-RAM shortfall.

    Callers use this to refuse outright: freeing VRAM or moving layers to the
    CPU cannot repair a RAM deficit (the CPU copy needs even more RAM).
    """
    return bool(problem) and "system RAM" in problem


def budget_block(model, free, available, *, add=False, reservations=None):
    """Hard constraints shared by start, switch, add and tray previews.

    RAM and VRAM gaps are computed independently and reported together, so a
    request that is short in both pools never looks like a VRAM-only problem.
    Unknown samples fail closed. Never let a GPU tolerance retry bypass a RAM
    or manual reservation limit.
    """
    rows, error = reservations if reservations is not None else read_reservations()
    if error:
        return f"Cannot verify reserved memory: {error}"
    hold_gpu, hold_ram = reserved_totals(active_reservations(rows))
    problems = []
    ram = peak_ram_mib(model) if add else model["ram_mib"]
    required = ram + RAM_RESERVE_MIB + hold_ram
    if available is None:
        problems.append(
            "cannot read available system RAM from /proc/meminfo (unknown, "
            "not zero); no load is attempted without a real sample")
    elif available < required:
        problems.append(
            f"Need {required - available:,} MiB more system RAM. "
            f"Projected: {available:,} MiB; required: {required:,} MiB "
            f"including {RAM_RESERVE_MIB:,} MiB reserve and {hold_ram:,} MiB "
            "reserved for other work. Freeing VRAM alone won't help.")
    gpu = peak_vram_mib(model) if add else model["vram_mib"]
    margin = max(VRAM_RESERVE_MIB, ADD_VRAM_HEADROOM_MIB) if add else VRAM_RESERVE_MIB
    if free is None:
        problems.append("cannot read free VRAM from nvidia-smi (unknown sample)")
    else:
        gap = gpu + margin + hold_gpu - free
        if hold_gpu and gap > 0:
            problems.append(
                f"GPU budget short by {gap:,} MiB after protecting "
                f"{hold_gpu:,} MiB reserved for other work. Wait for its release.")
    return "\n  ".join(problems) if problems else None


def memory_problem(model: dict, extra_free_mib: int = 0,
                   extra_ram_mib: int = 0,
                   samples: tuple[int | None, int | None] | None = None) -> str | None:
    """Joint RAM+VRAM verdict; unknown samples fail closed.

    The two gaps are computed independently and reported together, so a
    request that is short in both pools never looks like a VRAM-only problem.
    `samples` lets a caller re-use one stable reading instead of sampling twice.
    """
    free, available = samples if samples is not None else (
        vram_free_mib(), ram_available_mib())
    if free is None:
        # Fail closed: without a GPU reading we cannot promise the model fits.
        return "cannot read free VRAM from nvidia-smi"
    projected = free + extra_free_mib
    block = budget_block(
        model, projected,
        None if available is None else available + extra_ram_mib)
    problems = [block] if block else []
    deficit = model["vram_mib"] + VRAM_RESERVE_MIB - projected
    if deficit > 0:
        if block:
            # RAM (or a reservation) already blocks this request. Name the GPU
            # deficit too, without the "MiB VRAM" phrasing the GPU-retry path
            # keys on, so the RAM block cannot be mistaken for a VRAM problem.
            problems.append(
                f"GPU is also short by {deficit} MiB (VRAM reserve included); "
                "freeing VRAM alone won't close that.")
        else:
            problems.append(
                f"needs about {model['vram_mib']} MiB VRAM "
                f"(+{VRAM_RESERVE_MIB} reserve) but only {projected} MiB "
                "would be free")
    return "\n  ".join(problems) if problems else None


def stable_samples(deadline_s: float = 10.0,
                   poll_s: float = 0.5) -> tuple[int | None, int | None]:
    """(free VRAM, available RAM) once two consecutive reads agree.

    A unit stop can return before the driver and the kernel have published the
    returned memory; an unstable reading must not be used to call a load
    impossible or to credit memory that has not been released yet. Bounded by
    a deadline, and unknown values (None) are returned as unknown, never zero.
    """
    deadline = time.monotonic() + max(0.0, deadline_s)
    previous = None
    while True:
        current = (vram_free_mib(), ram_available_mib())
        if current == previous:
            return current
        previous = current
        if time.monotonic() >= deadline:
            return current
        time.sleep(poll_s)


def peak_vram_mib(model: dict) -> int:
    """Measured VRAM peak when the registry has one, else the estimate.

    Measured peaks are the honest numbers — registry estimates run low
    (e.g. gemma estimate 14250 vs measured total_gpu_peak_mib 15126).
    """
    validation = model.get("validation")
    value = validation.get("total_gpu_peak_mib") \
        if isinstance(validation, dict) else None
    if type(value) is int and value > 0:
        return value
    return int(model["vram_mib"])


def peak_ram_mib(model: dict) -> int:
    """Honest RAM demand: the registry estimate or 0.9x the measured cgroup
    peak, whichever is larger."""
    need = int(model["ram_mib"])
    validation = model.get("validation")
    value = validation.get("cgroup_memory_peak_mib") \
        if isinstance(validation, dict) else None
    if type(value) is int and value > 0:
        need = max(need, int(0.9 * value))
    return need


def add_fit_problem(model: dict, residents: list[str]) -> str | None:
    """Fit gate for adding a model ALONGSIDE the residents (no unload, so no
    reclaimable credit, unlike switch's extra_free_mib). Accept only when the
    measured peaks fit and 512 MiB of card headroom remains afterwards.
    Fail-closed like memory_problem. Never suggests unloading automatically:
    room-making is a separate explicit `stop` or `switch`."""
    free = vram_free_mib()
    if free is None:
        return "cannot read free VRAM from nvidia-smi"
    available = ram_available_mib()
    if available is None:
        return ("cannot read available system RAM from /proc/meminfo; "
                "nothing can be added without a real sample")
    block = budget_block(model, free, available, add=True)
    if block:
        return block
    peak = peak_vram_mib(model)
    if free < peak + VRAM_RESERVE_MIB or free - peak < ADD_VRAM_HEADROOM_MIB:
        return (
            f"needs about {peak} MiB VRAM (+{VRAM_RESERVE_MIB} reserve) but only "
            f"{free} MiB is free with {', '.join(residents)} resident. Unload a "
            "model first. To replace it instead, click the model in the tray "
            "(automatic switch) or run `local-model switch <id> --yes`."
        )
    return None


def alias_conflict(model: dict, resident_models: list[dict]) -> str | None:
    """Refuse coexistence when two residents would serve the same model id:
    Bifrost resolves duplicate ids across providers by routing rules, which
    would make routing ambiguous."""
    served = expected_id(model)
    for other in resident_models:
        taken = [expected_id(other)] + list(other.get("aliases", []))
        if served in taken:
            return (f"resident {other['id']} already serves '{served}'; "
                    "duplicate model ids across providers would make routing ambiguous")
    return None


def unit_owner_info(unit: str) -> tuple[str, int]:
    """(ControlGroup, MainPID) of a user unit; ("", 0) when unreadable."""
    result = systemctl("show", "-p", "ControlGroup", "-p", "MainPID", unit)
    if result.returncode != 0:
        return "", 0
    group, mainpid = "", 0
    for line in result.stdout.splitlines():
        if line.startswith("ControlGroup="):
            group = line.split("=", 1)[1].strip()
        elif line.startswith("MainPID="):
            try:
                mainpid = int(line.split("=", 1)[1])
            except ValueError:
                mainpid = 0
    return group, mainpid


def moonlight_sessions_active(pid: int | None) -> bool:
    """True while an established Moonlight connection exists on Sunshine's
    control/stream ports. When the owning pid cannot be pinned, any
    established connection counts; an ss failure also refuses (uncertain is
    never false-clear)."""
    try:
        result = subprocess.run(["ss", "-tnp"], capture_output=True, text=True,
                                timeout=10)
    except (OSError, subprocess.SubprocessError):
        return True
    for line in result.stdout.splitlines():
        parts = line.split()
        if "ESTAB" not in parts or len(parts) < 5:
            continue
        if not any(p.rsplit(":", 1)[-1].isdigit()
                   and int(p.rsplit(":", 1)[-1]) in MOONLIGHT_PORTS
                   for p in parts[3:5]):
            continue
        found = re.findall(r"pid=(\d+)", line)
        if pid is None or not found or int(found[0]) == pid:
            return True
    return False


def hex_is_idle() -> bool:
    """Both capture and meeting idle per `hex status`; unreadable output is
    treated as busy so the meeting recorder is never stopped on a guess."""
    try:
        result = subprocess.run(["hex", "status"], capture_output=True,
                                text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return False
    text = result.stdout
    return (bool(re.search(r"Capture\s+idle", text))
            and bool(re.search(r"Meeting\s+off", text)))


def freevram_guard(name: str) -> str | None:
    """Why stopping this allowlisted unit is blocked right now, else None.
    The automated meeting-guard: hex is only ever eligible when idle."""
    if name == "sunshine":
        _, mainpid = unit_owner_info(FREEVRAM_UNITS["sunshine"]["unit"])
        if moonlight_sessions_active(mainpid or None):
            return "moonlight-active"
    elif name == "hex":
        if not hex_is_idle():
            return "meeting-active"
    return None


def _park_app_identity(exe: str, comm: str) -> str | None:
    """Owner-approved session app key for a VRAM-holding process, else None.

    Matched only on the executable path or process name, never on a shell
    command that merely mentions an app.
    """
    exe = exe or ""
    low = exe.lower()
    base = os.path.basename(low)
    name = (comm or "").lower()
    if low.startswith("/opt/brave.com/brave/") and base == "brave":
        return "brave"
    if base in {"grokbuild", "grok-build"} or name in {"grokbuild", "grok-build"}:
        return "grokbuild"
    if low == "/usr/share/cursor/cursor" or (
            low.startswith("/usr/share/cursor/") and base == "cursor"):
        return "cursor"
    if low == "/opt/superset/superset" or (
            low.startswith("/opt/superset/") and base in {"superset", "paradev"}):
        return "paradev"
    return None


def foreign_gpu_holders(regged: dict) -> list[dict]:
    """GPU allocations outside managed model units, classified for freevram.

    Same probe and managed-unit exclusion as before the refactor; each row
    additionally records whether it belongs to an allowlisted owner-stoppable
    unit (matched by ControlGroup/MainPID, never by comm alone) and which
    session guard currently blocks stopping it. Owner-approved session apps
    carry `park` and media servers carry `media`; everything else is
    report-only.
    """
    try:
        rows = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()
        units = status_units(regged)
        groups = [u.get("ControlGroup", "") for u in units.values() if u.get("ControlGroup")]
        owners = {name: unit_owner_info(spec["unit"])
                  for name, spec in FREEVRAM_UNITS.items()}
        holders = []
        for row in rows:
            pid, used = [v.strip() for v in row.split(",")]
            try:
                cgroup_values = [
                    line.split(":", 2)[2]
                    for line in (Path("/proc") / str(int(pid)) / "cgroup")
                    .read_text().splitlines()
                    if len(line.split(":", 2)) == 3]
            except OSError:
                continue
            if any(actual == g or actual.startswith(g.rstrip("/") + "/")
                   for actual in cgroup_values for g in groups):
                continue
            exe_path = ""
            try:
                comm = (Path("/proc") / str(int(pid)) / "comm").read_text().strip()
                if comm.startswith("python"):
                    # python/comm says nothing; the venv (or cwd) names the app
                    app = ""
                    try:
                        exe_path = os.readlink(f"/proc/{pid}/exe")
                        exe_parts = Path(exe_path).parts
                        if "venvs" in exe_parts:
                            idx = exe_parts.index("venvs")
                            if idx + 1 < len(exe_parts):
                                app = exe_parts[idx + 1]
                    except OSError:
                        pass
                    if not app:
                        cwd = Path(f"/proc/{pid}/cwd").resolve()
                        app = cwd.name
                        if app.lower() in {"app", "src", "code", "backend", "frontend"}:
                            app = cwd.parent.name
                    if app:
                        comm = f"{comm} ({app})"
            except OSError:
                comm = "unknown"
            holder = {"pid": int(pid), "comm": comm, "mib": int(used),
                      "cgroup": cgroup_values, "name": comm,
                      "unit": None, "stoppable": False, "guard": None,
                      "park": None, "media": None}
            if not exe_path:
                try:
                    exe_path = os.readlink(f"/proc/{pid}/exe")
                except OSError:
                    exe_path = ""
            low_comm = str(comm).lower()
            if low_comm.startswith("python"):
                if "comfy" in low_comm:
                    holder["media"] = "comfyui"
                elif "maestro" in low_comm:
                    holder["media"] = "maestro"
            if holder["media"] is None and holder["park"] is None:
                holder["park"] = _park_app_identity(exe_path, comm)
            for name, (group, mainpid) in owners.items():
                if not group and not mainpid:
                    continue
                if (mainpid and int(pid) == mainpid) or (
                        group and any(actual == group
                                      or actual.startswith(group.rstrip("/") + "/")
                                      for actual in cgroup_values)):
                    holder.update(name=name, unit=FREEVRAM_UNITS[name]["unit"],
                                  stoppable=True, guard=freevram_guard(name),
                                  park=None, media=None)
                    break
            holders.append(holder)
        return holders
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return []


def foreign_gpu_usage(regged: dict) -> str:
    """List GPU allocations outside managed model units, for refusal context.

    The VRAM preflight credits only measured allocations belonging to managed
    units; when the projected free is short, the desktop is usually why. Name
    the processes so the owner can decide what to close, instead of guessing.
    Formatter over foreign_gpu_holders; output stays byte-identical to the
    pre-refactor version (regression-guarded in t31).
    """
    holders = foreign_gpu_holders(regged)
    return "; ".join(f"{h['comm']} (pid {h['pid']}, {h['mib']} MiB)"
                     for h in holders[:4])


def _pid_alive(pid: int) -> bool:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        return stat.rsplit(")", 1)[1].split()[0] not in {"Z", "X"}
    except (OSError, IndexError):
        return False


def _proc_cmdline(pid: int) -> list[str]:
    raw = (Path("/proc") / str(pid) / "cmdline").read_bytes()
    return [part.decode("utf-8", "replace") for part in raw.split(b"\0") if part]


def _proc_ppid(pid: int) -> int | None:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
        return int(stat.rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def parkable_session_processes() -> dict[str, dict]:
    """Group every process of the owner-approved session apps by app key.

    Returns {app: {"app", "roots", "pids"}}. Roots are the processes whose
    parent is outside the app (normally one per window/instance); only roots
    are signaled, and the whole app is watched until its processes exit.
    """
    uid = os.getuid()
    found: dict[str, dict] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            if entry.stat().st_uid != uid:
                continue
            exe = os.readlink(entry / "exe")
            comm = (entry / "comm").read_text().strip()
        except OSError:
            continue
        app = _park_app_identity(exe, comm)
        if not app:
            continue
        ppid = _proc_ppid(pid)
        group = found.setdefault(app, {"app": app, "pids": set(), "parents": {}})
        group["pids"].add(pid)
        group["parents"][pid] = ppid
    for group in found.values():
        pids = group["pids"]
        roots = sorted(pid for pid in pids if group["parents"].get(pid) not in pids)
        group["roots"] = roots or [min(pids)]
        del group["parents"]
    return found


def _park_root_record(app: str, pid: int) -> dict | None:
    """Everything needed to reopen one root process after the load."""
    proc = Path("/proc") / str(pid)
    try:
        argv = _proc_cmdline(pid)
        exe = os.readlink(proc / "exe")
        cwd = os.readlink(proc / "cwd")
        raw_env = (proc / "environ").read_bytes()
    except OSError:
        return None
    if not argv:
        return None
    # Chromium/Electron main processes rewrite /proc/<pid>/cmdline into one
    # space-joined process title; recover the real argv for relaunching.
    if len(argv) == 1 and " " in argv[0]:
        try:
            split = shlex.split(argv[0])
        except ValueError:
            split = argv[0].split()
        if split:
            argv = split
    if exe and os.path.isabs(exe) and argv:
        argv[0] = exe
    env: dict[str, str] = {}
    for item in raw_env.split(b"\0"):
        if b"=" in item:
            key, value = item.split(b"=", 1)
            env[key.decode("utf-8", "replace")] = value.decode("utf-8", "replace")
    return {"app": app, "pid": pid, "argv": argv, "exe": exe,
            "cwd": cwd or None, "env": env or None}


def _spawn_detached(argv: list[str], exe: str | None = None,
                    cwd: str | None = None, env: dict | None = None) -> None:
    """Relaunch an app outside the controller's systemd cgroup.

    A plain Popen child would inherit the tray service's cgroup and die when
    the tray restarts. systemd-run --user --scope moves it to its own transient
    app scope; if that is unavailable, fall back to a detached Popen.
    """
    env_map = env if env else None
    runtime = (env_map or os.environ).get("XDG_RUNTIME_DIR")
    bus = (env_map or os.environ).get("DBUS_SESSION_BUS_ADDRESS")
    if os.path.exists("/usr/bin/systemd-run") and (runtime or bus):
        command = ["/usr/bin/systemd-run", "--user", "--scope", "--quiet",
                   "--collect",
                   "--description=Reopened by local-model Free & load",
                   "--", *argv]
        try:
            proc = subprocess.Popen(
                command, cwd=cwd or None, env=env_map,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL, start_new_session=True,
                close_fds=True)
            # With --scope systemd-run stays alive with the app; a quick
            # nonzero exit means it could not launch it, so use the fallback.
            deadline = time.monotonic() + 0.5
            while time.monotonic() < deadline and proc.poll() is None:
                time.sleep(0.05)
            if proc.poll() is None or proc.returncode == 0:
                return
        except (OSError, ValueError):
            pass
    subprocess.Popen(
        argv, executable=exe or None, cwd=cwd or None, env=env_map,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)


def _restore_session_apps(records: list[dict], dry_run: bool = False) -> None:
    """Reopen parked apps detached, in the order they were recorded."""
    for record in records:
        app = record["app"]
        label = PARK_SESSION_APPS.get(app, app)
        argv = list(record["argv"])
        if app == "brave":
            child = any(a.startswith("--type=") for a in argv)
            app_window = any(a.startswith("--app-id=") for a in argv)
            if (not child and not app_window
                    and "--restore-last-session" not in argv):
                argv.append("--restore-last-session")
        if dry_run:
            print(f"would reopen {label}")
            continue
        try:
            _spawn_detached(argv, exe=record.get("exe"),
                            cwd=record.get("cwd"), env=record.get("env"))
            print(f"reopened {label}")
        except (OSError, ValueError) as exc:
            print(f"note: could not reopen {label}: {exc}")


def _park_session_app(app: str, dry_run: bool = False) -> list[dict]:
    """Gracefully close every process of one approved app; return restore records.

    Only SIGTERM is sent (never SIGKILL), so the app can save its session.
    Processes that do not exit within PARK_TIMEOUT_S are left running and
    are not reopened later (the app was never parked).
    """
    info = parkable_session_processes().get(app)
    if not info:
        return []
    label = PARK_SESSION_APPS.get(app, app)
    if dry_run:
        print(f"would close and reopen {label} "
              f"({len(info['pids'])} process(es))")
        return []
    records = [_park_root_record(app, pid) for pid in info["roots"]]
    records = [record for record in records if record]
    if not records:
        return []
    for record in records:
        try:
            os.kill(record["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
        except OSError as exc:
            print(f"note: could not ask {label} pid {record['pid']} to close: {exc}")
    deadline = time.monotonic() + PARK_TIMEOUT_S
    grace = None
    while time.monotonic() < deadline:
        alive_roots = [r for r in records if _pid_alive(r["pid"])]
        alive_any = [pid for pid in info["pids"] if _pid_alive(pid)]
        if not alive_roots:
            if not alive_any:
                break
            if grace is None:
                grace = time.monotonic() + 5.0
            elif time.monotonic() >= grace:
                break
        elif grace is not None:
            grace = None
        time.sleep(0.25)
    parked = [r for r in records if not _pid_alive(r["pid"])]
    for record in records:
        if _pid_alive(record["pid"]):
            print(f"note: {label} (pid {record['pid']}) did not close; left running")
    if parked:
        print(f"parked {label}; it reopens after the load")
    return parked


class ParkSession:
    """Apps, units and media weights temporarily parked for one load."""

    def __init__(self) -> None:
        self.need_mib = 0
        self.covered = False
        self.session_records: list[dict] = []
        self.stopped_units: list[str] = []
        self.released_media: list[str] = []
        self.parked_labels: list[str] = []
        self.restored = False

    def restore(self) -> None:
        """Reopen parked apps and restart parked units; idempotent."""
        if self.restored:
            return
        self.restored = True
        if self.session_records:
            _restore_session_apps(self.session_records)
        for name in self.stopped_units:
            unit = FREEVRAM_UNITS[name]["unit"]
            result = systemctl("start", unit)
            if result.returncode == 0:
                print(f"restarted {unit} (--free-vram)")
            else:
                why = (result.stderr.strip() or result.stdout.strip()
                       or f"see journalctl --user -u {unit}")
                print(f"note: could not restart {unit}: {why}")
        if self.parked_labels:
            print(f"--free-vram: parked then restored: "
                  f"{', '.join(self.parked_labels)}")
        if self.released_media:
            print(f"--free-vram: released weights: "
                  f"{', '.join(self.released_media)}")


def park_options(regged: dict) -> list[dict]:
    """Ordered VRAM sources Free & load may reclaim for one load.

    Media weight release goes first (non-destructive; servers stay open),
    then guarded desktop units cheapest first, then owner-approved session
    apps cheapest first. Each row: {kind, app, name, mib, guard}. Guarded
    rows stay in the list (visible, not counted as coverable).
    """
    try:
        holders = foreign_gpu_holders(regged)
    except Exception:
        holders = []
    units: list[dict] = []
    apps: dict[str, int] = {}
    measured_apps: set[str] = set()
    media: dict[str, int] = {}
    for holder in holders:
        mib = int(holder.get("mib") or 0)
        if holder.get("stoppable"):
            units.append({
                "kind": "unit", "app": holder["name"], "name": holder["name"],
                "mib": mib, "guard": holder.get("guard")})
            continue
        app = holder.get("park")
        if app:
            apps[app] = apps.get(app, 0) + mib
            measured_apps.add(app)
        media_name = holder.get("media")
        if media_name:
            media[media_name] = media.get(media_name, 0) + mib
    # Graphics apps such as Brave do not appear in nvidia-smi's compute-app
    # list even while their compositor holds VRAM. Measure them from pmon's
    # per-process framebuffer memory (which includes graphics) before calling
    # them unmeasured; when even that is unavailable the row keeps mib=0,
    # measured=False and the outcome is verified by measuring free VRAM after
    # parking (and restored on a shortfall).
    running_apps: dict = {}
    try:
        running_apps = parkable_session_processes()
    except Exception:
        running_apps = {}
    unmeasured_apps = [app for app in running_apps if app not in measured_apps]
    if unmeasured_apps:
        procs = None
        try:
            procs = gpu_processes()
        except Exception:
            procs = None
        if procs is not None:
            by_pid = {int(row.get("pid") or 0): int(row.get("mib") or 0)
                      for row in procs if isinstance(row, dict)}
            for app in unmeasured_apps:
                pids = running_apps[app].get("pids") or ()
                total = sum(by_pid.get(int(pid), 0) for pid in pids)
                apps[app] = apps.get(app, 0) + total
                measured_apps.add(app)
    for app in running_apps:
        apps.setdefault(app, 0)
    busy = None
    if media:
        try:
            busy = bool(visual_block())
        except Exception:
            busy = True
    steps: list[dict] = []
    for app, mib in sorted(media.items(), key=lambda kv: -kv[1]):
        steps.append({
            "kind": "media", "app": app,
            "name": PARK_MEDIA_APPS.get(app, app), "mib": mib,
            "guard": "visual-busy" if busy else None})
    steps.extend(sorted(units, key=lambda row: row["mib"]))
    for app, mib in sorted(apps.items(), key=lambda kv: (kv[1] == 0, kv[1], kv[0])):
        steps.append({
            "kind": "session", "app": app,
            "name": PARK_SESSION_APPS.get(app, app), "mib": mib,
            "measured": app in measured_apps,
            "guard": None})
    return steps


def park_for_need(regged: dict, need_mib: int, dry_run: bool = False,
                  options: list[dict] | None = None) -> ParkSession:
    """Free `need_mib` additional MiB by parking allowed apps/units.

    Refuses before touching anything when the allowed sources cannot cover
    the need. Anything parked is restored immediately if the measured free
    memory still falls short. Callers must call session.restore() after the
    load (success or failure) when covered is True.
    """
    session = ParkSession()
    session.need_mib = max(0, int(need_mib))
    free = vram_free_mib()
    if free is None:
        print("refusing: cannot read free VRAM from nvidia-smi")
        return session
    base = free
    target = base + session.need_mib
    if base >= target:
        session.covered = True
        return session
    steps = park_options(regged) if options is None else options
    unguarded = [step for step in steps if not step.get("guard")]
    known = base + sum(int(step["mib"]) for step in unguarded
                       if int(step.get("mib") or 0) > 0)
    unknown_present = any(int(step.get("mib") or 0) <= 0
                          and step.get("measured") is not True
                          for step in unguarded)
    if known < target and not unknown_present:
        print(f"--free-vram: allowed apps and units can free at most "
              f"{known - base} MiB now; {session.need_mib} MiB is needed "
              f"(free {base} MiB). Nothing was closed.")
        return session
    if dry_run:
        projected = base
        for step in unguarded:
            if projected >= target:
                break
            if (step.get("kind") == "session"
                    and int(step.get("mib") or 0) <= 0
                    and step.get("measured") is True):
                continue
            label = step["name"]
            mib = int(step["mib"])
            size = f" ({mib} MiB)" if mib > 0 else " (amount unmeasured)"
            if step["kind"] == "session":
                print(f"would close and reopen {label}{size}")
            elif step["kind"] == "unit":
                print(f"would stop {FREEVRAM_UNITS[label]['unit']} "
                      f"({label}, {step['mib']} MiB)")
            else:
                print(f"would release {label} weights ({step['mib']} MiB)")
            projected += max(0, mib)
        if projected < target and unknown_present:
            print("  (the unmeasured app is closed only if the measured "
                  "sources do not cover the gap; memory is re-measured)")
        session.covered = True
        return session
    for step in unguarded:
        before = vram_free_mib()
        if before is not None and before >= target:
            break
        kind = step["kind"]
        if (kind == "session" and int(step.get("mib") or 0) <= 0
                and step.get("measured") is True):
            print(f"note: {step['name']} holds no measurable VRAM; left alone")
            continue
        if kind == "media":
            urls = verified_media_urls() or {}
            app = step["app"]
            url = urls.get(app)
            if not url:
                print(f"note: cannot verify the {step['name']} endpoint; left alone")
                continue
            action = unload_comfy if app == "comfyui" else unload_maestro
            state, detail = action(url)
            print(f"{app}: {detail}")
            if state == "freed":
                session.released_media.append(step["name"])
        elif kind == "unit":
            name = step["name"]
            unit = FREEVRAM_UNITS[name]["unit"]
            result = systemctl("stop", unit)
            if result.returncode != 0:
                why = (result.stderr.strip() or result.stdout.strip()
                       or f"see journalctl --user -u {unit}")
                print(f"note: could not stop {unit}: {why}")
                continue
            session.stopped_units.append(name)
            session.parked_labels.append(name)
            print(f"stopped {unit} ({name}, {step['mib']} MiB)")
        elif kind == "session":
            records = _park_session_app(step["app"])
            if records:
                session.session_records.extend(records)
                session.parked_labels.append(step["name"])
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            now_free = vram_free_mib()
            if now_free is None or now_free >= target:
                break
            if before is not None and now_free > before:
                break
            time.sleep(0.25)
    final_free = vram_free_mib()
    session.covered = final_free is not None and final_free >= target
    if not session.covered:
        print(f"--free-vram: freed to {final_free if final_free is not None else 'unknown'} MiB; "
              f"still short of {target} MiB. Restoring what was parked.")
        session.restore()
    return session


def memory_owners(proc=Path("/proc")):
    """Group same-user processes by their innermost service, else comm."""
    uid = os.getuid()
    totals = {}
    for path in proc.iterdir():
        if not path.name.isdigit():
            continue
        try:
            if path.stat().st_uid != uid:
                continue
            private = pss = 0
            for line in (path / "smaps_rollup").read_text().splitlines():
                key, _, value = line.partition(":")
                if key in ("Private_Clean", "Private_Dirty"):
                    private += int(value.split()[0])
                elif key == "Pss":
                    pss += int(value.split()[0])
            parts = (path / "cgroup").read_text(errors="replace").strip().split("/")
            name = next((part for part in reversed(parts)
                         if part.endswith(".service") and not part.startswith("user@")), None)
            if not name:
                name = (path / "comm").read_text(errors="replace").strip()
        except (OSError, ValueError, IndexError):
            continue
        group = totals.setdefault(name, [0, 0, 0])
        group[0] += private
        group[1] += pss
        group[2] += 1
    rows = [{"name": name, "private_mib": round(private / 1024, 1),
             "pss_mib": round(pss / 1024, 1), "count": count}
            for name, (private, pss, count) in totals.items()]
    return sorted(rows, key=lambda row: (-row["pss_mib"], row["name"]))


def gpu_processes():
    """First device, like gpu_memory(). Include graphics, not just CUDA."""
    try:
        result = subprocess.run(["nvidia-smi", "pmon", "-i", "0", "-s", "m", "-c", "1"],
                                capture_output=True, text=True, check=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    rows = {}
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 4 or fields[0] != "0" or not fields[1].isdigit():
            continue
        if not fields[3].isdigit():
            continue
        pid = int(fields[1])
        try:
            name = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
        except OSError:
            name = "Unknown"
        rows[pid] = {"name": name, "pid": pid, "type": fields[2],
                     "mib": int(fields[3])}
    return sorted(rows.values(), key=lambda r: -r["mib"])


def cmd_memory():
    gpu, ram = gpu_memory(), ram_memory()
    reservations, error = read_reservations()
    vram_hold, ram_hold = reserved_totals(active_reservations(reservations))
    summary = (f"Safety margin: {VRAM_RESERVE_MIB:,} MiB VRAM · {RAM_RESERVE_MIB:,} MiB RAM. "
               + ("Reservations unavailable." if error else
                  f"Reserved for other work: {vram_hold:,} MiB VRAM · {ram_hold:,} MiB RAM."))
    print(json.dumps({"gpu": gpu, "ram": ram, "owners": memory_owners(),
                      "gpu_processes": gpu_processes(), "summary": summary}))
    return 0


def ram_giants() -> list[dict]:
    """Processes holding DEEP_FREE_RAM_MIB or more of resident RAM (report-only)."""
    out: list[dict] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in {os.getpid(), os.getppid()}:
            continue
        try:
            rss_mib = 0
            name = ""
            for line in (entry / "status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    rss_mib = int(line.split()[1]) // 1024
                elif line.startswith("Name:"):
                    name = line.split(None, 1)[1].strip()
            if rss_mib < DEEP_FREE_RAM_MIB:
                continue
            if DEEP_FREE_KEEP.match(name.lower()):
                continue
            try:
                cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ") \
                    .decode("utf-8", "replace").strip() or name
            except OSError:
                cmd = name
            out.append({"pid": pid, "name": name, "mib": rss_mib, "cmd": cmd[:140]})
        except OSError:
            continue
    out.sort(key=lambda h: -h["mib"])
    return out


def deep_free_view(regged: dict) -> dict:
    """Every VRAM holder and RAM giant, classified for the deep unload.

    foreign_gpu_holders already excludes registry-unit processes and marks
    allowlisted owners (sunshine/hex, with their guards). What is left is
    either a keep-listed desktop app, a small holder under the threshold, or
    an unknown engine this pass may stop."""
    view: dict = {"unknown": [], "kept": [], "allowlisted": [],
                  "ram_giants": ram_giants()}
    for h in foreign_gpu_holders(regged):
        comm = h["name"].split(" (")[0].strip()
        if h["stoppable"]:
            view["allowlisted"].append(h)
        elif DEEP_FREE_KEEP.match(comm) or DEEP_FREE_KEEP.match(h["name"].lower()):
            view["kept"].append(h)
        elif h["mib"] >= DEEP_FREE_VRAM_MIB:
            view["unknown"].append(h)
        else:
            view["kept"].append(h)
    return view


def _wrapper_pids(pid: int) -> list[int]:
    """The holder's parent process when its cmdline looks like a model-server
    wrapper (it dies with the engine, or the port would keep being answered)."""
    try:
        ppid = int(next(line.split()[1] for line in
                        Path(f"/proc/{pid}/status").read_text().splitlines()
                        if line.startswith("PPid:")))
    except (OSError, StopIteration, ValueError, IndexError):
        return []
    if ppid <= 1:
        return []
    try:
        cmd = (Path(f"/proc/{ppid}/cmdline").read_bytes().replace(b"\0", b" ")
               .decode("utf-8", "replace"))
    except OSError:
        return []
    return [ppid] if DEEP_FREE_WRAPPER.search(cmd) else []


def deep_free_unknown(regged: dict, dry_run: bool,
                      only_pids: set[int] | None = None) -> dict:
    """Stop unrecognized VRAM holders — the agnostic pass of stop-all and scan.

    only_pids restricts the pass to those pids (scan's --only-pid test mode);
    None means every unknown holder the view found. Registered units are
    never touched here; allowlisted units are only reported by the view."""
    view = deep_free_view(regged)
    targets = [h for h in view["unknown"]
               if only_pids is None or h["pid"] in only_pids]
    stopped: list[dict] = []
    failed: list[dict] = []
    for h in targets:
        label = f"{h['comm']} (pid {h['pid']}, {h['mib']} MiB)"
        if dry_run:
            print(f"would stop unrecognized VRAM holder {label}")
            stopped.append(h)
            continue
        pids = [h["pid"]] + _wrapper_pids(h["pid"])
        print(f"stopping unrecognized VRAM holder {label}"
              + (f" with its server wrapper pid(s) {pids[1:]}" if len(pids) > 1 else ""))
        if terminate_pids(pids, "deep-scan", "unknown VRAM holder of unload-all"):
            stopped.append(h)
        else:
            failed.append(h)
    return {"view": view, "targets": targets, "stopped": stopped, "failed": failed}


def cmd_scan(regged: dict, confirmed: bool, dry_run: bool,
             only_pids: set[int]) -> int:
    """The agnostic pass on its own: report every VRAM holder and RAM giant;
    with --yes stop the unrecognized VRAM holders (--only-pid <pid> for one).
    Registered units are never touched by scan."""
    view = deep_free_view(regged)
    if view["unknown"]:
        print("unrecognized VRAM holders (stopped with --yes):")
        for h in view["unknown"]:
            print(f"  pid {h['pid']}: {h['comm']} — {h['mib']} MiB")
    else:
        print("no unrecognized VRAM holders")
    if view["kept"]:
        print("desktop/interactive VRAM holders (left alone):")
        for h in view["kept"]:
            print(f"  pid {h['pid']}: {h['comm']} — {h['mib']} MiB")
    if view["allowlisted"]:
        print("allowlisted units (their own guards apply; see freevram):")
        for h in view["allowlisted"]:
            guard = f", blocked: {h['guard']}" if h["guard"] else ""
            print(f"  {h['name']} (pid {h['pid']}, {h['mib']} MiB{guard})")
    if view["ram_giants"]:
        print(f"processes holding ≥ {DEEP_FREE_RAM_MIB // 1024} GiB of RAM (reported only):")
        for h in view["ram_giants"]:
            print(f"  pid {h['pid']}: {h['name']} — {h['mib']} MiB — {h['cmd']}")
    if not confirmed:
        print("report only; repeat with --yes to stop the unrecognized holders"
              + (", or --yes --only-pid <pid> for one" if view["unknown"] else ""))
        return 0
    result = deep_free_unknown(regged, dry_run, only_pids=only_pids or None)
    log({"action": "scan", "ok": not result["failed"], "dry_run": dry_run,
         "stopped": [h["pid"] for h in result["stopped"]],
         "failed": [h["pid"] for h in result["failed"]]})
    if not dry_run and result["stopped"]:
        print(f"GPU free: {vram_free_mib()} MiB")
    return 1 if result["failed"] else 0


def vram_refusal(problem: str, regged: dict, need_mib: int | None = None) -> str:
    """Refusal text plus, for VRAM shortfalls, who else is holding the GPU
    and the self-service hint when the caller knows the shortfall."""
    if "MiB VRAM" not in problem:
        return problem
    detail = foreign_gpu_usage(regged)
    if not detail:
        return problem
    text = (f"{problem}\n  VRAM held outside managed models: {detail}\n"
            "  Closing those processes frees VRAM; then retry the switch.")
    if need_mib is not None and need_mib > 0:
        text += ("\n  One click: choose the model in the tray and press Load — "
                 "approved apps close, the model loads, then the apps reopen.")
        text += (f"\n  Self-service: local-model switch <id> --yes --free-vram "
                 "   (or: local-model freevram list)")
    return text


def other_running(regged: dict, model_id: str) -> list[str]:
    return [m for m in running(regged) if m != model_id]


def observed_reclaimable_mib(regged: dict, outgoing: list[str]) -> int | None:
    """Credit only measured NVIDIA allocations belonging to outgoing units.

    Missing/unsupported driver accounting gives no estimate-based credit.
    This workstation supports a single NVIDIA GPU; multi-GPU needs an
    explicit device policy rather than guessing which free-memory row to use.
    """
    try:
        devices = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()
        if len(devices) != 1:
            return None
        gpu, total = [v.strip() for v in devices[0].split(",")]
        units = status_units({mid: regged[mid] for mid in outgoing})
        groups = [units.get(regged[mid]["unit"], {}).get("ControlGroup", "")
                  for mid in outgoing]
        if not all(groups):
            return None
        rows = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout.splitlines()
        allocations = {}
        for row in rows:
            device, pid, used = [v.strip() for v in row.split(",")]
            if device != gpu:
                continue
            proc = Path("/proc") / str(int(pid))
            cgroups = [line.split(":", 2)[2] for line in
                       (proc / "cgroup").read_text().splitlines()]
            if any(actual == group or actual.startswith(group.rstrip("/") + "/")
                   for actual in cgroups for group in groups):
                allocations[int(pid)] = int(used)
        return min(sum(allocations.values()), int(total))
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def observed_reclaimable_ram_mib(regged: dict, outgoing: list[str],
                                 root=Path("/sys/fs/cgroup")) -> int | None:
    """Estimate outgoing anonymous + shared RAM, capped at MemoryCurrent.

    MemAvailable already credits reclaimable file cache. cgroup v2 file
    includes shmem; read shmem directly. Recheck after stopping, since
    shared pages can outlive the unit.
    """
    try:
        units = status_units({mid: regged[mid] for mid in outgoing})
        total = 0
        seen = set()
        for mid in outgoing:
            unit = units[regged[mid]["unit"]]
            group = Path(unit["ControlGroup"])
            if not group.is_absolute() or group == Path("/") or ".." in group.parts:
                return None
            if group in seen:
                continue
            if any(g in group.parents or group in g.parents for g in seen):
                return None
            seen.add(group)
            stat = root / group.relative_to("/") / "memory.stat"
            fields = dict(line.split() for line in stat.read_text().splitlines())
            anon, shared = int(fields["anon"]), int(fields["shmem"])
            current = int(unit["MemoryCurrent"])
            if min(anon, shared, current) < 0:
                return None
            total += min(current, anon + shared)
        return total // (1024 * 1024)
    except (OSError, ValueError, TypeError, KeyError):
        return None


def foreign_listener(model: dict) -> bool:
    """Port in use while our unit is not active: another process owns it."""
    return port_open(model["port"]) and not unit_active(model["unit"])


def expected_id(model: dict) -> str:
    """The id the engine will actually report. Strata uses the model file name;
    llama.cpp uses the --alias we launch it with."""
    return model.get("served_id") or model.get("alias") or model["id"]


def wait_until_serving(model: dict,
                       expected_vram_mib: int | None = None) -> tuple[bool, str]:
    alias = expected_id(model)
    expected_vram = int(expected_vram_mib if expected_vram_mib is not None
                        else model.get("vram_mib", 0))
    started = time.monotonic()
    deadline = started + START_TIMEOUT_S
    foreign_seen = 0
    while time.monotonic() < deadline:
        state = unit_active_state(model["unit"])
        if state == "unknown":
            return False, f"systemd cannot report {model['unit']} ({state})"
        if state in {"inactive", "failed"}:
            if time.monotonic() - started < START_GRACE_S:
                # The start job is still being queued; an immediate
                # --no-block start often reports inactive for a moment.
                time.sleep(1)
                continue
            return False, f"unit {model['unit']} exited during startup ({state})"
        if state not in {"activating", "active", "reloading"}:
            return False, f"unit {model['unit']} is {state} during startup"
        served = served_model(model["port"])
        if served is not None:
            if served == alias:
                if not model_health_ok(model):
                    time.sleep(2)
                    continue
                if model.get("engine") == "llama.cpp" and expected_vram:
                    # One-shot sampling can catch the process before its
                    # allocation is visible; retry briefly before deciding.
                    minimum = max(256, expected_vram // 4)
                    allocation = None
                    for _ in range(3):
                        allocation = observed_reclaimable_mib(
                            {model["id"]: model}, [model["id"]])
                        if allocation is not None and allocation >= minimum:
                            break
                        time.sleep(2)
                    # Residency corroboration, not an execution/throughput claim.
                    if allocation is None or allocation < minimum:
                        return False, ("HTTP identity is ready but expected GPU "
                                       f"residency is unverified ({allocation} MiB)")
                return True, ""
            foreign_seen += 1
            if foreign_seen >= 3:
                return False, (
                    f"port {model['port']} answers as '{served}', not '{alias}'; "
                    "another process owns the port"
                )
        time.sleep(2)
    return False, f"timed out after {START_TIMEOUT_S}s waiting for {alias} to serve"


def llama_ngl(model: dict) -> int | None:
    args = list(model.get("args") or [])
    try:
        return int(args[args.index("-ngl") + 1])
    except (ValueError, IndexError):
        return None


def plan_fit(model: dict, free_mib: int | None, extra_ram_mib=0) -> dict | None:
    """How many GPU layers to drop so a llama.cpp model fits in free VRAM.

    Per-layer size is derived from the registry estimate divided by the
    configured -ngl; that over-attributes KV/buffers to layers, so the plan
    drops slightly more than strictly needed. The engine remains the judge.
    """
    if model.get("engine") != "llama.cpp" or free_mib is None:
        return None
    ngl = llama_ngl(model)
    if not ngl or ngl <= 0:
        return None
    need = int(model["vram_mib"]) + VRAM_RESERVE_MIB
    short = need - int(free_mib)
    if short <= 0:
        return None
    per_layer = int(model["vram_mib"]) / ngl
    drop = math.ceil((short + VRAM_RESERVE_MIB) / per_layer)
    new_ngl = max(0, ngl - drop)
    if new_ngl >= ngl:
        return None
    moved = math.ceil(min(drop, ngl) * per_layer)
    adjusted = dict(model, ram_mib=model["ram_mib"] + moved)
    available = ram_available_mib()
    if available is None:
        return None
    if budget_block(adjusted, free_mib, available + extra_ram_mib):
        return None
    return {
        "current": ngl,
        "ngl": new_ngl,
        "moved_mib": moved,
        "est_vram_mib": max(0, round(int(model["vram_mib"]) - drop * per_layer)),
    }


def write_ngl_override(model_id: str, ngl: int) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    NGLOVERRIDE.write_text(json.dumps(
        {"model": model_id, "ngl": int(ngl), "ts": time.time()}))


def clear_ngl_override() -> None:
    try:
        NGLOVERRIDE.unlink()
    except OSError:
        pass


def cmd_start(regged: dict, model_id: str, dry_run: bool,
              preflight: bool = True, fit: bool = False,
              cleanup_failure: bool = True, remember: bool = True,
              coexist: bool = False, sync: bool = True) -> int:
    model = regged[model_id]
    if not model.get("enabled"):
        print(f"refusing: {model_id} is disabled ({model.get('notes', 'no reason given')})")
        log({"action": "start", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    if unit_active(model["unit"]):
        ok, why = wait_until_serving(model)
        print(f"{model_id} is already running" if ok else f"not ready: {why}")
        if not ok:
            return 1
        if dry_run:
            return 0
        if remember:
            record_last_used(model_id)
        sync_result = sync_gateway_multi(
            regged, running(regged), primary=model_id) if sync else "synced"
        return 0 if sync_result in {"synced", "already-current"} else 1
    others = other_running(regged, model_id)
    if others and not coexist:
        print(
            f"refusing: {', '.join(others)} is running. Use `local-model switch {model_id} --yes` "
            "so the unload is explicit."
        )
        log({"action": "start", "model": model_id, "ok": False, "error": "other model running"})
        return 1
    if not coexist:
        # A model started as the only resident always serves its registry
        # port; a leftover port-state file would silently re-home it while
        # the gateway still points at the registry port.
        clear_port_state(model_id)
    if foreign_listener(model):
        print(
            f"refusing: port {model['port']} is already in use by a process that is not "
            f"{model['unit']}. Find it with: ss -ltnp 'sport = :{model['port']}'"
        )
        return 1
    problem = memory_problem(model) if preflight else None
    need_hint = None
    fit_plan = None
    if problem and "MiB VRAM" in problem and not ram_short(problem):
        free_now = vram_free_mib()
        if free_now is not None:
            need_hint = max(0, int(model["vram_mib"]) + VRAM_RESERVE_MIB - free_now)
        plan = plan_fit(model, free_now)
        if plan:
            if fit:
                fit_plan = plan
            elif not dry_run and sys.stdin.isatty():
                print(f"not enough VRAM: "
                      f"{vram_refusal(problem, regged, need_mib=need_hint)}")
                answer = input(
                    f"Fit by moving ~{plan['moved_mib']} MiB to RAM "
                    f"({plan['ngl']} of {plan['current']} layers on GPU)? [y/N] ")
                if answer.strip().lower() in {"y", "yes"}:
                    fit_plan = plan
        elif fit:
            text = vram_refusal(problem, regged, need_mib=need_hint)
            print(f"refusing: --fit cannot help {model_id}: {text}")
            log({"action": "start", "model": model_id, "ok": False,
                 "error": "--fit cannot help", "detail": problem})
            return 1
    if fit_plan:
        print(f"fit: {fit_plan['ngl']} of {fit_plan['current']} layers on GPU, "
              f"~{fit_plan['moved_mib']} MiB moved to RAM"
            + (" (CPU-only: expect very slow)" if fit_plan["ngl"] == 0 else ""))
        if not dry_run:
            write_ngl_override(model_id, fit_plan["ngl"])
        problem = None
    if problem:
        text = vram_refusal(problem, regged, need_mib=need_hint)
        print(f"refusing: {text}")
        if not ram_short(problem) and plan_fit(model, vram_free_mib()):
            print("  Or retry with --fit to put some GPU layers on CPU.")
        log({"action": "start", "model": model_id, "ok": False, "error": problem})
        return 1
    if model.get("backend_auth") == "none":
        print(
            f"warning: {model_id}'s engine has no API key, so while it runs any local "
            "process can call the model port directly and skip the gateway."
        )
    if dry_run:
        print(f"would start {model['unit']}"
              + (f" with -ngl {fit_plan['ngl']}" if fit_plan else ""))
        return 0
    print(f"starting {model_id} ...")
    if systemctl("is-failed", "--quiet", model["unit"]).returncode == 0:
        # A crashed unit keeps its failed state and its start counter; clear both
        # so a deliberate start after an approved unload is not blocked.
        systemctl("reset-failed", model["unit"])
    result = systemctl("start", "--no-block", model["unit"])
    if result.returncode != 0:
        clear_ngl_override()
        print(f"start failed: {result.stderr.strip() or 'see journalctl --user -u ' + model['unit']}")
        log({"action": "start", "model": model_id, "ok": False, "error": result.stderr.strip()})
        return 1
    # --no-block: systemctl used to wait for ExecStartPost, so a failed load was
    # only reported after the unit's full TimeoutStartSec (10 min for gemma).
    # wait_until_serving polls state + health itself and fails within seconds.
    ok, why = wait_until_serving(
        model, fit_plan["est_vram_mib"] if fit_plan else None)
    clear_ngl_override()
    if not ok:
        print(f"{model_id} did not come up: {why}")
        print(f"  check: journalctl --user -u {model['unit']} -n 50")
        if cleanup_failure:
            if unit_active_state(model["unit"]) in {"activating", "active", "reloading"}:
                systemctl("stop", model["unit"])
            systemctl("reset-failed", model["unit"])
        log({"action": "start", "model": model_id, "ok": False, "error": why})
        return 1
    print(f"{model_id} is up on 127.0.0.1:{model['port']} and reports {expected_id(model)}")
    log({"action": "start", "model": model_id, "ok": True})
    if remember:
        record_active(model_id)
    if sync:
        sync_result = sync_gateway_multi(regged, running(regged), primary=model_id)
        if sync_result != "synced":
            print(f"note: gateway allowlist sync: {sync_result}")
        if sync_result not in {"synced", "already-current"}:
            print("backend loaded, but gateway synchronization failed; not chat-ready")
            return 1
        # Never chat here: this runs inside the guarded transition, where
        # admission is paused. The one chat probe is report_gateway_readiness,
        # which main() runs only after admission has been resumed.
    return 0


def report_gateway_readiness(target_id: str = "", timeout: float = 8.0) -> None:
    """After a transition: gate open, and can a chat actually answer?

    Runs after resume, so a pending-gate 503 is not mistaken for a slow model.
    Informational only: a failed probe never turns a verified load into an error.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if admission_status().get("paused") is False:
            break
        time.sleep(0.3)
    else:
        print("note: the admission gate is still closed; new chats will wait")
        return
    try:
        key = (Path.home() / ".local/share/bifrost-local/app-keys/"
               "opencode-local-llama.key").read_text().strip()
    except OSError:
        return
    expected = f"local-llama/{target_id}" if target_id else ""
    models = []
    # The provider list can lag a config sync by a moment; wait for the id
    # this transition actually started instead of trusting list order.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request("http://127.0.0.1:18081/v1/models",
                                             headers={"Authorization": f"Bearer {key}"})
            with OPENER.open(request, timeout=5) as response:
                models = [m["id"] for m in json.load(response).get("data", [])
                          if str(m.get("id", "")).startswith("local-llama")]
        except (OSError, ValueError, KeyError):
            models = []
        if models and (not expected or expected in models):
            break
        time.sleep(0.4)
    if expected and expected not in models and models:
        print(f"note: the gateway lists {', '.join(models[:2])} but not {expected}; "
              "a request may hit a stale route once")
        models = [expected] + models
    if not models:
        print("note: the gateway lists no local model; check `local-model status`")
        return
    chosen = expected if expected in models else models[0]
    body = json.dumps({"model": chosen, "max_tokens": 1, "stream": False,
                       "messages": [{"role": "user", "content": "ok"}]}).encode()
    probe = urllib.request.Request(
        "http://127.0.0.1:18081/v1/chat/completions", data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with OPENER.open(probe, timeout=timeout) as response:
            if response.status != 200:
                print("note: the gateway did not answer the readiness probe; "
                      "the first chat may fail once")
    except (urllib.error.URLError, OSError, ValueError) as exc:
        print(f"note: gateway readiness unverified ({type(exc).__name__}); "
              "the first chat may need a retry")


def cmd_add(regged: dict, model_id: str, confirmed: bool, dry_run: bool,
            fit: bool = False) -> int:
    """Load a model ALONGSIDE the running resident(s) on a secondary port.

    Never unloads anything: a fit refusal is final and says so in one clear
    message. With nothing running, add is exactly `start`; with the target
    already resident it is idempotent. The fit gate (measured peaks, 512 MiB
    post-add headroom) runs before anything is touched. Disable the whole
    feature with LOCAL_MODEL_MULTI=0.
    """
    if _os.environ.get("LOCAL_MODEL_MULTI", "1") == "0":
        print("refusing: multi-load is disabled (LOCAL_MODEL_MULTI=0)")
        log({"action": "add", "model": model_id, "ok": False,
             "error": "disabled by LOCAL_MODEL_MULTI"})
        return 1
    model = regged[model_id]
    if not model.get("enabled"):
        print(f"refusing: {model_id} is disabled ({model.get('notes', 'no reason given')})")
        log({"action": "add", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    if model.get("engine") == "maya" or model.get("start_script"):
        engine = model.get("engine", "script")
        print(f"refusing to add {model_id}: {engine} controls its own fixed port; "
              "it cannot take a secondary port alongside another resident")
        log({"action": "add", "model": model_id, "ok": False,
             "error": f"{engine} fixed-port engine"})
        return 1
    residents = running(regged)
    if model_id in residents:
        print(f"{model_id} is already resident; nothing to add")
        return 0
    if not residents:
        return cmd_start(regged, model_id, dry_run, fit=fit)
    conflict = alias_conflict(model, [regged[r] for r in residents])
    if conflict:
        print(f"refusing to add {model_id}: {conflict}")
        log({"action": "add", "model": model_id, "ok": False, "error": conflict})
        return 1
    problem = add_fit_problem(model, residents)
    if problem:
        print(f"refusing to add {model_id}: {problem}")
        log({"action": "add", "model": model_id, "ok": False, "error": problem})
        return 1
    port = allocate_secondary_port(residents)
    if port is None:
        print(f"refusing to add {model_id}: no free secondary port in "
              f"{SECONDARY_PORT_FIRST}-{SECONDARY_PORT_LAST}")
        log({"action": "add", "model": model_id, "ok": False, "error": "no free secondary port"})
        return 1
    if dry_run:
        print(f"would add {model_id} alongside {', '.join(residents)} on "
              f"127.0.0.1:{port} (fits: {peak_vram_mib(model)} MiB VRAM peak, "
              f"{peak_ram_mib(model)} MiB RAM)")
        return 0
    print(f"adding {model_id} alongside {', '.join(residents)} on 127.0.0.1:{port} ...")
    write_port_state(model_id, port)
    resident_model = dict(model, port=port)
    if systemctl("is-failed", "--quiet", model["unit"]).returncode == 0:
        systemctl("reset-failed", model["unit"])
    result = systemctl("start", "--no-block", model["unit"])
    if result.returncode != 0:
        clear_port_state(model_id)
        print(f"start failed: {result.stderr.strip() or 'see journalctl --user -u ' + model['unit']}")
        log({"action": "add", "model": model_id, "ok": False, "error": result.stderr.strip()})
        return 1
    ok, why = wait_until_serving(resident_model)
    if not ok:
        print(f"{model_id} did not come up: {why}")
        print(f"  check: journalctl --user -u {model['unit']} -n 50")
        if unit_active_state(model["unit"]) in {"activating", "active", "reloading"}:
            systemctl("stop", model["unit"])
        systemctl("reset-failed", model["unit"])
        clear_port_state(model_id)
        log({"action": "add", "model": model_id, "ok": False, "error": why})
        return 1
    print(f"{model_id} is up on 127.0.0.1:{port} and reports {expected_id(model)}")
    free = vram_free_mib()
    if free is not None and free < ADD_VRAM_HEADROOM_MIB:
        print(f"warning: only {free} MiB VRAM is free after adding {model_id}; "
              "consider unloading a model (`local-model stop <id> --yes`).")
    new_residents = residents + [model_id]
    record_active_multi(residents[0], new_residents)
    record_last_used(model_id)
    sync_result = sync_gateway_multi(regged, new_residents, primary=residents[0])
    if sync_result not in {"synced", "already-current"}:
        print(f"note: gateway synchronization: {sync_result}")
        print(f"{model_id} is loaded but not chat-ready; "
              f"{residents[0]} keeps serving as before.")
        log({"action": "add", "model": model_id, "ok": False,
             "error": f"gateway {sync_result}"})
        return 1
    log({"action": "add", "model": model_id, "ok": True, "port": port,
         "residents": new_residents, "gateway": sync_result})
    return 0


def stop_and_wait(model_id: str, model: dict, dry_run: bool,
                  strict: bool = False) -> bool:
    # An added resident serves its port-state port, not its registry port. Using
    # the registry port here used to wait on the primary and could force-free it.
    actual_port = read_port_state(model_id) or int(model["port"])
    probe = dict(model, port=actual_port)
    if dry_run:
        print(f"would stop {model['unit']}")
        return True
    drain = drain_requests(probe)
    if drain not in {"idle", "drained"}:
        # Owner policy 2026-12-05: unloads are forceful for every engine.
        # An engine that cannot confirm idle (e.g. Maya) or a chat still in
        # flight no longer blocks the stop; the request stream is cut.
        print(f"note: no confirmed idle state ({drain}); unloading forcefully "
              "per owner policy - an in-flight chat will be cut")
        log({"action": "drain", "model": model_id, "result": f"forced ({drain})"})
    if drain == "idle":
        print("no in-flight requests; stopping now")
    elif drain == "drained":
        print("in-flight requests finished; stopping now")
    print(f"stopping {model_id} ...")
    free_before = vram_free_mib()
    result = systemctl("stop", model["unit"])
    if result.returncode != 0:
        print(f"stop failed: {result.stderr.strip()}")
        log({"action": "stop", "model": model_id, "ok": False, "error": result.stderr.strip()})
        return False
    deadline = time.monotonic() + STOP_TIMEOUT_S
    while time.monotonic() < deadline:
        released = (unit_active_state(model["unit"]) in {"inactive", "failed"}
                    if strict else not unit_active(model["unit"]))
        if released and not port_open(actual_port):
            break
        time.sleep(1)
    else:
        # Owner forceful-unload policy: a slow or wedged shutdown is not a
        # reason to leave the model serving. Kill the remainder by port
        # (and maya engine markers), then judge by the port.
        print(f"{model_id} did not stop within {STOP_TIMEOUT_S}s; force-freeing")
        force_free_model(probe, dry_run)
        if not port_open(actual_port):
            log({"action": "stop", "model": model_id, "ok": True, "forced": True,
                 "vram_free_mib": vram_free_mib()})
            return True
        print(f"{model_id} still serving after force-free")
        log({"action": "stop", "model": model_id, "ok": False, "error": "stop timeout"})
        return False
    free = vram_free_mib()
    # Compare freed VRAM against roughly half the registry estimate (the
    # declared figure is a peak and runs ~1 GiB high; the desktop baseline
    # fluctuates). The old absolute comparison flagged a successful qwen4
    # unload as "vram not returned" (owner report 2026-12-08).
    expected = max(512, int(model["vram_mib"] * 0.5))
    freed = (free - free_before) if (free is not None and free_before is not None) else None
    if freed is not None and freed < expected:
        for _ in range(20):
            free = vram_free_mib()
            freed = (free - free_before) if (free is not None and free_before is not None) else None
            if freed is not None and freed >= expected:
                break
            time.sleep(1)
        if freed is not None and freed < expected:
            print(
                f"warning: {model_id} stopped, but only {freed} MiB VRAM was freed "
                f"(expected about {expected} MiB). Something else is holding memory."
            )
            log({"action": "stop", "model": model_id, "ok": True,
                 "warning": "vram below expectation", "freed_mib": freed,
                 "vram_free_mib": free})
            return True
    log({"action": "stop", "model": model_id, "ok": True,
         "freed_mib": freed, "vram_free_mib": vram_free_mib()})
    return True


MEDIA_TIMEOUT_S = 5


def visual_block():
    path = str(Path.home() / ".agents/scripts/adaptive-inference")
    if path not in _sys.path:
        _sys.path.insert(0, path)
    from visual_activity import allocation_block
    return allocation_block()


def media_config() -> dict:
    """Media engines that also hold models, from the optional registry `media`
    block. Defaults match this host's installed services; `enabled: false` or
    an empty url removes one."""
    defaults = {
        "comfyui": {"url": "http://127.0.0.1:18188", "enabled": True},
        "maestro": {"url": "http://127.0.0.1:7860", "enabled": True},
    }
    try:
        configured = json.loads(REGISTRY.read_text()).get("media") or {}
    except (OSError, ValueError):
        configured = {}
    result = {}
    for name, default in defaults.items():
        entry = {**default, **(configured.get(name) or {})}
        if entry.get("enabled", True) and entry.get("url"):
            result[name] = str(entry["url"]).rstrip("/")
    return result


def verified_media_urls() -> dict[str, str] | None:
    """Controller-verified engine URLs, or None when the controller is unread.

    The registry `media` block can name any host/port. A release request is
    only sent to a URL the visual controller itself reports for that engine,
    so a stale or mistyped registry entry can never be treated as the engine.
    """
    control = str(Path.home() / ".local/bin/visual-ai-control")
    try:
        payload = json.loads(subprocess.run(
            [control, "--json", "status"], capture_output=True, text=True,
            timeout=6, check=True).stdout)
        engines = payload["engines"]
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, TypeError):
        return None
    urls = {}
    for key, name in (("comfy", "comfyui"), ("maestro", "maestro")):
        info = engines.get(key) or {}
        url = info.get("url")
        if isinstance(url, str) and url.strip():
            urls[name] = url.rstrip("/")
    return urls


def media_request(url: str, payload: dict | None = None,
                  timeout: int = MEDIA_TIMEOUT_S) -> tuple[int | None, dict]:
    """Loopback JSON call. Returns (status, body); (None, error) if unreachable."""
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"})
    try:
        with OPENER.open(request, timeout=timeout) as response:
            status = response.status
            raw = response.read()
        return status, (json.loads(raw) if raw else {})
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read() or b"{}")
        except ValueError:
            body = {}
        return exc.code, body
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return None, {"error": str(exc)}


def unload_comfy(base: str) -> tuple[str, str]:
    """Unload ComfyUI model weights + CUDA cache without stopping the server."""
    status, queue = media_request(f"{base}/queue")
    if status is None:
        return "skipped", f"not reachable ({queue.get('error', 'no answer')})"
    if status != 200 or not isinstance(queue, dict):
        return "failed", f"/queue returned {status}"
    if not all(isinstance(queue.get(k), list) for k in ("queue_running", "queue_pending")):
        return "failed", "Cannot verify ComfyUI queue; left untouched"
    running = len(queue["queue_running"])
    pending = len(queue["queue_pending"])
    if running or pending:
        return "busy", f"{running} running, {pending} pending - left untouched"
    status, body = media_request(
        f"{base}/free", {"unload_models": True, "free_memory": True}, timeout=10)
    if status != 200:
        return "failed", f"/free returned {status}"
    # Stock ComfyUI applies /free only after the queue worker completes an item,
    # so an idle server would ignore it until the next render. One model-free
    # PreviewAny prompt is the queue tick that applies it (no GPU work).
    nudge = {"prompt": {"1": {"class_type": "PreviewAny",
                              "inputs": {"source": "local-model unload"}}},
             "client_id": "local-model-unload"}
    status, body = media_request(f"{base}/prompt", nudge, timeout=10)
    prompt_id = body.get("prompt_id") if isinstance(body, dict) else None
    if status != 200 or not prompt_id:
        return "pending", f"unload requested; nudge not queued ({status})"
    deadline = time.monotonic() + 10
    seen = False
    while time.monotonic() < deadline:
        status, history = media_request(f"{base}/history/{prompt_id}")
        if status == 200 and isinstance(history, dict) and prompt_id in history:
            seen = True
            break
        time.sleep(0.5)
    if not seen:
        return "busy", "unload requested; queue busy, applies when it empties"
    media_request(f"{base}/history", {"delete": [prompt_id]})
    return "freed", "models unloaded, CUDA cache freed"


def unload_maestro(base: str) -> tuple[str, str]:
    """Unload Maestro's own generation/aux/LLM models (it refuses while busy)."""
    status, body = media_request(
        f"{base}/api/v1/system/release-model", {}, timeout=30)
    if status is None:
        return "skipped", f"not reachable ({body.get('error', 'no answer')})"
    if status == 409:
        detail = body.get("detail") if isinstance(body, dict) else ""
        return "busy", f"{detail or 'generation in progress'} - left untouched"
    if status != 200:
        return "failed", f"/system/release-model returned {status}"
    released = body.get("released") if isinstance(body, dict) else []
    return "freed", (", ".join(released) if released
                     else "nothing loaded; CUDA cache emptied")


def cmd_stop_all(regged: dict, confirmed: bool, dry_run: bool) -> int:
    """Free every AI model: registered local-model units plus ComfyUI/Maestro.

    Servers are not killed, and anything actively generating is left untouched
    and reported. Their process-level CUDA contexts stay allocated (~0.9 GiB);
    only the model weights, caches and host RAM come back without a restart.
    """
    active = running(regged)
    # Owner policy 2026-12-05: unload-all covers every model serving on a
    # registered port, including instances started outside the tray (units
    # down, port owned). Those are force-freed after the unit stops.
    occupied = {read_port_state(mid) or int(regged[mid]["port"]) for mid in active}
    external = []
    unverified = set()
    for mid, m in regged.items():
        port = read_port_state(mid) or int(m["port"])
        if mid not in active and port not in occupied and port_open(port):
            if served_model(port) != expected_id(m):
                unverified.add(port)
                continue
            occupied.add(port)
            external.append((mid, port))
    failures = []
    for port in sorted(unverified - occupied):
        print(f"Skipped port {port}: listener does not identify as a registered model")
        failures.append(f"port {port}")
    media = media_config()
    if not active and not external and not media:
        print("no model is running and no media engine is configured")
        return int(bool(failures))
    if not confirmed and not dry_run:
        print(
            "refusing: this unloads every local AI model"
            + (f" ({', '.join(active)})" if active else "")
            + (f" (external: {', '.join(mid for mid, _ in external)})" if external else "")
            + (" plus ComfyUI/Maestro models" if media else "")
            + ". Repeat with --yes once the owner agrees."
        )
        log({"action": "stop_all", "ok": False, "error": "not confirmed",
             "models": active, "external": external, "media": list(media)})
        return 1
    before_free, before_ram = vram_free_mib(), ram_available_mib()
    for model_id in active:
        if not stop_and_wait(model_id, regged[model_id], dry_run):
            log({"action": "stop_all", "ok": False, "stopped_before_failure": active,
                 "error": f"{model_id} did not stop"})
            return 1
        if not dry_run:
            clear_port_state(model_id)
    for model_id, port in external:
        if dry_run:
            print(f"would stop verified external server on port {port} ({model_id})")
            continue
        if cmd_stop(regged, model_id, confirmed, dry_run) or port_open(port):
            failures.append(model_id)
            print(f"Not cleared: {model_id} on port {port}")
    results = {}
    verified = verified_media_urls() if media else {}
    for name, url in media.items():
        if verified is None or verified.get(name) != url:
            print(f"{name}: cannot verify configured endpoint; left alone")
            failures.append(name)
            continue
        if dry_run:
            print(f"would free {name} at {url}")
            continue
        print(f"freeing {name} at {url} ...")
        action = unload_comfy if name == "comfyui" else unload_maestro
        state, detail = action(url)
        results[name] = {"result": state, "detail": detail}
        print(f"  {name}: {detail}")
        if state not in {"freed","skipped"}:
            failures.append(name)
    # An unknown PID may be a live renderer. Never follow a guarded release
    # (including a busy refusal) with an unconditional process kill.
    if not dry_run:
        ram_after = ram_available_mib()
        print(f"GPU free: {before_free} -> {vram_free_mib()} MiB; "
              f"RAM available: {before_ram if before_ram is not None else 'unknown'}"
              f" -> {ram_after if ram_after is not None else 'unknown'} MiB")
    last = last_active()
    if active and last in regged and not dry_run:
        print(f"note: boot restore will start {last} again after a reboot")
    if not dry_run:
        # A multi-resident session ended: the residents list must not claim
        # live residents across the unload-all.
        document = read_active_document()
        if "residents" in document or "primary" in document:
            record_active(document.get("id") or last)
    log({"action": "stop_all", "ok": not failures, "stopped": active,
         "media": results, "dry_run": dry_run,
         "deep_scan_stopped": [],
         "vram_free_mib": vram_free_mib(), "ram_available_mib": ram_available_mib()})
    return 1 if failures else 0


def cmd_stop(regged: dict, model_id: str, confirmed: bool, dry_run: bool) -> int:
    model = regged[model_id]
    state = unit_active_state(model["unit"])
    if state in {"inactive", "failed"}:
        actual_port = read_port_state(model_id) or int(model["port"])
        probe = dict(model, port=actual_port)
        if port_open(actual_port):
            if any((read_port_state(mid) or int(regged[mid]["port"])) == actual_port
                   for mid in running(regged) if mid != model_id):
                print(f"{model_id} is not running; another resident owns port {actual_port}.")
                return 0
            if not confirmed or served_model(actual_port) != expected_id(model):
                print(f"Cannot confirm external stop for {model_id}; port {actual_port} left alone.")
                return 1
            print(f"Stopping verified external {model_id} on port {actual_port}")
            freed = force_free_model(probe, dry_run)
            log({"action": "stop", "model": model_id, "ok": freed,
                 "external_instance": True})
            return 0 if freed else 1
        print(f"{model_id} is not running")
        return 0
    if state not in {"active", "activating", "reloading"}:
        print(f"refusing: cannot tell whether {model_id} is running (systemd says {state})")
        return 1
    if not confirmed and not dry_run:
        print(
            f"refusing: stopping {model_id} unloads a model. Repeat with --yes once the owner agrees."
        )
        log({"action": "stop", "model": model_id, "ok": False, "error": "not confirmed"})
        return 1
    ok = stop_and_wait(model_id, model, dry_run)
    if ok and not dry_run:
        # Multi-load bookkeeping: exactly this resident leaves; the others
        # keep serving on their own ports. With no residents left the old
        # behavior (stale boot hint, no gateway touch) is preserved.
        clear_port_state(model_id)
        remaining = running(regged)
        if remaining:
            document = read_active_document()
            primary = document.get("primary") or document.get("id")
            if primary not in remaining:
                primary = remaining[0]
            if (document.get("residents") or document.get("primary")
                    or primary != document.get("id") or len(remaining) != 1):
                record_active_multi(primary, remaining)
            sync_result = sync_gateway_multi(regged, remaining, primary=primary)
            if sync_result not in {"synced", "already-current"}:
                print(f"note: gateway synchronization after stop: {sync_result}")
                print("the remaining resident(s) may not be chat-ready "
                      "until the next successful sync")
    return 0 if ok else 1


def freevram_auto_stops(regged: dict, need: int, dry_run: bool
                        ) -> tuple[list[str], int, bool]:
    """Stop allowlisted VRAM holders cheapest-first until free + freed >= need.

    Honors the session guards (hex only when idle, sunshine only without an
    active Moonlight session) and only ever runs `systemctl --user stop` on a
    FREEVRAM_UNITS unit — no pid is ever signaled, nothing is restarted here.
    Returns (stopped names, projected free MiB, shortfall covered).
    """
    free = vram_free_mib()
    if free is None:
        print("refusing: cannot read free VRAM from nvidia-smi")
        return [], 0, False
    candidates = sorted(
        (h for h in foreign_gpu_holders(regged) if h["stoppable"] and h["guard"] is None),
        key=lambda h: h["mib"])
    stopped: list[str] = []
    for holder in candidates:
        if free >= need:
            break
        unit = holder["unit"]
        detail = f"({holder['name']}, pid {holder['pid']}, {holder['mib']} MiB)"
        if dry_run:
            print(f"would stop {unit} {detail}")
        else:
            result = systemctl("stop", unit)
            if result.returncode != 0:
                why = (result.stderr.strip() or result.stdout.strip()
                       or f"see journalctl --user -u {unit}")
                print(f"note: could not stop {unit}: {why}")
                continue
            print(f"stopped {unit} {detail}")
        stopped.append(holder["name"])
        free += holder["mib"]
    if stopped:
        print(f"projected free VRAM after stopping {', '.join(stopped)}: {free} MiB")
    return stopped, free, free >= need


def freevram_list(regged: dict, as_json: bool) -> int:
    holders = foreign_gpu_holders(regged)
    if as_json:
        # Pinned cross-worker contract (tray-state inlines this array).
        # parkable/app are additive fields for the one-click Free & load path.
        print(json.dumps({"holders": [
            {"name": h["name"], "pid": h["pid"], "mib": h["mib"],
             "unit": h["unit"], "stoppable": h["stoppable"],
             "guard": h["guard"],
             "parkable": bool(h.get("park") or h.get("media")),
             "app": h.get("park") or h.get("media")} for h in holders]}))
        return 0
    if not holders:
        print("no foreign VRAM holders")
        return 0
    for h in holders:
        if h["stoppable"]:
            if h["guard"] == "moonlight-active":
                suffix = "  guard: moonlight-active (blocked while a Moonlight session is live)"
            elif h["guard"]:
                suffix = f"  guard: {h['guard']} (blocked; --force overrides on stop)"
            else:
                suffix = "  guard: none"
        elif h.get("park"):
            suffix = "  parkable: yes (Free & load closes and reopens it automatically)"
        elif h.get("media"):
            suffix = "  parkable: yes (Free & load releases idle weights; server stays open)"
        else:
            suffix = "  (not an approved parkable app; close it yourself)"
        print(f"{h['name']}  pid {h['pid']}  {h['mib']} MiB"
              f"  stoppable: {'yes' if h['stoppable'] else 'no'}{suffix}")
    return 0


def freevram_check(regged: dict, model_id: str, as_json: bool) -> int:
    """`freevram check <id>`: would this model fit, and can the allowlisted
    desktop holders cover the gap? Read-only, no service is touched.

    Same math as cmd_switch's fit gate (memory_problem + the outgoing
    reclaim credit — no second formula): needed = vram_mib +
    VRAM_RESERVE_MIB; projected free = current free + the measured
    reclaimable of the models a switch would unload; shortfall =
    max(0, needed - projected). `covers` counts only unguarded holders,
    because --free-vram stops exactly those, plus any gap within
    SWITCH_TOLERANCE_MIB (cmd_switch attempts the load with rollback).
    An unknown GPU/RAM sample is reported as unknown (exit 1), never zero.
    """
    model = regged[model_id]
    needed = int(model["vram_mib"]) + VRAM_RESERVE_MIB
    # Fail closed like cmd_switch: with any unit state unknown, the unload
    # credit would be a guess, so no honest answer exists.
    states = {mid: unit_active_state(m["unit"]) for mid, m in regged.items()}
    if any(state not in {"active", "activating", "reloading", "inactive", "failed"}
           for state in states.values()):
        print(f"cannot check {model_id}: systemd ownership is unknown or "
              "transitioning; nothing was probed")
        return 1
    free = vram_free_mib()
    if free is None:
        print(f"cannot check {model_id}: cannot read free VRAM from nvidia-smi")
        return 1
    running_others = other_running(regged, model_id)
    reclaimable = observed_reclaimable_mib(regged, running_others) \
        if running_others else 0
    ram_credit = observed_reclaimable_ram_mib(regged, running_others) \
        if running_others else 0
    available = ram_available_mib()
    # Any unknown sample is reported as unknown, never as zero: a fake zero
    # would invent a shortfall, and a fake credit would promise memory that
    # was never measured.
    unknown = [label for label, value in (
        ("outgoing GPU allocation", reclaimable),
        ("outgoing RAM", ram_credit),
        ("available RAM", available),
    ) if value is None]
    if unknown:
        print(f"cannot check {model_id}: unknown {' and '.join(unknown)}; "
              "no honest fit answer exists")
        return 1
    projected = free + (reclaimable or 0)
    shortfall = max(0, needed - projected)
    ram_needed = int(model["ram_mib"]) + RAM_RESERVE_MIB
    ram_projected = available + (ram_credit or 0)
    candidates = park_options(regged)
    coverable = [{"name": row["name"], "mib": row["mib"],
                  "guard": row["guard"], "kind": row["kind"],
                  "app": row["app"],
                  "measured": bool(row.get(
                      "measured", int(row.get("mib") or 0) > 0))}
                 for row in candidates]
    freeable = sum(row["mib"] for row in candidates
                   if row["guard"] is None)
    # A gap inside the switch tolerance is estimate noise: cmd_switch will
    # unload and try the load anyway, restoring the old model on failure.
    covers = shortfall <= SWITCH_TOLERANCE_MIB or freeable >= shortfall
    reservations = read_reservations()
    _, held_ram = reserved_totals(active_reservations(reservations[0]))
    ram_needed += held_ram
    starting = states[model_id] in {"inactive", "failed"}
    ram_gap = max(0, ram_needed - ram_projected) if starting else 0
    block = (visual_block() or budget_block(model, projected, ram_projected, reservations=reservations)
             if starting else None)
    if as_json:
        print(json.dumps({
            "model": model_id, "needed": needed, "free_projected": projected,
            "shortfall": shortfall, "tolerance": SWITCH_TOLERANCE_MIB,
            "ram_needed": ram_needed, "ram_projected": ram_projected,
            "ram_shortfall": ram_gap, "ram_block": block if ram_gap else None,
            "budget_block": block,
            "coverable": coverable, "covers": covers,
            "running_others": running_others}))
        return 0
    label = model.get("label", model_id)
    others_text = (f" after unloading {', '.join(running_others)}"
                   if running_others else "")
    print(f"{label}: needs ~{needed} MiB VRAM (includes {VRAM_RESERVE_MIB} reserve); "
          f"projected free{others_text}: {projected} MiB")
    if block:
        print(block)
        return 0
    if covers:
        if shortfall > SWITCH_TOLERANCE_MIB:
            names = ", ".join(
                f"{h['name']} ({h['mib']} MiB)" if h["mib"] > 0
                else f"{h['name']} (unmeasured)"
                for h in candidates if h["guard"] is None)
            print(f"parking {names} will cover it — Free & load does this automatically")
        elif shortfall > 0:
            print(f"{shortfall} MiB short is within the {SWITCH_TOLERANCE_MIB} MiB "
                  "switch tolerance — the engine will be the judge; the old model "
                  "is restored if the load fails")
        else:
            print("fits as-is")
    else:
        blocked = [h["name"] for h in candidates if h["guard"]]
        blocked_text = f" (busy now: {', '.join(blocked)})" if blocked else ""
        report_only = [h["name"] for h in foreign_gpu_holders(regged)
                       if not h["stoppable"]]
        close_text = (f"close {', '.join(report_only[:3])}" if report_only
                      else "free more VRAM another way")
        print(f"cannot fit even after parking every allowed app "
              f"({shortfall} MiB short{blocked_text}) — lower the model's "
              f"context or {close_text}")
    return 0


def cmd_freevram(regged: dict, args: list[str], confirmed: bool, dry_run: bool) -> int:
    """`freevram` verb: report or free VRAM held by allowlisted desktop units.

    Only FREEVRAM_UNITS (sunshine, hex) are ever stopped, via
    `systemctl --user stop` of the unit itself — never by signaling pids.
    Everything else is report-only.
    """
    sub = args.pop(0) if args else ""
    need = None
    force = False
    as_json = False
    rest: list[str] = []
    pending_need = False
    for arg in args:
        if pending_need:
            try:
                need = int(arg)
            except ValueError:
                print(f"invalid --need value: {arg}")
                return 2
            pending_need = False
        elif arg == "--need":
            pending_need = True
        elif arg == "--force":
            force = True
        elif arg == "--json":
            as_json = True
        else:
            rest.append(arg)
    if pending_need:
        print(usage())
        return 2
    if sub == "check":
        if len(rest) != 1 or force or need is not None:
            print(usage())
            return 2
        if rest[0] not in regged:
            print(f"unknown model id: {rest[0]}")
            return 1
        return freevram_check(regged, rest[0], as_json)
    if sub == "list":
        if rest or (need is not None) or force:
            print(usage())
            return 2
        return freevram_list(regged, as_json)
    if sub == "start":
        if len(rest) != 1 or rest[0] not in FREEVRAM_UNITS or force or as_json:
            print(f"freevram start only knows: {', '.join(sorted(FREEVRAM_UNITS))}")
            return 2
        name, unit = rest[0], FREEVRAM_UNITS[rest[0]]["unit"]
        if dry_run:
            print(f"would start {unit}")
            return 0
        result = systemctl("start", unit)
        if result.returncode != 0:
            print(f"start failed: {result.stderr.strip() or 'see journalctl --user -u ' + unit}")
            log({"action": "freevram", "verb": "start", "name": name, "ok": False})
            return 1
        print(f"started {unit}")
        log({"action": "freevram", "verb": "start", "name": name, "unit": unit, "ok": True})
        return 0
    if sub == "stop":
        if len(rest) != 1 or as_json:
            print(usage())
            return 2
        target = rest[0]
        if target in FREEVRAM_UNITS:
            name = target
        elif target.isdigit():
            pid = int(target)
            name = next((h["name"] for h in foreign_gpu_holders(regged)
                         if h["pid"] == pid and h["stoppable"]), None)
        else:
            name = None
        if not name:
            print(f"refusing: {target!r} is not an allowlisted freevram unit "
                  f"({', '.join(sorted(FREEVRAM_UNITS))}); processes outside the "
                  "allowlist are never stopped by freevram")
            return 1
        unit = FREEVRAM_UNITS[name]["unit"]
        if not confirmed and not dry_run:
            print(f"refusing: stopping {name} ({unit}) frees its VRAM. "
                  "Repeat with --yes once the owner agrees.")
            log({"action": "freevram", "verb": "stop", "name": name,
                 "ok": False, "error": "not confirmed"})
            return 1
        state = unit_active_state(unit)
        if state in {"inactive", "failed"}:
            print(f"{name} ({unit}) is not running")
            return 0
        if state not in {"active", "activating", "reloading"}:
            print(f"refusing: cannot tell whether {unit} is running (systemd says {state})")
            return 1
        guard = freevram_guard(name)
        if guard == "moonlight-active":
            # A live remote session is someone else's session; --force does
            # not override this one.
            print("refusing: sunshine has an active Moonlight session; not stopping")
            log({"action": "freevram", "verb": "stop", "name": name,
                 "ok": False, "error": guard})
            return 1
        if guard == "meeting-active" and not force:
            print("refusing: hex is not idle (capture running or a meeting is on); "
                  "not stopping")
            log({"action": "freevram", "verb": "stop", "name": name,
                 "ok": False, "error": guard})
            return 1
        if guard and force:
            print(f"warning: --force overrides guard {guard} for {name}")
        freed = next((h["mib"] for h in foreign_gpu_holders(regged)
                      if h["name"] == name), 0)
        if dry_run:
            print(f"would stop {unit} ({name}, {freed} MiB held)")
            return 0
        result = systemctl("stop", unit)
        if result.returncode != 0:
            print(f"stop failed: {result.stderr.strip() or 'see journalctl --user -u ' + unit}")
            log({"action": "freevram", "verb": "stop", "name": name, "ok": False,
                 "error": result.stderr.strip()})
            return 1
        # Re-verify: the unit is down before any freed MiB is claimed.
        state = unit_active_state(unit)
        ok = state in {"inactive", "failed"}
        if ok:
            print(f"stopped {unit} ({name}, {freed} MiB held)")
        else:
            print(f"note: {unit} still reports state {state}; "
                  f"inspect journalctl --user -u {unit}")
        log({"action": "freevram", "verb": "stop", "name": name, "unit": unit,
             "ok": ok, "freed_mib": freed if ok else None})
        return 0 if ok else 1
    if sub == "auto":
        if need is None or rest or as_json:
            print(usage())
            return 2
        if not confirmed and not dry_run:
            candidates = sorted(
                (h for h in foreign_gpu_holders(regged) if h["stoppable"]),
                key=lambda h: h["mib"])
            names = (", ".join(f"{h['name']} ({h['mib']} MiB)"
                               + (f", blocked: {h['guard']}" if h["guard"] else "")
                               for h in candidates)
                     or "nothing stoppable right now")
            print(f"refusing: freevram auto would stop, cheapest first: {names}. "
                  "Repeat with --yes once the owner agrees.")
            log({"action": "freevram", "verb": "auto", "need_mib": need,
                 "ok": False, "error": "not confirmed"})
            return 1
        stopped, free, covered = freevram_auto_stops(regged, need, dry_run)
        log({"action": "freevram", "verb": "auto", "need_mib": need,
             "stopped": stopped, "projected_free_mib": free,
             "covered": covered, "dry_run": dry_run})
        if not covered:
            print(f"could not cover {need} MiB; shortfall remains")
            return 1
        return 0
    print(usage())
    return 2


def switch_released(regged: dict) -> bool:
    """Sample positive unit release and closed ports; not an admission lock."""
    return all(unit_active_state(m["unit"]) in {"inactive", "failed"}
               and not port_open(m["port"]) for m in regged.values())


def release_failed_target(model: dict) -> bool:
    state = unit_active_state(model["unit"])
    if state in {"inactive", "failed"}:
        return not port_open(model["port"])
    if state not in {"active", "activating", "reloading"}:
        return False
    # An open port with unknown/wrong identity is not permission to stop it.
    if served_model(model["port"]) != expected_id(model):
        return False
    return stop_and_wait(model["id"], model, False, strict=True)


def start_with_parking(regged: dict, model_id: str, dry_run: bool,
                       fit: bool = False, confirmed: bool = False) -> int:
    """Start the only model; if VRAM is short, park approved apps first and
    reopen them after the load (success or failure)."""
    model = regged[model_id]
    free_now = vram_free_mib()
    if free_now is None:
        return cmd_start(regged, model_id, dry_run, fit=fit, cleanup_failure=False)
    problem = memory_problem(model)
    if (not problem or "MiB VRAM" not in problem or ram_short(problem)):
        return cmd_start(regged, model_id, dry_run, fit=fit, cleanup_failure=False)
    need_hint = max(0, int(model["vram_mib"]) + VRAM_RESERVE_MIB - free_now)
    if need_hint <= 0:
        return cmd_start(regged, model_id, dry_run, fit=fit, cleanup_failure=False)
    if need_hint <= VRAM_SHORTFALL_TOLERANCE_MIB and not fit:
        # Estimate noise: never close desktop apps for a gap the switch
        # tolerance already accepts; let the engine be the judge.
        print(f"note: projected fit is short by {need_hint} MiB (within "
              f"{VRAM_SHORTFALL_TOLERANCE_MIB} MiB tolerance); "
              "attempting the load without parking apps.")
        return cmd_start(regged, model_id, dry_run, preflight=False)
    if not dry_run and not confirmed:
        print("refusing: --free-vram closes and reopens approved apps; "
              "repeat with --yes once the owner agrees.")
        log({"action": "start", "model": model_id, "ok": False,
             "error": "free-vram not confirmed"})
        return 1
    print(f"--free-vram: making {need_hint} MiB room for {model_id}")
    session = park_for_need(regged, need_hint, dry_run)
    try:
        if not session.covered:
            if fit and not dry_run:
                return cmd_start(regged, model_id, dry_run, fit=True, cleanup_failure=False)
            text = vram_refusal(problem, regged, need_mib=need_hint)
            print(f"refusing: {text}")
            if dry_run:
                return 1
            log({"action": "start", "model": model_id, "ok": False, "error": problem})
            return 1
        if dry_run:
            print(f"would start {model['unit']}")
            return 0
        problem_after = memory_problem(model)
        if problem_after:
            text = vram_refusal(problem_after, regged, need_mib=need_hint)
            print(f"refusing: {text}")
            log({"action": "start", "model": model_id, "ok": False,
                 "error": problem_after})
            return 1
        return cmd_start(regged, model_id, dry_run, fit=fit, cleanup_failure=False)
    finally:
        session.restore()


def cmd_switch(regged: dict, model_id: str, confirmed: bool, dry_run: bool,
               fit: bool = False, free_vram: bool = False,
               replacing: list[str] | None = None) -> int:
    model = regged[model_id]
    if not model.get("enabled"):
        print(f"refusing: {model_id} is disabled ({model.get('notes', 'no reason given')})")
        log({"action": "switch", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    states = {mid: unit_active_state(m["unit"]) for mid, m in regged.items()}
    if any(state not in {"active", "activating", "reloading", "inactive", "failed"}
           for state in states.values()):
        print("refusing: model ownership is unknown or transitioning; nothing was stopped")
        return 1
    if unit_active(model["unit"]):
        return cmd_start(regged, model_id, dry_run, cleanup_failure=False)
    if model.get("backend_auth") == "none":
        print(
            f"warning: {model_id}'s engine has no API key, so while it runs any local "
            "process can call the model port directly and skip the gateway."
        )
    others = other_running(regged, model_id)
    if replacing is not None:
        # Replace selected / run-alone: only the named incumbents are in scope,
        # and an unselected resident must never be stopped or restored.
        others = [other for other in others if other in replacing]
    if not others:
        print(f"no other model is running; starting {model_id} without unloading anything")
        rc = (start_with_parking(regged, model_id, dry_run, fit=fit, confirmed=confirmed)
              if free_vram else
              cmd_start(regged, model_id, dry_run, fit=fit, cleanup_failure=False))
        if rc != 0 and not dry_run:
            released = release_failed_target(model)
            if not released:
                print("cleanup refused: failed destination is busy, unknown, or not released; "
                      "inspect `local-model status`")
            log({"action": "switch", "model": model_id, "ok": False,
                 "error": "start failed without incumbent", "released": released})
        return rc
    # Replace-all semantics with N residents: every running resident is
    # stopped. Only a port owned by an *inactive* registry unit that no
    # resident explains (foreign listener) is ambiguous.
    resident_ports = set()
    for other in others:
        resident_ports.add(int(regged[other]["port"]))
        state_port = read_port_state(other)
        if state_port is not None:
            resident_ports.add(state_port)
    if any(port_open(m["port"]) and states[mid] in {"inactive", "failed"}
           and m["port"] not in resident_ports for mid, m in regged.items()):
        print("refusing: ambiguous incumbent or foreign listener; nothing was stopped")
        return 1
    if not confirmed and not dry_run:
        print(
            f"refusing: switching to {model_id} unloads {', '.join(others)}. "
            "Repeat with --yes once the owner agrees."
        )
        log({"action": "switch", "model": model_id, "ok": False, "error": "not confirmed"})
        return 1
    # Joint feasibility *before* release: VRAM and RAM gaps are computed
    # independently against measured reclaim credit. An unknown sample means
    # no promise, so the switch refuses instead of guessing.
    reclaimable = observed_reclaimable_mib(regged, others)
    if reclaimable is None:
        print("refusing before unloading anything: cannot verify outgoing GPU "
              "allocations. No model was stopped.")
        return 1
    ram_reclaimable = observed_reclaimable_ram_mib(regged, others)
    if ram_reclaimable is None:
        print("refusing before unloading anything: cannot verify outgoing RAM "
              "usage. No model was stopped.")
        return 1
    problem = memory_problem(model, extra_free_mib=reclaimable,
                             extra_ram_mib=ram_reclaimable)
    retry = False
    # Everything --free-vram parked for this switch (approved desktop apps,
    # units, media weights); restored finally-style after a successful load
    # AND on every failure/abort path that follows.
    park_sessions: list[ParkSession] = []

    def restore_parked_apps() -> None:
        """Best-effort reopen/restart of everything this switch parked."""
        for session in park_sessions:
            session.restore()

    if problem:
        if ram_short(problem):
            # Both gaps can be short at once. RAM cannot be repaired by
            # unloading a model's VRAM or by --fit, so refuse before release.
            print(f"refusing before unloading anything: {problem}")
            if "MiB VRAM" in problem:
                print("  System RAM is the binding constraint: free RAM first. "
                      "Unloading VRAM alone won't help.")
            log({"action": "switch", "model": model_id, "ok": False,
                 "error": problem})
            return 1
        if "MiB VRAM" in problem:
            free_now = vram_free_mib()
            if free_now is None:
                print("refusing before unloading anything: free VRAM became "
                      "unreadable; no model was stopped.")
                return 1
            projected = free_now + reclaimable
            target = model["vram_mib"] + VRAM_RESERVE_MIB
            need_hint = max(0, target - projected)
            plan = plan_fit(model, projected, ram_reclaimable) if fit else None
            if plan:
                retry = True
                print(
                    f"note: not enough VRAM; --fit will run {plan['ngl']} of "
                    f"{plan['current']} layers on GPU (~{plan['moved_mib']} MiB on CPU)."
                )
            else:
                # --free-vram: the owner pre-approved parking approved apps,
                # guarded desktop units and idle media weights before anything
                # is unloaded (or refused).
                if (free_vram
                        and need_hint > VRAM_SHORTFALL_TOLERANCE_MIB):
                    print(f"--free-vram: making {need_hint} MiB room by "
                          "parking approved apps and units")
                    park_session = park_for_need(regged, need_hint, dry_run)
                    if park_session.covered:
                        retry = True
                        if not dry_run:
                            park_sessions.append(park_session)
                if (not retry and VRAM_SHORTFALL_RETRY
                        and projected + VRAM_SHORTFALL_TOLERANCE_MIB >= target):
                    retry = True
                    print(
                        f"note: projected fit is short ({problem.split(' but ')[-1].rstrip('.')}). "
                        "Unloading first anyway: the load is attempted and the previous "
                        "model is restored automatically if it does not fit."
                    )
                if not retry:
                    if (not fit and not dry_run and sys.stdin.isatty()):
                        candidate = plan_fit(model, projected, ram_reclaimable)
                        if candidate:
                            print(f"not enough VRAM: "
                                  f"{vram_refusal(problem, regged, need_mib=need_hint)}")
                            answer = input(
                                f"Unload {', '.join(others)} and fit by moving "
                                f"~{candidate['moved_mib']} MiB to RAM "
                                f"({candidate['ngl']} of {candidate['current']} layers on GPU)? "
                                "[y/N] ")
                            if answer.strip().lower() in {"y", "yes"}:
                                fit = True
                                plan = candidate
                                retry = True
                                print(
                                    f"note: --fit will run {plan['ngl']} of "
                                    f"{plan['current']} layers on GPU "
                                    f"(~{plan['moved_mib']} MiB on CPU)."
                                )
                    if not retry:
                        text = vram_refusal(problem, regged, need_mib=need_hint)
                        print(f"refusing before unloading anything: {text}")
                        if plan_fit(model, projected, ram_reclaimable):
                            print("  Or retry with --fit to put some GPU layers on CPU.")
                        log({"action": "switch", "model": model_id, "ok": False,
                             "error": problem})
                        return 1
        else:
            text = vram_refusal(problem, regged)
            print(f"refusing before unloading anything: {text}")
            log({"action": "switch", "model": model_id, "ok": False, "error": problem})
            return 1
    if dry_run:
        for other in others:
            print(f"would stop {regged[other]['unit']}")
        print(f"would start {model['unit']}")
        return 0
    for other in others:
        if not stop_and_wait(other, regged[other], dry_run, strict=True):
            restore_parked_apps()
            return 1

    def restore() -> None:
        if not switch_released(regged):
            print("rollback refused: release is unverified; inspect `local-model status`")
            log({"action": "switch", "model": model_id, "ok": False,
                 "error": "rollback refused: release unverified"})
            return
        print(f"restoring previous model(s): {', '.join(others)} ...")
        # Use the incumbents' original registry entries/ports (their port
        # state files still describe added residents) and their engine,
        # without target fit, without re-checking the one-at-a-time rule
        # (they coexisted before) and without per-model gateway syncs; one
        # multi sync follows the restores.
        ok = all(cmd_start(regged, other, False, preflight=False,
                           cleanup_failure=False, remember=False,
                           coexist=True, sync=False) == 0
                 for other in others)
        if ok:
            sync_result = sync_gateway_multi(regged, others, primary=others[0])
            ok = sync_result in {"synced", "already-current"}
            if not ok:
                print(f"note: gateway synchronization after restore: {sync_result}")
        if ok:
            print("switch failed; the previous model is running again")
        else:
            print("switch failed AND the restore did not verify; "
                  "inspect `local-model status` now")
        log({"action": "switch", "model": model_id, "ok": False,
             "error": "destination failed; rollback attempted", "restored": ok})

    if not switch_released(regged):
        print("aborting after unload: release is unverified; no model will be started")
        restore_parked_apps()
        return 1
    free_after, ram_after = stable_samples()
    problem = memory_problem(model, samples=(free_after, ram_after))
    if problem:
        if ram_short(problem):
            # The release did not produce enough system RAM; a load attempt
            # would only OOM. Restore what this switch stopped.
            print(f"aborting after unload: {problem}. Restoring the previous model.")
            log({"action": "switch", "model": model_id, "ok": False, "error": problem})
            restore()
            restore_parked_apps()
            return 1
        need_hint = max(0, model["vram_mib"] + VRAM_RESERVE_MIB
                        - (free_after or 0))
        text = vram_refusal(problem, regged, need_mib=need_hint)
        if not (retry and "MiB VRAM" in problem):
            print(f"aborting after unload: {text}. Restoring the previous model.")
            log({"action": "switch", "model": model_id, "ok": False, "error": problem})
            restore()
            restore_parked_apps()
            return 1
        if fit:
            print(f"note: after unload {text.splitlines()[0]}; fitting with CPU layers.")
        else:
            print(f"note: after unload {text.splitlines()[0]}; attempting the load anyway.")
            holders = foreign_gpu_usage(regged)
            if holders:
                print(f"  VRAM held outside managed models: {holders}")
                print("  That is the shortfall: close those processes to make this load fit.")
                if need_hint > 0:
                    print("  One click: choose the model in the tray and press Load — "
                          "approved apps close, the model loads, then the apps reopen.")
                    print("  Self-service: local-model switch <id> --yes --free-vram"
                          "   (or: local-model freevram list)")
    rc = cmd_start(regged, model_id, dry_run,
                   preflight=not retry or fit, fit=fit,
                   cleanup_failure=False, remember=False)
    if rc != 0:
        if release_failed_target(model):
            restore()
        else:
            print("rollback refused: failed destination is busy, unknown, or not released; "
                  "inspect `local-model status`")
            log({"action": "switch", "model": model_id, "ok": False,
                 "error": "failed destination release unverified"})
        restore_parked_apps()
        return 1
    record_active(model_id)
    survivors = [mid for mid in running(regged) if mid != model_id]
    if survivors:
        # replace selected: an unselected resident keeps serving and must stay
        # in active.json so boot restore and stop-all see the whole session.
        record_active_multi(model_id, running(regged))
    # The added residents stopped with the switch; their dynamic ports are
    # no longer resident (cleared only on success so a rollback can re-start
    # them on their own ports).
    for other in others:
        clear_port_state(other)
    parked = [label for session in park_sessions for label in session.parked_labels]
    log({"action": "switch", "model": model_id, "ok": True, "stopped": others,
         "parked": parked})
    restore_parked_apps()
    return rc


def _stop_named_incumbents(regged: dict, model_id: str, targets: list[str],
                           confirmed: bool, dry_run: bool, action: str) -> int:
    """Stop named incumbents while the already-resident target keeps serving.

    `replace --from` and `run-alone` can be asked for a target that is already
    resident; switch would only report "already running" and leave the other
    model loaded. Only the named units are touched, with the same explicit
    --yes as any other unload.
    """
    if not confirmed and not dry_run:
        print(f"refusing: stopping {', '.join(targets)} needs --yes once the "
              "owner agrees.")
        log({"action": action, "model": model_id, "ok": False,
             "error": "not confirmed"})
        return 1
    if dry_run:
        for other in targets:
            print(f"would stop {regged[other]['unit']}")
        return 0
    for other in targets:
        if not stop_and_wait(other, regged[other], dry_run, strict=True):
            log({"action": action, "model": model_id, "ok": False,
                 "error": f"{other} did not stop"})
            return 1
        clear_port_state(other)
    residents = running(regged)
    if not residents:
        residents = [model_id]
        record_active(model_id)
    else:
        record_active_multi(model_id, residents)
        record_last_used(model_id)
    sync_result = sync_gateway_multi(regged, residents, primary=model_id)
    if sync_result not in {"synced", "already-current"}:
        print(f"note: gateway synchronization: {sync_result}")
        log({"action": action, "model": model_id, "ok": False,
             "error": f"gateway {sync_result}"})
        return 1
    log({"action": action, "model": model_id, "ok": True, "stopped": targets})
    return 0


def cmd_replace(regged: dict, model_id: str, source: str | None,
                confirmed: bool, dry_run: bool, fit: bool = False,
                free_vram: bool = False) -> int:
    """Replace one selected resident with the target; other residents stay.

    The fit gate is computed before anything is released and credits only the
    selected incumbent's measured VRAM/RAM. With a single incumbent, replace
    is a switch. With several, --from names the one to replace.
    """
    model = regged[model_id]
    if not model.get("enabled"):
        print(f"refusing: {model_id} is disabled ({model.get('notes', 'no reason given')})")
        log({"action": "replace", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    others = other_running(regged, model_id)
    if source:
        if source == model_id:
            print("replace: --from must name a different, resident model")
            return 2
        if source not in regged:
            print(f"replace: unknown model id {source}")
            return 2
        if source not in others:
            print(f"replace: {source} is not resident; nothing to replace. "
                  f"Use `local-model start {model_id}` instead.")
            return 1
        targets = [source]
    else:
        if not others:
            print(f"no other model is running; starting {model_id} alone")
            return (start_with_parking(regged, model_id, dry_run, fit=fit, confirmed=confirmed)
                    if free_vram else cmd_start(regged, model_id, dry_run, fit=fit))
        if len(others) > 1:
            print("replace: more than one incumbent is resident; name the one to "
                  "replace with --from <id> (run-alone stops them all):")
            for other in others:
                print(f"  --from {other}")
            return 2
        targets = others
    if unit_active(model["unit"]):
        return _stop_named_incumbents(regged, model_id, targets, confirmed,
                                     dry_run, "replace")
    return cmd_switch(regged, model_id, confirmed, dry_run, fit=fit,
                      free_vram=free_vram, replacing=targets)


def cmd_run_alone(regged: dict, model_id: str, confirmed: bool, dry_run: bool,
                  fit: bool = False, free_vram: bool = False) -> int:
    """Keep only the target resident: stop every other resident, never it."""
    model = regged[model_id]
    if not model.get("enabled"):
        print(f"refusing: {model_id} is disabled ({model.get('notes', 'no reason given')})")
        log({"action": "run-alone", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    others = other_running(regged, model_id)
    if unit_active(model["unit"]):
        if not others:
            ok, why = wait_until_serving(model)
            print(f"{model_id} is already the only resident" if ok
                  else f"{model_id} is resident but not ready: {why}")
            return 0 if ok else 1
        return _stop_named_incumbents(regged, model_id, others, confirmed,
                                     dry_run, "run-alone")
    if not others:
        print(f"no other model is running; starting {model_id} alone")
        return (start_with_parking(regged, model_id, dry_run, fit=fit, confirmed=confirmed)
                if free_vram else cmd_start(regged, model_id, dry_run, fit=fit))
    return cmd_switch(regged, model_id, confirmed, dry_run, fit=fit,
                      free_vram=free_vram)


def cmd_boot_restore(regged: dict, dry_run: bool) -> int:
    """Boot path: start the last model the owner ran (never stops anything).

    Replaces the old boot autostart of llama-gemma.service so exactly one
    lifecycle owner decides what is resident after a reboot. Multi-load:
    boot policy is a single resident — only the primary is restored, added
    residents are logged as not restored, and stale secondary-port state
    files are deleted before anything starts.
    """
    document = read_active_document()
    not_restored = [r for r in (document.get("residents") or [])
                    if r != document.get("id") and r != document.get("primary")]
    if not dry_run:
        cleared = 0
        if PORTS_DIR.is_dir():
            for path in PORTS_DIR.glob("*.json"):
                try:
                    path.unlink()
                    cleared += 1
                except OSError:
                    pass
        if cleared:
            log({"action": "boot_restore", "ok": True, "cleared_port_state": cleared})
        for mid in not_restored:
            log({"action": "boot_restore", "model": mid, "ok": False,
                 "error": "added resident not restored at boot (primary only)"})
        if "residents" in document or "primary" in document:
            record_active(document.get("id") or last_active())
    model_id = last_active()
    if model_id not in regged:
        print(f"last active model {model_id} is unknown; not starting anything")
        log({"action": "boot_restore", "model": model_id, "ok": False, "error": "unknown id"})
        return 1
    if not regged[model_id].get("enabled"):
        print(f"last active model {model_id} is disabled; not starting anything")
        log({"action": "boot_restore", "model": model_id, "ok": False, "error": "disabled"})
        return 1
    if unit_active(regged[model_id]["unit"]):
        return cmd_start(regged, model_id, dry_run)
    print(f"boot restore: starting last active model {model_id}")
    return cmd_start(regged, model_id, dry_run)


def usage() -> str:
    return (
        "usage: local-model <command>\n\n"
        "  list                          show registry entries and state\n"
        "  status                        show what is running, GPU/RAM, gateway\n"
        "  memory --json                on-demand private RAM and GPU process breakdown\n"
        "  capacity [--json]             read-only snapshot: GPU/RAM, residents,\n"
        "                                external holders, reasons (no lock)\n"
        "  admission status [--json]     live local-admit gate state (read-only)\n"
        "  admission pause [--reason TEXT] [--yes] | resume [--yes]\n"
        "                                close / reopen the gate (needs --yes)\n"
        "  external list [--json]        detect Bottles/Maestro/ComfyUI/Haru/Hex/\n"
        "                                Sunshine (read-only; never stops anything)\n"
        "  disable --safe [--yes] [--dry-run]\n"
        "                                pause gate, unload co-resident team, release\n"
        "                                reservations (external apps untouched)\n"
        "  team list                     show team presets, members, phase plan,\n"
        "                                pending/provisional status\n"
        "  team status                   desired team/phase, actual residents, readiness,\n"
        "                                next phase (read-only)\n"
        "  team load <team> [--phase brain|pool] [--yes] [--dry-run]\n"
        "                                replace the resident with the phase model; brain\n"
        "                                and pool are never resident together\n"
        "  team up <team> [--yes] [--dry-run]\n"
        "                                load a co-resident team in one batch\n"
        "  team down <team> [--yes] [--dry-run]\n"
        "                                stop the co-resident team's residents\n"
        "  reserve list [--json]         manual external reservations (read-only)\n"
        "  reserve add --vram N --ram N --minutes N --reason TEXT [--owner NAME]\n"
        "                                subtract from capacity before admission\n"
        "  reserve remove <id> --yes     release a reservation\n"
        "  switch <id> --context=N       use a smaller context preset for this launch only\n"
        "  start <id> [--dry-run] [--fit] start a model when nothing else is running\n"
        "  add <id> [--dry-run] [--fit]  load a model alongside the resident if it fits\n"
        "  stop <id> --yes [--dry-run]   unload a model (needs explicit --yes)\n"
        "  stop-all --yes [--dry-run]    unload registered models and idle ComfyUI/Maestro weights;\n"
        "                                leaves servers and unrelated processes alone\n"
        "  scan [--yes] [--only-pid <pid>] [--dry-run]\n"
        "                                engine-agnostic pass on its own: report every\n"
        "                                VRAM holder and RAM giant; with --yes stop the\n"
        "                                unrecognized VRAM holders (desktop apps and\n"
        "                                registered units are never touched)\n"
        "  switch <id> --yes [--dry-run] [--fit] unload the other model, then start this one\n"
        "  switch <id> --make-room (--yes | --dry-run) recover RAM without lowering the reserve\n"
        "  replace <id> [--from <resident>] --yes [--dry-run] [--fit]\n"
        "                                unload one selected resident (the only one\n"
        "                                when it is alone) and start <id>; leave the\n"
        "                                other residents untouched\n"
        "  run-alone <id> --yes [--dry-run] [--fit]\n"
        "                                unload every other resident; keep only <id>\n"
        "  switch|add <id> --queue        if a visual job or memory blocks it, keep the\n"
        "                                request and retry automatically when free\n"
        "  queue list [--json]           deferred loads and why they are waiting\n"
        "  queue run --yes               retry the oldest deferred load now (timer-driven)\n"
        "  queue clear <id>|--all --yes  cancel deferred loads\n"
        "  --free-vram                   switch|replace|run-alone: make room by\n"
        "                                parking approved apps (Brave, Cursor,\n"
        "                                grokbuild, Paradev), releasing idle ComfyUI/\n"
        "                                Maestro weights and stopping hex/sunshine;\n"
        "                                reopen/restart them after the load\n"
        "  freevram list [--json]        show desktop processes holding VRAM\n"
        "  freevram check <id> [--json]  would this model fit, and can freevram cover the gap\n"
        "  freevram stop <name> --yes    stop an allowlisted holder: sunshine | hex\n"
        "  freevram start <name>         start an allowlisted holder again\n"
        "  freevram auto --need <MiB> --yes\n"
        "                                stop allowlisted holders cheapest-first until the\n"
        "                                shortfall is covered (never restarts)\n"
        "  boot-restore                  start the last active model (boot service)\n"
        "  --fit                         if VRAM is short, run some llama.cpp layers on CPU\n"
        "  --allow-unknown-drain         operator confirms idle when engine cannot report it\n"
    )


def queue_store():
    """Deferred-load tickets; see ~/.agents/scripts/adaptive-inference."""
    path = str(Path.home() / ".agents/scripts/adaptive-inference")
    if path not in _sys.path:
        _sys.path.insert(0, path)
    import queued_jobs
    return queued_jobs


def release_idle_visual_servers() -> list[str]:
    """Stop controller-owned visual servers, but only when idle.

    Their CUDA context survives /free; stopping is the only true release and
    the next render starts them again. Never signals anything the controller
    does not own, never runs with jobs, leases or unknown state.
    """
    control = str(Path.home() / ".local/bin/visual-ai-control")
    stopped = []
    for engine in ("comfy", "maestro"):
        try:
            view = json.loads(subprocess.run(
                [control, "--json", "status"], capture_output=True, text=True,
                timeout=6, check=True).stdout)["engines"][engine]
        except (OSError, subprocess.SubprocessError, KeyError, ValueError):
            continue
        if not (view.get("running") and view.get("ready") and not view.get("busy")
                and not view.get("jobs") and not view.get("sessions")
                and view.get("owned") and not view.get("managed")):
            continue
        try:
            prep = json.loads(subprocess.run(
                [control, "--json", "stop", engine, "--prepare"],
                capture_output=True, text=True, timeout=20, check=True).stdout)
            token = prep.get("token")
            if not token:
                continue
            subprocess.run([control, "stop", engine, "--confirm", token],
                           capture_output=True, text=True, timeout=60, check=True)
            stopped.append(engine)
            print(f"stopped idle {engine} server to free its VRAM")
        except (OSError, subprocess.SubprocessError, ValueError):
            print(f"could not stop idle {engine} server; leaving it alone")
    return stopped


def cmd_queue(regged: dict, args: list[str], confirmed: bool, dry_run: bool) -> int:
    jobs = queue_store()
    sub = args[0] if args else "list"
    rows = jobs.load()
    if sub == "list":
        rows = jobs.expire(rows)
        jobs.save(rows)
        if "--json" in args:
            print(json.dumps({"tickets": rows}, indent=1))
            return 0
        pending = [t for t in rows if t["status"] in {"queued", "running"}]
        if not pending:
            print("no deferred loads")
        for line in jobs.summary(rows):
            print(line)
        return 0
    if sub == "run":
        rows = jobs.expire(rows)
        ticket = jobs.next_ticket(rows)
        if ticket is None:
            jobs.save(rows)
            return 0
        mode, model_id = ticket["mode"], ticket["model"]
        model = regged.get(model_id)
        if model is None or not model.get("enabled"):
            jobs.save(jobs.finish(rows, ticket["id"], False, "model is unknown or disabled"))
            print(f"queued {model_id}: model is unknown or disabled")
            return 1
        problem = visual_block()
        if problem:
            for row in rows:
                if row["id"] == ticket["id"]:
                    row["note"] = short_reason(problem)
            jobs.save(rows)
            print(f"waiting: {problem}")
            return 4

        def wait(note: str) -> int:
            for row in rows:
                if row["id"] == ticket["id"]:
                    row["note"] = short_reason(note)
            jobs.save(rows)
            print(f"waiting: {note}")
            return 4

        # Joint pre-release check: a visual engine is only released when the
        # switch itself has been measured and is still short. Unknown samples
        # are never treated as zero, and RAM cannot be fixed by freeing VRAM.
        free = vram_free_mib()
        available = ram_available_mib()
        if free is None or available is None:
            return wait("GPU or RAM sample is unknown; no visual model was released")
        if mode == "switch":
            outgoing = other_running(regged, model_id)
            gpu_credit = (observed_reclaimable_mib(regged, outgoing)
                          if outgoing else 0)
            ram_credit = (observed_reclaimable_ram_mib(regged, outgoing)
                          if outgoing else 0)
            if gpu_credit is None or ram_credit is None:
                return wait("cannot verify the outgoing model's memory yet")
            problem = memory_problem(model, extra_free_mib=gpu_credit,
                                     extra_ram_mib=ram_credit,
                                     samples=(free, available))
            # The engine is only released for a VRAM gap the switch cannot
            # already cover itself; reservations and RAM are hard blockers.
            release_allowed = bool(problem) and not ram_short(problem) \
                and "reserved for other work" not in problem
            need = int(model.get("vram_mib") or 0) + VRAM_RESERVE_MIB
            target_free = max(0, need - gpu_credit)
        else:
            problem = add_fit_problem(model, running(regged))
            release_allowed = bool(problem) and not ram_short(problem) \
                and "reserved for other work" not in problem
            target_free = (peak_vram_mib(model)
                           + max(VRAM_RESERVE_MIB, ADD_VRAM_HEADROOM_MIB))
        if problem and not release_allowed:
            # Still short, but releasing a visual engine cannot repair this.
            # Fall through to the normal attempt so the refusal is explicit.
            print("not releasing visual models: " + short_reason(problem))
        if release_allowed:
            # An idle visual engine may still hold most of the card. Releasing
            # its models is the least disruptive way to make room; it reloads
            # on the next render. Only controller-verified URLs are touched.
            verified = verified_media_urls()
            if verified is None:
                return wait("visual controller status is unverified; "
                            "no visual model was released")
            before = free
            for name, url in media_config().items():
                checked = verified.get(name)
                if checked is None or checked != url:
                    print(f"skipping {name}: configured {url} is not the "
                          f"controller-verified {checked or 'url'}; "
                          "no release attempted")
                    continue
                action = unload_comfy if name == "comfyui" else unload_maestro
                state, detail = action(url)
                after = vram_free_mib()
                measured = (after - before
                            if after is not None and before is not None else None)
                if state == "freed" and measured is not None and measured > 0:
                    print(f"released {name}: {detail} (+{measured} MiB measured)")
                else:
                    print(f"{name}: {detail}; release not measured "
                          f"(state {state}, free VRAM {before} -> {after})")
                if after is not None:
                    before = after
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                current = vram_free_mib()
                if current is None:
                    return wait("free VRAM became unreadable after the "
                                "release request")
                if current >= target_free:
                    break
                time.sleep(1)
            current = vram_free_mib()
            if current is not None and current < target_free:
                # An idle engine's CUDA context still pins memory after /free.
                # Stopping the idle server is the only real release; it
                # restarts on the next render via ai-image/ai-video.
                released = release_idle_visual_servers()
                if released:
                    deadline = time.monotonic() + 10
                    while time.monotonic() < deadline:
                        sample = vram_free_mib()
                        if sample is None:
                            return wait("free VRAM became unreadable after "
                                        "stopping an idle visual server")
                        if sample >= target_free:
                            break
                        time.sleep(1)
        gate = admission_status()
        if gate["paused"] is None or gate["active_slots"] != 0 or gate["queue"] != 0:
            for row in rows:
                if row["id"] == ticket["id"]:
                    row["note"] = "waiting for inference or admission to be idle"
            jobs.save(rows)
            print("waiting: inference or admission is busy")
            return 4
        reason = f"local-es-queue-{os.getpid()}"
        own_pause = not gate["paused"]
        if own_pause and not admission_pause(reason)["ok"]:
            jobs.save(rows)
            print("waiting: cannot reserve the switch window")
            return 4
        ok, detail = False, "aborted"
        try:
            rows = jobs.mark_running(rows, ticket["id"], os.getpid())
            jobs.save(rows)
            run = (cmd_switch if mode == "switch" else cmd_add)
            rc = run(regged, model_id, True, False)
            ok = rc == 0
            detail = f"{mode} rc {rc}"
        finally:
            if own_pause:
                current = admission_status()
                if current["reason"] == reason and not admission_resume()["ok"]:
                    print("warning: admission resume failed after a queued load")
            rows = jobs.finish(jobs.load() or rows, ticket["id"], ok, detail)
            jobs.save(rows)
        print(f"queued {mode} {model_id}: {'done' if ok else 'failed'}")
        return 0 if ok else 1
    if sub == "clear":
        if not confirmed:
            print("refusing: clearing deferred loads changes the queue; repeat with --yes")
            return 1
        target = args[1] if len(args) > 1 and not args[1].startswith("-") else None
        if target is None and "--all" not in args:
            print("usage: local-model queue clear <id> --yes | --all --yes")
            return 2
        rows, cancelled, refused_running = jobs.cancel(rows, target)
        jobs.save(rows)
        if cancelled:
            print("cancelled " + (", ".join(cancelled) if target
                                  else "all queued deferred loads"))
        if refused_running:
            print("cannot cancel a load mid-transition (still running): "
                  + ", ".join(refused_running) + "; wait for it to finish or fail")
        if not cancelled and not refused_running:
            if target is not None:
                print(f"no queued deferred load {target}")
                return 1
            print("no queued deferred loads to cancel")
        # A refused running ticket means the clear request was not fully
        # honoured: report that as a failure instead of a silent success.
        return 1 if refused_running else 0
    print(usage())
    return 2


def short_reason(text: str) -> str:
    """One compact clause for tickets and menus."""
    clause = str(text).splitlines()[0].strip()
    for mark in (". ", " — ", "; "):
        if mark in clause:
            clause = clause.split(mark)[0]
    clause = clause.strip(" .")
    return clause[:90]


def queue_new_request(model_id: str, mode: str, priority: str, note: str) -> int:
    """Persist a deferred request and explain what happens next."""
    jobs = queue_store()
    rows, ticket = jobs.add(jobs.load(), model_id, mode, priority, note)
    jobs.save(rows)
    print(f"Queued {mode} {model_id} as {ticket['id']} — {note}. "
          "It will retry automatically when the resource frees "
          "(`local-model queue list`, or cancel in the tray).")
    log({"action": "queue_add", "model": model_id, "mode": mode, "ticket": ticket["id"]})
    return 3


def queue_has_pending() -> bool:
    """Read-only: is any deferred ticket eligible to run right now?

    A no-op timer tick must be distinguishable from a real retry so it can
    skip the admission pause window and the post-transition chat probe. On a
    read failure return True (unknown): the normal gated path decides.
    """
    try:
        jobs = queue_store()
        return jobs.next_ticket(jobs.load()) is not None
    except (OSError, ValueError, KeyError, TypeError):
        return True


def gpu_gate_hold(dispatch, purpose: str = "model transition") -> int:
    """Run dispatch under the shared exclusive GPU gate, nothing else.

    Every managed producer takes the same flock; taking it without touching
    admission keeps one global lock order (gate → admission) and is safe when
    the admission sidecar is not running yet (boot).
    """
    gate_mod = gpu_gate()
    try:
        with gate_mod.hold(purpose):
            return dispatch()
    except gate_mod.Busy as exc:
        print(f"GPU busy: {exc}. Nothing was stopped.")
        return 1


def guarded_transition(dispatch):
    """Under the mutation lock: protect accepted requests through gateway sync."""
    return gpu_gate_hold(lambda: guarded_transition_locked(dispatch))


def gpu_gate():
    checkout = Path(__file__).resolve().parent.parent / "adaptive-inference"
    path = str(checkout if Path(__file__).name == "local-model.py" and checkout.is_dir()
               else Path.home() / ".agents/scripts/adaptive-inference")
    if path not in _sys.path:
        _sys.path.insert(0, path)
    import gpu_gate as module
    return module


def guarded_transition_locked(dispatch):
    gate = admission_status()
    if gate["active_slots"] != 0 or gate["queue"] != 0 or gate["paused"] is None:
        print("Switch deferred: requests are active or queued, or admission is unavailable. "
              "Nothing was stopped; retry when idle.")
        return 1
    reason = f"local-model-{os.getpid()}"
    own_pause = not gate["paused"]
    if own_pause:
        result = admission_pause(reason)
        if not result["ok"] or result["reason"] != reason:
            print("Cannot reserve the switch window; nothing was stopped.")
            return 1
    try:
        gate = admission_status()
        if not gate["paused"] or gate["active_slots"] != 0 or gate["queue"] != 0:
            print("Admission changed during the switch check; nothing was stopped.")
            return 1
        rc = dispatch()
    finally:
        if own_pause:
            current = admission_status()
            if current["reason"] == reason and not admission_resume()["ok"]:
                print("Could not resume admission; inspect local-model admission status.")
                rc = 1
            elif not current["reachable"]:
                print("Admission recovery unverified; inspect local-model admission status.")
                rc = 1
    return rc


def main(argv: list[str]) -> int:
    global ALLOW_UNKNOWN_DRAIN
    if not argv or argv[0] in {"-h", "--help", "help"}:
        print(usage())
        return 0
    command, rest = argv[0], argv[1:]
    if command == "memory" and rest == ["--json"]:
        return cmd_memory()
    dry_run = "--dry-run" in rest
    confirmed = "--yes" in rest
    fit = "--fit" in rest
    free_vram = "--free-vram" in rest
    queued_flag = "--queue" in rest
    contexts = [a for a in rest if a.startswith("--context=")]
    if contexts:
        if (command != "switch" or queued_flag or len(contexts) != 1
                or not re.fullmatch(r"--context=[1-9][0-9]{0,8}", contexts[0])):
            print("Use switch ID --context=N without queueing.")
            return 2
        rest.remove(contexts[0])
    relief = "--make-room" in rest
    if relief and (command != "switch" or (not confirmed and not dry_run)
                   or queued_flag or fit or free_vram):
        print("usage: local-model switch ID --make-room (--yes | --dry-run)")
        return 2
    ALLOW_UNKNOWN_DRAIN = "--allow-unknown-drain" in rest
    args = [a for a in rest if a not in {
        "--dry-run", "--yes", "--fit", "--allow-unknown-drain", "--free-vram",
        "--queue", "--background", "--make-room"}]

    # `replace --from <resident>`: parse and validate the selector before the
    # registry, the lock or any probe is touched, so a syntax mistake is
    # reported immediately with the usage text.
    source = None
    selector = [value for value in args
                if value == "--from" or value.startswith("--from=")]
    if selector:
        if command != "replace":
            print(f"{command} takes no --from; use replace --from <resident>")
            print(usage())
            return 2
        index = args.index(selector[0])
        value = selector[0]
        if value.startswith("--from="):
            source = value.split("=", 1)[1]
            del args[index]
        else:
            if index + 1 >= len(args):
                print("replace: --from needs a resident model id")
                print(usage())
                return 2
            source = args[index + 1]
            del args[index:index + 2]
        if not source:
            print("replace: --from needs a resident model id")
            print(usage())
            return 2

    def dispatch():
        try:
            regged = models()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"registry error: {exc}")
            return 2
        if command == "list":
            return cmd_list(regged)
        if command == "status":
            return cmd_status(regged)
        if command == "capacity":
            if [value for value in rest if value != "--json"]:
                print(usage())
                return 2
            return cmd_capacity(regged, "--json" in rest)
        if command == "admission":
            return cmd_admission(args, confirmed, dry_run)
        if command == "external":
            return cmd_external(args)
        if command == "disable":
            if args != ["--safe"]:
                print(usage())
                return 2
            return cmd_disable(regged, confirmed, dry_run)
        if command == "team":
            return cmd_team(regged, args, confirmed, dry_run)
        if command == "reserve":
            return cmd_reserve(regged, args, confirmed, dry_run)
        if command in {"boot-restore", "stop-all"}:
            if args:
                print(usage())
                return 2
            if command == "boot-restore":
                return cmd_boot_restore(regged, dry_run)
            return cmd_stop_all(regged, confirmed, dry_run)
        if command == "scan":
            scan_args = list(args)
            only_pids: set[int] = set()
            if "--only-pid" in scan_args:
                idx = scan_args.index("--only-pid")
                try:
                    only_pids = {int(scan_args[idx + 1])}
                except (IndexError, ValueError):
                    print("--only-pid needs a numeric pid")
                    return 2
                scan_args = scan_args[:idx] + scan_args[idx + 2:]
            if scan_args:
                print(usage())
                return 2
            return cmd_scan(regged, confirmed, dry_run, only_pids)
        if command == "freevram":
            return cmd_freevram(regged, list(args), confirmed, dry_run)
        if command == "queue":
            if (args == ["run"] and confirmed and not dry_run
                    and (STATE_DIR / "restore-loki.json").exists()):
                gpu_gate()
                import ram_relief
                ram_relief.recover(sys.modules[__name__])
            return cmd_queue(regged, list(args), confirmed, dry_run)
        if len(args) != 1 or args[0] not in regged:
            print("unknown or missing model id")
            return 2
        model_id = args[0]
        if command in {"add", "switch"} and queued_flag:
            mode = command
            note = visual_block() or ""
            model = regged[model_id]
            if not note:
                others = other_running(regged, model_id) if mode == "switch" else []
                credit = observed_reclaimable_mib(regged, others) if others else 0
                ram_credit = observed_reclaimable_ram_mib(regged, others) if others else 0
                if credit is None or ram_credit is None:
                    note = "cannot verify outgoing memory yet"
                else:
                    note = (memory_problem(model, credit, ram_credit) if mode == "switch"
                            else add_fit_problem(model, running(regged))) or ""
            if note:
                return queue_new_request(model_id, mode,
                                         "interactive" if "--background" not in rest
                                         else "background", short_reason(note))
        if command == "start":
            return cmd_start(regged, model_id, dry_run, fit=fit)
        if command == "add":
            return cmd_add(regged, model_id, confirmed, dry_run, fit=fit)
        if command == "stop":
            return cmd_stop(regged, model_id, confirmed, dry_run)
        if command == "replace":
            return cmd_replace(regged, model_id, source, confirmed, dry_run,
                               fit=fit, free_vram=free_vram)
        if command == "run-alone":
            return cmd_run_alone(regged, model_id, confirmed, dry_run,
                                 fit=fit, free_vram=free_vram)
        if relief:
            gpu_gate()
            import ram_relief
            ctl = sys.modules[__name__]
            try:
                return ram_relief.make_room(ctl, regged, model_id,
                    lambda: cmd_switch(regged, model_id, confirmed, dry_run), dry_run)
            finally:
                if not dry_run:
                    ram_relief.recover(ctl)
        return cmd_switch(regged, model_id, confirmed, dry_run, fit=fit,
                          free_vram=free_vram)

    if command in {"list", "status", "capacity", "admission", "external"}:
        return dispatch()
    if command == "queue" and (not rest or rest[0] == "list"):
        return dispatch()
    if command == "disable" and dry_run:
        # A dry run reads only; --safe validation happens in cmd_disable.
        return dispatch()
    if command == "team" and (not args or args[0] != "load" or dry_run):
        # team list/status/help are read-only and lock-free; team load is
        # mutating except for --dry-run, which only validates and prints a plan.
        return dispatch()
    if command == "reserve" and (not args or args[0] == "list"):
        # Reservations are read-only for capacity display; add/remove mutate.
        return dispatch()
    if command == "freevram" and args and args[0] == "check":
        # Read-only pre-check for the GUIs: no mutation lock, so a running
        # switch elsewhere can never wedge the prompt decision.
        return dispatch()
    if command not in {"start", "add", "stop", "switch", "replace", "run-alone",
                       "stop-all", "boot-restore", "freevram", "scan", "team",
                       "reserve", "disable", "queue"}:
        print(usage())
        return 2
    if not manager_readable():
        print("refusing: cannot talk to the systemd user manager; nothing was changed")
        return 1
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        deadline = time.monotonic() + LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    print("another local-model command is in progress")
                    return 1
                time.sleep(0.1)
        # Registry snapshot is acquired only after the mutation lock is held.
        lock.seek(0)
        lock.truncate()
        lock.write(f"{os.getpid()} {time.time()}\n")
        lock.flush()
        generation = STATE_DIR / "registry-generation.json"
        digest = hashlib.sha256(REGISTRY.read_bytes()).hexdigest()
        snapshot = {"sha256": digest}
        if contexts:
            from local_model_context import prepare, options
            try:
                if len(args) != 1:
                    raise ValueError("Select exactly one model")
                row = next(r for r in json.loads(REGISTRY.read_bytes())["models"] if r["id"] == args[0])
                tokens = int(contexts[0].split("=")[1])
                if tokens not in options(row)[1:]:
                    raise ValueError("Invalid preset for this profile")
                if not dry_run:
                    prepare(row, tokens, STATE_DIR)
                    snapshot["context"] = [args[0], tokens]
            except (OSError, KeyError, TypeError, ValueError, IndexError, StopIteration) as exc:
                print(f"Cannot prepare context: {exc}")
                return 1
        generation.write_text(json.dumps(snapshot))
        os.environ["LOCAL_MODEL_SNAPSHOT_SHA256"] = digest
        try:
            if command in {"start", "add", "switch", "replace", "run-alone",
                           "boot-restore"} or (
                    command == "team" and args and args[0] in {"load", "up"}):
                problem = visual_block()
                if problem:
                    if queued_flag and command in {"switch", "add"} and len(args) == 1:
                        return queue_new_request(
                            args[0], command,
                            "background" if "--background" in rest else "interactive",
                            short_reason(problem))
                    print(f"Load deferred: {problem} Nothing was stopped.")
                    return 1
            if not dry_run and command == "boot-restore":
                # Boot can run before local-admit exists. Reuse the shared
                # exclusive GPU gate so the boot load cannot race a render,
                # but never require, pause or resume admission here: a missing
                # sidecar must not block boot, and taking the gate without
                # admission keeps the one global lock order (gate → admission),
                # so boot cannot deadlock against a producer or the sidecar.
                return gpu_gate_hold(dispatch, "boot restore")
            if (not dry_run and command == "queue" and args[:1] == ["run"]
                    and not queue_has_pending()):
                # A no-op timer tick: no ticket is eligible. Do not pause or
                # resume admission and do not fire the post-transition chat
                # probe, which would only wait on (or 503 behind) the gate.
                return dispatch()
            if not dry_run and (
                    command in {"start", "add", "switch", "replace", "run-alone",
                                "stop", "stop-all", "team"}
                    or (command == "queue" and args[:1] == ["run"])):
                rc = guarded_transition(dispatch)
                if rc == 0 and command in {"start", "add", "switch", "replace",
                                           "run-alone", "team", "queue"}:
                    hint = ""
                    if command in {"start", "add", "switch", "replace",
                                   "run-alone"} and len(args) == 1:
                        hint = expected_id(models().get(args[0], {}))
                    report_gateway_readiness(hint)
                return rc
            return dispatch()
        finally:
            os.environ.pop("LOCAL_MODEL_SNAPSHOT_SHA256", None)
            generation.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

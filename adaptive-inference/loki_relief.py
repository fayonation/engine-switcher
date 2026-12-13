#!/usr/bin/python3
"""Opt-in memory relief for the idle Loki CPU voice backend.

`loki-web.service` (this workstation's checkout of opencode-voice-console,
`--audio`) keeps roughly 6-10 GiB resident because the CPU ASR, Smart Turn,
Kokoro and cached acknowledgement WAVs are loaded at start. This module lets
the controller pause that *specific* service while it is provably idle so a
Qwen load can use the RAM, then restart and verify it when the caller asks.

It is intentionally narrow and stateless:

* the only unit it will ever touch is :data:`UNIT`; the only endpoint it will
  ever call is :data:`BASE_URL` on loopback port 8791;
* it never sends a signal and never forces a stop. The one lifecycle command is
  `systemctl --user stop loki-web.service` (SIGTERM, the unit's normal stop);
  restoration is `systemctl --user start`;
* callers persist the opaque token, check available system RAM before
  `restore()` and hold the GPU gate around the whole transition. This module
  does not own controller state, RAM policy or the GPU lock.

Trust boundary
--------------

Pausing a voice backend on a guess loses the microphone handoff, an in-flight
transcription, a synthesized reply, or a turn the browser is about to submit.
The shipped web host therefore needs a real idle signal. That signal is
provided by a coordinated patch to opencode-voice-console (delivered separately
as `es-loki-idle.patch`), which adds:

    GET  /api/idle              read-only snapshot (versioned JSON)
    POST /api/idle/claim        atomic "freeze for pause" after re-checking idle
    POST /api/idle/release      unfreeze when the stop could not be completed
    POST /api/client/heartbeat  browser presence and capture state

`GET /api/idle` must return exactly this conservative shape; anything missing,
mis-typed, unreachable or version-mismatched is *unknown* and refuses relief:

    {"version": 1, "audio": true, "clients": 0, "capturing": false,
     "in_flight": 0, "pending_turns": 0, "rendering": false,
     "mic_held": false, "frozen": false, "idle_seconds": 123.4}

`rendering` is speech synthesis in this backend; visual/ComfyUI renders are the
controller's GPU-gate concern, not something this module can see.

Without that endpoint (the current live host answers 400) `preview()` and
`pause()` fail closed with "no trustworthy idle API". This is deliberate: there
is no reliable way to infer browser capture or open browser clients from the
outside, so the module refuses rather than risking an interrupted dictation.

API
---

`preview()` -> `{"eligible": bool, "reason": str, "reclaim_mib": int | None,
"restart_mib": int, "detail": {...}}`. Read-only; safe to call on every queue
tick. `eligible` is the only consent.

`pause()` -> a JSON-serializable token dict, or `None` when relief is refused or
the stop was not confirmed. Tokens carry `restart_mib`, which is never below
:data:`RESTART_MIB` (11264 MiB: the observed 10.4 GiB peak plus headroom).

`restore(token)` -> `bool`. It never trusts the token blindly: the unit start
command fingerprint and `UnitFileState` must still match, the unit must become
active, and `GET /api/health` must report the CPU audio backend loaded.

Manual changes win. A unit whose start command, unit file state or identity
changed is refused by `preview()`, and `restore()` will not start it after a
manual repoint, disable or mask.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request

UNIT = "loki-web.service"
BASE_URL = "http://127.0.0.1:8791"
IDLE_PATH = "/api/idle"
CLAIM_PATH = "/api/idle/claim"
RELEASE_PATH = "/api/idle/release"
HEALTH_PATH = "/api/health"
SYSTEMCTL = "/usr/bin/systemctl"

IDLE_API_VERSION = 1
TOKEN_VERSION = 1
# Conservative restart budget. The service peaked at 10.4 GiB (10650 MiB) in
# the owner's measurements; 11 GiB leaves headroom for a new Kokoro/VAD warm-up
# and allocator fragmentation before the first utterance.
RESTART_MIB = 11264
MIN_IDLE_S = 60.0
MIN_UPTIME_S = 120.0
HTTP_TIMEOUT_S = 3.0
LIVENESS_TIMEOUT_S = 1.5
STOP_TIMEOUT_S = 60.0
STOP_CONFIRM_S = 30.0
START_TIMEOUT_S = 60.0
READY_TIMEOUT_S = 120.0
POLL_S = 0.5
MIB = 1024 * 1024

EXPECTED_UNIT_MARKER = "loki-web.sh"
_EXEC_PATH = re.compile(r"path=([^;]*);")
_EXEC_ARGV = re.compile(r"argv\[\]=([^;]*);")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
KNOWN_UNIT_FILE_STATES = {"enabled", "disabled", "static", "indirect",
                          "generated", "transient"}
STOPPED_STATES = {"inactive", "failed"}
SHOW_PROPERTIES = ("ActiveState", "SubState", "UnitFileState", "MainPID",
                   "ExecStart", "MemoryCurrent", "MemoryPeak",
                   "ExecMainStartTimestampMonotonic")
IDLE_FIELDS = (("clients", "count"), ("capturing", "bool"),
               ("in_flight", "count"), ("pending_turns", "count"),
               ("rendering", "bool"), ("mic_held", "bool"),
               ("frozen", "bool"), ("idle_seconds", "number"))


class ReliefError(RuntimeError):
    """A live HTTP reply could not be read or trusted."""


class CommandResult:
    __slots__ = ("returncode", "stdout", "stderr")

    def __init__(self, returncode, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout or ""
        self.stderr = stderr or ""


def run_command(argv, timeout):
    """Explicit argv, no shell. Failures become a result, never an exception."""
    try:
        result = subprocess.run([str(part) for part in argv],
                                capture_output=True, text=True, timeout=timeout,
                                check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return CommandResult(127, "", type(error).__name__)
    return CommandResult(result.returncode, result.stdout, result.stderr)


def _http_request(request, timeout):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if response.status != 200:
                raise ReliefError(f"HTTP {response.status}")
            return json.loads(response.read(200_000))
    except urllib.error.HTTPError as error:
        raise ReliefError(f"HTTP {error.code}") from None
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise ReliefError(type(error).__name__) from None


def fetch_json(url, timeout=HTTP_TIMEOUT_S):
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    return _http_request(request, timeout)


def post_json(url, payload, timeout=HTTP_TIMEOUT_S):
    """Same-origin JSON POST, as the voice host requires (Origin is checked)."""
    parts = urllib.parse.urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, method="POST",
        headers={"Content-Type": "application/json",
                 "Accept": "application/json", "Origin": origin})
    return _http_request(request, timeout)


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(float(value)) or abs(float(value)) >= 1e12:
        return None
    return float(value)


def _count(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _bytes_to_mib(value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return max(1, int(math.ceil(value / MIB)))


def _parse_props(text):
    props = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        props[key] = value
    return props


def _unit_props(runner):
    result = runner([SYSTEMCTL, "--user", "show", UNIT,
                     *[part for name in SHOW_PROPERTIES
                       for part in ("-p", name)]],
                    HTTP_TIMEOUT_S)
    if result.returncode != 0:
        return None
    props = _parse_props(result.stdout)
    return props if props.get("ActiveState") else None


def _base_url_problem(base_url):
    parts = urllib.parse.urlsplit(str(base_url or ""))
    if parts.scheme != "http":
        return "the voice backend must be plain loopback HTTP"
    if parts.hostname not in LOOPBACK_HOSTS:
        return "the voice backend must be on loopback"
    if parts.port != 8791:
        return "the voice backend must use port 8791"
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return "the voice backend URL must be a bare origin"
    return None


def _exec_identity(exec_start):
    """The stable part of systemd's ExecStart text.

    `systemctl show -p ExecStart` appends the current invocation
    (`start_time=`, `pid=`, `status=`); those change on every restart, so the
    fingerprint must cover only the configured path and argv.
    """
    text = str(exec_start or "")
    path = _EXEC_PATH.search(text)
    argv = _EXEC_ARGV.search(text)
    if path and argv:
        return f"path={path.group(1).strip()};argv={argv.group(1).strip()}"
    return text.strip()[:500]


def _fingerprint(exec_start):
    return hashlib.sha256(_exec_identity(exec_start).encode()).hexdigest()


def parse_idle(payload):
    """Strictly normalize the idle snapshot, or None when it is not trustworthy.

    Missing, extra-typed or version-mismatched fields are unknown, never
    consent. Extra unknown fields are ignored for forward compatibility.
    """
    if not isinstance(payload, dict):
        return None
    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, int) \
            or version != IDLE_API_VERSION:
        return None
    audio = payload.get("audio")
    if not isinstance(audio, bool):
        return None
    idle = {"version": IDLE_API_VERSION, "audio": audio}
    for name, kind in IDLE_FIELDS:
        value = payload.get(name)
        if kind == "bool":
            if not isinstance(value, bool):
                return None
            idle[name] = value
        elif kind == "count":
            number = _count(value)
            if number is None:
                return None
            idle[name] = number
        else:
            number = _number(value)
            if number is None or number < 0:
                return None
            idle[name] = number
    return idle


def idle_blockers(idle):
    """Human reasons why a parsed snapshot is not proof of an idle backend."""
    if idle is None:
        return ["state unverified"]
    reasons = []
    if idle["frozen"]:
        reasons.append("voice backend is already held for a pause")
    if not idle["audio"]:
        reasons.append("CPU audio backend is not loaded")
    if idle["mic_held"]:
        reasons.append("the microphone is held by another voice client")
    if idle["capturing"]:
        reasons.append("voice capture is active")
    if idle["clients"]:
        reasons.append(f"{idle['clients']} open browser client(s)")
    if idle["in_flight"]:
        reasons.append(f"{idle['in_flight']} audio request(s) in flight")
    if idle["rendering"]:
        reasons.append("speech rendering is active")
    if idle["pending_turns"]:
        reasons.append(f"{idle['pending_turns']} pending turn(s)")
    if idle["idle_seconds"] < MIN_IDLE_S:
        reasons.append(f"only {int(idle['idle_seconds'])}s since last activity")
    return reasons


def _inspect(runner, http_get, clock, unit, base_url):
    """Read-only unit + idle proof. Never stops, starts or signals anything."""
    view = {"eligible": False, "reason": "", "reclaim_mib": None,
            "restart_mib": RESTART_MIB, "detail": {}}
    if unit != UNIT:
        view["reason"] = "only loki-web.service is eligible"
        return view
    problem = _base_url_problem(base_url)
    if problem:
        view["reason"] = problem
        return view
    props = _unit_props(runner)
    if props is None:
        view["reason"] = f"{UNIT} state is unreadable"
        return view
    active = str(props.get("ActiveState") or "")
    sub = str(props.get("SubState") or "")
    detail = view["detail"]
    detail.update(active_state=active, sub_state=sub,
                  unit_file_state=str(props.get("UnitFileState") or ""))
    if active != "active" or sub != "running":
        view["reason"] = f"{UNIT} is not running ({active or 'unknown'}" \
                         + (f"/{sub}" if sub else "") + ")"
        return view
    main_pid = props.get("MainPID")
    if not str(main_pid or "").isdigit() or int(main_pid) <= 0:
        view["reason"] = f"{UNIT} main process is unknown"
        return view
    detail["main_pid"] = int(main_pid)
    unit_file_state = detail["unit_file_state"]
    if unit_file_state not in KNOWN_UNIT_FILE_STATES:
        view["reason"] = f"{UNIT} unit file state is unknown"
        return view
    exec_start = str(props.get("ExecStart") or "")
    if EXPECTED_UNIT_MARKER not in exec_start:
        view["reason"] = f"{UNIT} start command was changed manually"
        return view
    fingerprint = _fingerprint(exec_start)
    detail["exec_fingerprint"] = fingerprint
    started_us = props.get("ExecMainStartTimestampMonotonic")
    try:
        started = int(str(started_us)) / 1_000_000
    except (TypeError, ValueError):
        view["reason"] = f"{UNIT} start time is unknown"
        return view
    uptime = clock() - started
    if uptime < 0 or uptime >= 1e12:
        view["reason"] = f"{UNIT} start time is unreadable"
        return view
    detail["uptime_s"] = round(uptime, 1)
    if uptime < MIN_UPTIME_S:
        view["reason"] = (f"{UNIT} restarted {int(uptime)}s ago; "
                          "let a manual change settle")
        return view
    current_mib = _bytes_to_mib(_int_or_none(props.get("MemoryCurrent")))
    if current_mib is None:
        view["reason"] = f"{UNIT} memory use is unreadable"
        return view
    peak_mib = _bytes_to_mib(_int_or_none(props.get("MemoryPeak")))
    restart_mib = max(RESTART_MIB, peak_mib or 0)
    detail.update(current_mib=current_mib, peak_mib=peak_mib,
                  restart_mib=restart_mib)
    view["reclaim_mib"] = current_mib
    view["restart_mib"] = restart_mib

    try:
        payload = http_get(base_url.rstrip("/") + IDLE_PATH, HTTP_TIMEOUT_S)
    except Exception as error:  # unreachable, 404/400, bad JSON
        view["reason"] = ("no trustworthy idle API "
                          f"({str(error)[:80] or 'unreachable'}); "
                          "apply the coordinated voice backend patch")
        return view
    idle = parse_idle(payload)
    if idle is None:
        view["reason"] = ("no trustworthy idle API (unexpected or "
                          "version-mismatched reply); apply the coordinated "
                          "voice backend patch")
        return view
    detail["idle"] = idle
    reasons = idle_blockers(idle)
    if reasons:
        view["reason"] = "; ".join(reasons)
        return view
    view["eligible"] = True
    view["reason"] = "idle"
    return view


def _int_or_none(value):
    try:
        text = str(value).strip()
        return int(text) if text.isdigit() else None
    except (TypeError, ValueError):
        return None


def preview(*, unit=UNIT, base_url=BASE_URL, runner=None, http_get=None,
            clock=None):
    """Read-only: is pausing `unit` safe and worthwhile right now?

    Returns `{"eligible", "reason", "reclaim_mib", "restart_mib", "detail"}`.
    `reclaim_mib` is the service's current cgroup memory (what a stop frees);
    `restart_mib` is the conservative budget the caller must reserve before
    `restore()`. Nothing is stopped and no signal is sent.
    """
    clock = clock or time.monotonic
    return _inspect(runner or run_command, http_get or fetch_json,
                    clock, unit, base_url)


def _release_claim(base_url, claim_id, http_post):
    try:
        http_post(base_url.rstrip("/") + RELEASE_PATH, {"claim": claim_id},
                  HTTP_TIMEOUT_S)
    except Exception:
        pass


def _health_up(base_url, http_get):
    try:
        payload = http_get(base_url.rstrip("/") + HEALTH_PATH,
                           LIVENESS_TIMEOUT_S)
    except Exception:
        return False
    return isinstance(payload, dict) and payload.get("audio") is True


def _health_down(base_url, http_get):
    return not _health_up(base_url, http_get)


def _wait(check, timeout_s, clock, sleep):
    deadline = clock() + max(0.0, timeout_s)
    while True:
        if check():
            return True
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleep(min(POLL_S, remaining))


def _stopped(runner, http_get, base_url):
    props = _unit_props(runner)
    if props is None or props.get("ActiveState") not in STOPPED_STATES:
        return False
    return _health_down(base_url, http_get)


def pause(*, unit=UNIT, base_url=BASE_URL, runner=None, http_get=None,
          http_post=None, clock=None, sleep=None, now_wall=None):
    """Freeze and stop the idle backend; return a serializable token or None.

    Two-phase and race-safe: the patched host atomically re-checks idle state
    and freezes HTTP audio work (`/api/idle/claim`), the unit is stopped with
    its normal SIGTERM stop, and only a confirmed stop returns a token. A
    failed or unconfirmed stop releases the claim and returns None.
    """
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    get_json = http_get or fetch_json
    post = http_post or post_json
    view = _inspect(runner or run_command, get_json, clock, unit, base_url)
    if not view["eligible"]:
        return None
    try:
        claimed = post(base_url.rstrip("/") + CLAIM_PATH, {},
                       HTTP_TIMEOUT_S)
    except Exception:
        return None
    if not isinstance(claimed, dict) or claimed.get("ok") is not True:
        return None
    claim_id = claimed.get("claim")
    if not isinstance(claim_id, str) or not claim_id.strip():
        return None
    runner = runner or run_command
    runner([SYSTEMCTL, "--user", "stop", unit], STOP_TIMEOUT_S)
    if not _wait(lambda: _stopped(runner, get_json, base_url),
                 STOP_CONFIRM_S, clock, sleep):
        _release_claim(base_url, claim_id.strip(), post)
        return None
    detail = view["detail"]
    return {
        "version": TOKEN_VERSION,
        "unit": unit,
        "base_url": base_url,
        "paused_at": float(now_wall if now_wall is not None else time.time()),
        "reclaim_mib": view["reclaim_mib"],
        "restart_mib": view["restart_mib"],
        "current_mib": detail.get("current_mib"),
        "peak_mib": detail.get("peak_mib"),
        "exec_fingerprint": detail["exec_fingerprint"],
        "unit_file_state": detail["unit_file_state"],
        "idle_api": IDLE_API_VERSION,
        "claim": claim_id.strip(),
    }


def _valid_token(token):
    version = token.get("version") if isinstance(token, dict) else None
    if isinstance(version, bool) or not isinstance(version, int) \
            or version != TOKEN_VERSION:
        return False
    if token.get("unit") != UNIT or _base_url_problem(token.get("base_url")):
        return False
    restart_mib = _count(token.get("restart_mib"))
    if restart_mib is None or restart_mib < RESTART_MIB:
        return False
    if _number(token.get("paused_at")) is None:
        return False
    for name in ("reclaim_mib", "current_mib", "peak_mib"):
        value = token.get(name)
        if value is not None and (_count(value) is None or value < 0):
            return False
    fingerprint = token.get("exec_fingerprint")
    if not isinstance(fingerprint, str) or len(fingerprint) != 64 \
            or any(char not in "0123456789abcdef" for char in fingerprint):
        return False
    unit_file_state = token.get("unit_file_state")
    if not isinstance(unit_file_state, str) \
            or unit_file_state not in KNOWN_UNIT_FILE_STATES:
        return False
    if token.get("idle_api") != IDLE_API_VERSION \
            or isinstance(token.get("idle_api"), bool):
        return False
    return True


def restore(token, *, unit=UNIT, base_url=BASE_URL, runner=None, http_get=None,
            clock=None, sleep=None, available_mib=None):
    """Start the paused backend and verify it is actually ready.

    The caller has already persisted the token, checked that at least
    `token["restart_mib"]` MiB of system RAM is available (optionally echoed as
    `available_mib`, which this function re-checks) and holds the GPU gate.
    Returns True only when the unit is active and `/api/health` reports the CPU
    audio stack loaded. Manual changes to the unit win: a changed start command
    or unit file state refuses without starting anything.
    """
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    get_json = http_get or fetch_json
    if not _valid_token(token):
        return False
    if unit != UNIT or base_url != token.get("base_url"):
        return False
    if available_mib is not None:
        number = _number(available_mib)
        if number is None or number < float(token["restart_mib"]):
            return False
    runner = runner or run_command
    props = _unit_props(runner)
    if props is None:
        return False
    if str(props.get("UnitFileState") or "") != token["unit_file_state"]:
        return False
    if _fingerprint(str(props.get("ExecStart") or "")) \
            != token["exec_fingerprint"]:
        return False
    active = str(props.get("ActiveState") or "")
    if active in STOPPED_STATES:
        result = runner([SYSTEMCTL, "--user", "start", unit], START_TIMEOUT_S)
        if result.returncode != 0:
            return False
    elif active != "active":
        # activating/deactivating/reloading: wait; never force it.
        pass
    else:
        # Someone (the owner) already started it. Verify, do not start twice.
        pass

    def ready():
        current = _unit_props(runner)
        if current is None or current.get("ActiveState") != "active":
            return False
        return _health_up(base_url, get_json)

    return _wait(ready, READY_TIMEOUT_S, clock, sleep)


if __name__ == "__main__":
    print(json.dumps(preview(), indent=1))

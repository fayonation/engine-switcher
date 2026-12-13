#!/usr/bin/python3
"""Session-aware adapters for the two owner-consented idle apps.

Both classes implement the `app_lifecycle` adapter contract:

    probe() -> dict
    prepare_release(app_id) -> str          # token, "" means refused
    confirm_release(app_id, token) -> bool
    restore(app_id) -> bool

None of them shell out, force a quit, or use the network. Commands are invoked
as explicit argument vectors through an injected runner, so tests never execute
anything. `HexAdapter` also refuses to leak meeting titles, transcripts or any
other status string: the probe returns only booleans, counts and the PID.

Host evidence (read-only, 2026-12-13):

* `hex status --json` is a versioned (6), owner-socket, read-only reply with
  capture/meeting/model state. `hex quit` refuses while a meeting or dictation
  is in progress; a force quit is never requested. `hex start` waits until it
  answers, but the managed systemd user unit is used for restoration.
* Sunshine has no local session API. Active Moonlight clients are visible as
  established TCP connections on 47984/47989/48010 in /proc/net/tcp*. Its
  supported lifecycle interface is the owner-consented systemd user unit,
  which stops with SIGTERM (no SIGKILL request) and is already guarded this way
  by `local-model freevram`.
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

SYSTEMCTL = "/usr/bin/systemctl"
HEX_UNIT = "hex.service"
HEX_BIN = str(Path.home() / ".local/bin/hex")
SUNSHINE_UNIT = "app-dev.lizardbyte.app.Sunshine.service"
SUNSHINE_BIN = "/usr/bin/sunshine"

HEX_STATUS_VERSION = 6
HEX_STATUS_TIMEOUT_S = 8
HEX_QUIT_TIMEOUT_S = 35
HEX_STOP_WAIT_S = 25
HEX_START_TIMEOUT_S = 60
HEX_READY_WAIT_S = 25

SUNSHINE_MOONLIGHT_PORTS = (47984, 47989, 48010)
SUNSHINE_ALL_PORTS = SUNSHINE_MOONLIGHT_PORTS + (47990,)
SUNSHINE_STATUS_TIMEOUT_S = 5
SUNSHINE_STOP_TIMEOUT_S = 60
SUNSHINE_STOP_WAIT_S = 20
SUNSHINE_START_TIMEOUT_S = 60
SUNSHINE_READY_WAIT_S = 30

UNIT_SHOW_TIMEOUT_S = 10
POLL_INTERVAL_S = 0.5
KNOWN_UNIT_STATES = {"active", "inactive", "failed", "activating",
                     "deactivating", "reloading"}


@dataclass(frozen=True)
class CommandResult:
    returncode: int
    stdout: str = ""
    stderr: str = ""


def run_command(argv, timeout: float) -> CommandResult:
    """Explicit argv, no shell. Failures become a result, never an exception."""
    try:
        result = subprocess.run([str(part) for part in argv],
                                capture_output=True, text=True, timeout=timeout,
                                check=False)
    except (OSError, subprocess.SubprocessError) as error:
        return CommandResult(127, "", type(error).__name__)
    return CommandResult(result.returncode, result.stdout or "", result.stderr or "")


def _wait(check, timeout_s: float, clock, sleep) -> bool:
    deadline = clock() + max(0.0, timeout_s)
    while True:
        if check():
            return True
        remaining = deadline - clock()
        if remaining <= 0:
            return False
        sleep(min(POLL_INTERVAL_S, remaining))


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text()
    except OSError:
        return None


def _port(address: str) -> int | None:
    try:
        return int(address.rsplit(":", 1)[1], 16)
    except (AttributeError, IndexError, ValueError):
        return None


def _remote(address: str) -> str | None:
    try:
        return address.rsplit(":", 1)[0]
    except (AttributeError, IndexError):
        return None


def parse_established_sessions(text: str,
                               ports=SUNSHINE_MOONLIGHT_PORTS) -> set[str]:
    """Remote addresses with an established connection on a Moonlight port."""
    clients = set()
    for line in (text or "").splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "01":
            continue
        if _port(fields[1]) not in ports:
            continue
        remote = _remote(fields[2])
        if remote:
            clients.add(remote)
    return clients


def count_sunshine_sessions(proc_root: Path | str = "/proc") -> int | None:
    """Deduplicated Moonlight clients, or None when /proc cannot be read."""
    root = Path(proc_root)
    readable = False
    clients = set()
    for name in ("tcp", "tcp6"):
        text = _read_text(root / "net" / name)
        if text is None:
            continue
        readable = True
        clients.update(parse_established_sessions(text))
    return len(clients) if readable else None


def parse_listening_ports(text: str) -> set[int]:
    ports = set()
    for line in (text or "").splitlines()[1:]:
        fields = line.split()
        if len(fields) < 4 or fields[3] != "0A":
            continue
        port = _port(fields[1])
        if port is not None:
            ports.add(port)
    return ports


def sunshine_listening(proc_root: Path | str = "/proc",
                       ports=SUNSHINE_ALL_PORTS) -> bool:
    root = Path(proc_root)
    for name in ("tcp", "tcp6"):
        text = _read_text(root / "net" / name)
        if text is not None and parse_listening_ports(text) & set(ports):
            return True
    return False


def parse_hex_status(payload) -> dict | None:
    """Map the versioned status reply to the lifecycle probe, discarding text.

    Any missing or unexpected field returns None (unknown), never consent.
    `capture.state` is the only state wording used; every value other than
    "idle" counts as active work.
    """
    if not isinstance(payload, dict) or payload.get("version") != HEX_STATUS_VERSION:
        return None
    pid = payload.get("pid")
    capture = payload.get("capture")
    meeting = payload.get("meeting")
    model = payload.get("model")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    if not all(isinstance(part, dict) for part in (capture, meeting, model)):
        return None
    state = capture.get("state")
    pending = capture.get("pending_jobs")
    if not isinstance(state, str):
        return None
    if isinstance(pending, bool) or not isinstance(pending, int) or pending < 0:
        return None
    capture_active = (state != "idle" or capture.get("recording") is not None
                      or pending > 0)
    meeting_active = any(meeting.get(key) is not None
                         for key in ("id", "title", "elapsed_seconds"))
    preparing = model.get("preparing") is not None
    busy = capture_active or meeting_active or preparing
    sessions = int(meeting_active) + int(capture_active)
    return {"running": True, "busy": busy, "sessions": sessions,
            "unknown": False, "pid": pid}


class HexAdapter:
    """Graceful `hex quit` / managed-unit start, with idle proof first."""

    app_id = "hex"

    def __init__(self, hex_bin=None, runner=None, clock=None, sleep=None):
        self.hex_bin = str(hex_bin or HEX_BIN)
        self.runner = runner or run_command
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep

    def _unit_problem(self) -> str | None:
        result = self.runner([SYSTEMCTL, "--user", "show", HEX_UNIT,
                              "-p", "ExecStart"], UNIT_SHOW_TIMEOUT_S)
        if result.returncode != 0:
            return "hex.service is unavailable"
        if f"path={self.hex_bin}" not in result.stdout:
            return "hex.service no longer starts the expected binary"
        return None

    def _snapshot(self) -> tuple[dict | None, bool]:
        """(parsed status, unreadable). A clean "not running" is (None, False)."""
        result = self.runner([self.hex_bin, "status", "--json"],
                             HEX_STATUS_TIMEOUT_S)
        if result.returncode == 3:
            return None, False
        if result.returncode != 0:
            return None, True
        try:
            payload = json.loads(result.stdout)
        except (TypeError, ValueError):
            return None, True
        parsed = parse_hex_status(payload)
        return parsed, parsed is None

    def _unit_state(self) -> str:
        result = self.runner([SYSTEMCTL, "--user", "is-active", HEX_UNIT],
                             SUNSHINE_STATUS_TIMEOUT_S)
        text = (result.stdout or "").strip()
        if text in KNOWN_UNIT_STATES:
            return text
        return "inactive" if result.returncode == 3 else "unknown"

    def probe(self) -> dict:
        snapshot, unreadable = self._snapshot()
        if snapshot is None:
            return {"running": False, "busy": False, "sessions": 0,
                    "unknown": unreadable}
        if self._unit_problem():
            return {"running": True, "busy": False, "sessions": 0,
                    "unknown": True}
        return {key: snapshot[key] for key in
                ("running", "busy", "sessions", "unknown")}

    def prepare_release(self, app_id: str) -> str:
        if app_id != self.app_id or self._unit_problem():
            return ""
        snapshot, _ = self._snapshot()
        if snapshot is None or snapshot["busy"] or snapshot["sessions"]:
            return ""
        # Hex refuses this itself during a meeting or dictation. No force flag.
        result = self.runner([self.hex_bin, "quit", "--json"],
                             HEX_QUIT_TIMEOUT_S)
        if result.returncode != 0:
            return ""
        return f"hex-quit:{snapshot['pid']}:{HEX_STATUS_VERSION}"

    def confirm_release(self, app_id: str, token: str) -> bool:
        if app_id != self.app_id or not isinstance(token, str) \
                or not token.startswith("hex-quit:"):
            return False

        def stopped() -> bool:
            snapshot, unreadable = self._snapshot()
            if unreadable or snapshot is not None:
                return False
            return self._unit_state() in {"inactive", "failed"}

        return _wait(stopped, HEX_STOP_WAIT_S, self.clock, self.sleep)

    def restore(self, app_id: str) -> bool:
        if app_id != self.app_id or self._unit_problem():
            return False
        result = self.runner([SYSTEMCTL, "--user", "start", HEX_UNIT],
                             HEX_START_TIMEOUT_S)
        if result.returncode != 0:
            return False

        def answering() -> bool:
            snapshot, _ = self._snapshot()
            return snapshot is not None

        return _wait(answering, HEX_READY_WAIT_S, self.clock, self.sleep)


class SunshineAdapter:
    """Moonlight-session guard plus the owner-consented systemd user unit."""

    app_id = "sunshine"

    def __init__(self, runner=None, proc_root=None, clock=None, sleep=None,
                 unit=SUNSHINE_UNIT, sunshine_bin=SUNSHINE_BIN):
        self.runner = runner or run_command
        self.proc_root = Path(proc_root or "/proc")
        self.clock = clock or time.monotonic
        self.sleep = sleep or time.sleep
        self.unit = unit
        self.sunshine_bin = sunshine_bin

    def _unit_problem(self) -> str | None:
        result = self.runner([SYSTEMCTL, "--user", "show", self.unit,
                              "-p", "ExecStart"], UNIT_SHOW_TIMEOUT_S)
        if result.returncode != 0:
            return f"{self.unit} is unavailable"
        if f"path={self.sunshine_bin}" not in result.stdout:
            return f"{self.unit} no longer starts the expected binary"
        return None

    def _unit_state(self) -> str:
        result = self.runner([SYSTEMCTL, "--user", "is-active", self.unit],
                             SUNSHINE_STATUS_TIMEOUT_S)
        text = (result.stdout or "").strip()
        if text in KNOWN_UNIT_STATES:
            return text
        return "inactive" if result.returncode == 3 else "unknown"

    def _sessions(self) -> int | None:
        return count_sunshine_sessions(self.proc_root)

    def probe(self) -> dict:
        state = self._unit_state()
        if state == "unknown":
            return {"running": False, "busy": True, "sessions": 1,
                    "unknown": True}
        if state != "active":
            return {"running": False, "busy": False, "sessions": 0,
                    "unknown": False}
        sessions = self._sessions()
        if sessions is None:
            return {"running": True, "busy": True, "sessions": 1,
                    "unknown": True}
        return {"running": True, "busy": sessions > 0,
                "sessions": sessions, "unknown": False}

    def prepare_release(self, app_id: str) -> str:
        if app_id != self.app_id or self._unit_problem():
            return ""
        if self._unit_state() != "active":
            return ""
        sessions = self._sessions()
        if sessions is None or sessions > 0:
            return ""
        return "sunshine-stop"

    def confirm_release(self, app_id: str, token: str) -> bool:
        if app_id != self.app_id or token != "sunshine-stop":
            return False
        # Recheck immediately before the unit stop: a client that appeared
        # after prepare must win. This is the no-blind-close guard.
        sessions = self._sessions()
        if sessions is None or sessions > 0:
            return False
        result = self.runner([SYSTEMCTL, "--user", "stop", self.unit],
                             SUNSHINE_STOP_TIMEOUT_S)
        if result.returncode != 0:
            return False

        def stopped() -> bool:
            return self._unit_state() == "inactive"

        return _wait(stopped, SUNSHINE_STOP_WAIT_S, self.clock, self.sleep)

    def restore(self, app_id: str) -> bool:
        if app_id != self.app_id or self._unit_problem():
            return False
        result = self.runner([SYSTEMCTL, "--user", "start", self.unit],
                             SUNSHINE_START_TIMEOUT_S)
        if result.returncode != 0:
            return False

        def ready() -> bool:
            return (self._unit_state() == "active"
                    and sunshine_listening(self.proc_root))

        return _wait(ready, SUNSHINE_READY_WAIT_S, self.clock, self.sleep)


if __name__ == "__main__":
    print(json.dumps({
        "hex": {"unit": HEX_UNIT, "binary": HEX_BIN,
                "sessions": "hex status --json (meeting/capture/busy)"},
        "sunshine": {"unit": SUNSHINE_UNIT, "binary": SUNSHINE_BIN,
                     "sessions": "established /proc/net/tcp* on "
                                 + "/".join(map(str, SUNSHINE_MOONLIGHT_PORTS))},
    }, indent=1))

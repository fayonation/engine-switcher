#!/usr/bin/python3
"""One exclusive GPU transition gate shared by every managed producer.

`local-model` holds it while it stops/starts models. The media wrappers hold it
from before they submit a render until the job is finished, so a chat load can
never slip in between "the card looks idle" and "the render has allocated".

flock is released by the kernel when the holder dies, so there is no stale
lock to clean up. Holder metadata is informational only; authority is flock.
"""
from __future__ import annotations

import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

STATE = Path.home() / ".local/state/local-model"
LOCK = STATE / "gpu-gate.lock"
INFO = STATE / "gpu-gate.json"


class Busy(RuntimeError):
    pass


def _write_info(purpose: str, pid: int, started: float) -> None:
    try:
        INFO.parent.mkdir(parents=True, exist_ok=True)
        temporary = INFO.with_suffix(".tmp")
        temporary.write_text(json.dumps({"pid": pid, "purpose": purpose,
                                         "started": started}))
        os.replace(temporary, INFO)
    except OSError:
        pass


def holder() -> dict | None:
    """Who holds the gate right now, if anyone (read-only, best effort)."""
    try:
        fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            try:
                info = json.loads(INFO.read_text())
            except (OSError, ValueError):
                info = {}
            if isinstance(info, dict):
                info["age_s"] = round(time.time() - float(info.get("started") or 0), 1)
                return info
            return {"purpose": "unknown"}
        fcntl.flock(fd, fcntl.LOCK_UN)
        return None
    finally:
        os.close(fd)


@contextmanager
def hold(purpose: str, wait_s: float = 0.0):
    """Exclusive gate. Raises Busy with the current holder after wait_s."""
    STATE.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + max(0.0, wait_s)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    other = holder() or {}
                    raise Busy(f"GPU is busy with {other.get('purpose', 'another task')}")
                time.sleep(0.2)
        _write_info(purpose, os.getpid(), time.time())
        try:
            yield
        finally:
            _write_info("released", 0, 0)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


if __name__ == "__main__":
    print(json.dumps(holder() or {"free": True}))

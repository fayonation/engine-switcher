#!/usr/bin/python3
"""Persisted deferred-load tickets.

A ticket is a request the controller could not start yet (a visual engine was
busy, or memory was short). `local-model queue run` (a user timer) retries the
oldest eligible ticket through the ordinary, guarded switch/add path, so every
safety check still applies. Pure helpers; no service calls here.
"""
from __future__ import annotations

import json
import os
import secrets
import tempfile
import time
from pathlib import Path

STATE_DIR = Path.home() / ".local/state/local-model"
QUEUE_PATH = STATE_DIR / "queue.json"
MODES = ("switch", "add")
PRIORITIES = ("interactive", "normal", "background")
RANKS = {"interactive": 0, "normal": 1, "background": 2}
TTL_S = 6 * 3600
MAX_TICKETS = 32
# A running ticket is only as trustworthy as the process that owns it. The pid
# alone is not an identity: a dead runner's pid can be reused by an unrelated
# process. Every running ticket therefore also records the pid's kernel start
# time and the boot id (see runner_identity).
RUNNING_GRACE_S = 60
RUNNING_TTL_S = 30 * 60


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and abs(value) < 1e10 else None


def _integer(value) -> int | None:
    """Kernel tick counters are not timestamps; do not bound them at 1e10."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if 0 < value < 2**53 else None


def _now(value) -> float:
    stamp = _number(value)
    return time.time() if stamp is None else stamp


def _valid(ticket) -> bool:
    return (isinstance(ticket, dict)
            and isinstance(ticket.get("id"), str) and ticket["id"]
            and isinstance(ticket.get("model"), str) and ticket["model"]
            and isinstance(ticket.get("mode"), str) and ticket["mode"] in MODES
            and isinstance(ticket.get("priority"), str) and ticket["priority"] in PRIORITIES
            and isinstance(ticket.get("status"), str)
            and ticket["status"] in {"queued", "running", "completed", "failed", "expired"}
            and _number(ticket.get("created")) is not None
            and _number(ticket.get("expires")) is not None)


def boot_id() -> str | None:
    """Identity of this boot; a different id means every recorded pid is gone."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def proc_start(pid) -> int | None:
    """Kernel start time of `pid` (/proc/<pid>/stat field 22), or None if gone.

    Comparing this value with the one recorded by mark_running distinguishes a
    live runner from an unrelated process that later reused the same pid.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_text()
        tail = raw[raw.rindex(")") + 2:].split()
        return int(tail[19])
    except (OSError, ValueError, IndexError):
        return None


def runner_identity(pid=None) -> dict:
    """Owner identity stored on a running ticket. Best effort by design."""
    target = pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 \
        else os.getpid()
    return {"runner": target, "runner_start": proc_start(target),
            "runner_boot": boot_id()}


def _runner_state(ticket) -> str:
    """'alive', 'gone' or 'unknown' for the process recorded on a ticket.

    Unknown means the ticket does not carry enough verified identity; callers
    must then fall back to the hard lease TTL instead of trusting the pid.
    """
    pid = ticket.get("runner")
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return "unknown"
    recorded_boot = ticket.get("runner_boot")
    current_boot = boot_id()
    if recorded_boot and current_boot and recorded_boot != current_boot:
        return "gone"
    current_start = proc_start(pid)
    if current_start is None:
        return "gone"
    recorded_start = _integer(ticket.get("runner_start"))
    if recorded_start is None:
        return "unknown"
    return "alive" if recorded_start == current_start else "gone"


def _reclaim_running(rows: list[dict], now: float) -> None:
    """Fail stale running tickets in place. Never re-queues (no blind replay)."""
    for ticket in rows:
        if ticket.get("status") != "running":
            continue
        started = _number(ticket.get("started")) or ticket["created"]
        state = _runner_state(ticket)
        if state == "gone" and now - started >= RUNNING_GRACE_S:
            ticket.update(
                status="failed", finished=now,
                detail="runner stopped before reporting; outcome unverified and not replayed")
        elif now - started > RUNNING_TTL_S:
            ticket.update(
                status="failed", finished=now,
                detail="running lease expired; outcome unverified and not replayed")


def _quarantine(path: Path) -> None:
    """Keep a malformed queue file as evidence instead of overwriting it."""
    target = path.with_name(f"{path.name}.corrupt-{time.time_ns()}")
    os.replace(path, target)
    if not target.is_symlink():
        os.chmod(target, 0o600)


def load(path: Path | None = None) -> list[dict]:
    """Every well-formed ticket; a malformed file is quarantined, never reused.

    Missing means no tickets. Propagate I/O errors so a read-modify-write
    cannot overwrite unread tickets. Malformed input is preserved as
    `<name>.corrupt-<ns>` so the next save cannot silently destroy it.
    """
    target = path or QUEUE_PATH
    try:
        raw = json.loads(target.read_text())
    except FileNotFoundError:
        return []
    except ValueError:
        _quarantine(target)
        return []
    rows = raw.get("tickets") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not all(_valid(row) for row in rows):
        _quarantine(target)
        return []
    return [dict(row) for row in rows]


def save(tickets: list[dict], path: Path | None = None) -> None:
    """Atomic write with owner-only permissions."""
    target = path or QUEUE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".queue-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump({"schema": 1, "tickets": tickets}, handle, indent=1)
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def add(tickets, model, mode, priority="normal", note="", now=None):
    """Insert/replace one ticket for this model+mode; returns (tickets, ticket)."""
    if mode not in MODES or priority not in PRIORITIES or not isinstance(model, str) or not model:
        raise ValueError("bad ticket")
    now = _now(now)
    rows = [dict(t) for t in tickets if _valid(t)]
    # A dead runner must never block a new request by deduplicating against a
    # running ticket that is already gone.
    _reclaim_running(rows, now)
    if any(t["model"] == model and t["mode"] == mode and t["status"] in {"queued", "running"}
           for t in rows):
        existing = next(t for t in rows if t["model"] == model and t["mode"] == mode
                        and t["status"] in {"queued", "running"})
        return rows, dict(existing)
    ticket = {"id": secrets.token_hex(6), "model": model, "mode": mode,
              "priority": priority, "note": str(note)[:200], "status": "queued",
              "created": now, "expires": now + TTL_S, "finished": None, "detail": ""}
    rows.append(ticket)
    queued = [t for t in rows if t["status"] == "queued"]
    if len(queued) > MAX_TICKETS:
        for old in sorted(queued, key=lambda t: t["created"])[:len(queued) - MAX_TICKETS]:
            old.update(status="expired", finished=now, detail="queue full")
    return rows, dict(ticket)


def active(tickets, now=None) -> list[dict]:
    now = _now(now)
    return [dict(t) for t in tickets if _valid(t)
            and t["status"] == "queued" and t["expires"] > now]


def expire(tickets, now=None) -> list[dict]:
    """Mark stale queued tickets expired and reclaim abandoned running ones.

    A running ticket is failed, never re-queued: the old runner may have
    submitted work before it vanished, and replaying that is not safe.
    """
    now = _now(now)
    rows = [dict(t) for t in tickets if _valid(t)]
    for t in rows:
        if t["status"] == "queued" and t["expires"] <= now:
            t.update(status="expired", finished=now, detail="expired before it could run")
    _reclaim_running(rows, now)
    return rows


def next_ticket(tickets, now=None) -> dict | None:
    """Highest priority, FIFO, with one level of aging per 15 idle minutes."""
    now = _now(now)
    best = None
    for t in active(tickets, now):
        boost = int(max(0.0, now - t["created"]) // 900)
        rank = max(0, RANKS[t["priority"]] - boost)
        key = (rank, t["created"], t["id"])
        if best is None or key < best[0]:
            best = (key, t)
    return best[1] if best else None


def finish(tickets, ticket_id, ok, detail="", now=None) -> list[dict]:
    """Terminal transition; an already-terminal ticket is never re-run."""
    now = _now(now)
    rows = [dict(t) for t in tickets if _valid(t)]
    for t in rows:
        if t["id"] == ticket_id and t["status"] in {"queued", "running"}:
            t.update(status="completed" if ok else "failed", finished=now,
                     detail=str(detail)[:400])
    return rows


def mark_running(tickets, ticket_id, pid=None, now=None) -> list[dict]:
    """Record the owning process and a verifiable identity, not just a pid."""
    now = _now(now)
    rows = [dict(t) for t in tickets if _valid(t)]
    identity = runner_identity(pid)
    for t in rows:
        if t["id"] == ticket_id and t["status"] == "queued":
            t.update(status="running", detail="started", started=now, **identity)
    return rows


def cancel(tickets, ticket_id=None, now=None) -> tuple[list[dict], list[str], list[str]]:
    """Cancel queued loads only; return (rows, cancelled, refused_running).

    A load already running is inside the guarded switch; flipping its ticket
    would only make the controller claim a cancellation it cannot perform. It
    is left running and reported. Callers must persist the returned rows.
    """
    now = _now(now)
    rows = [dict(t) for t in tickets if _valid(t)]
    cancelled, running = [], []
    for t in rows:
        if t["status"] not in {"queued", "running"}:
            continue
        if ticket_id is not None and t["id"] != ticket_id:
            continue
        if t["status"] == "running":
            running.append(t["id"])
            continue
        t.update(status="expired", finished=now, detail="cancelled by owner")
        cancelled.append(t["id"])
    return rows, cancelled, running


def summary(tickets, now=None) -> list[str]:
    """Compact one-line rows for the tray and the widget."""
    now = _now(now)
    out = []
    for t in tickets:
        if not _valid(t) or t["status"] not in {"queued", "running"}:
            continue
        wait = int(max(0.0, (t.get("finished") or now) - t["created"])) // 60
        why = t.get("detail") or t.get("note") or ""
        out.append(f'{t["model"]} · {t["mode"]} · {t["priority"]} · waiting {wait}m'
                   + (f" · {why}" if why else ""))
    return out


if __name__ == "__main__":
    sample = [{"id": "aaa", "model": "m", "mode": "switch", "priority": "normal",
               "status": "queued", "created": 1000.0, "expires": 999999.0}]
    rows, ticket = add(sample, "n", "add", "interactive", "busy", now=1000.0)
    assert len(rows) == 2 and next_ticket(rows, 1001.0)["model"] == "n"
    rows, again = add(rows, "n", "add", "interactive", "busy", now=1002.0)
    assert len(rows) == 2 and again["id"] == ticket["id"]
    rows = finish(rows, ticket["id"], True, "loaded", now=1003.0)
    assert [t["id"] for t in active(rows, 1004.0)] == ["aaa"]
    assert finish(rows, ticket["id"], False, now=1005.0)[1]["status"] == "completed"
    assert expire(rows, 1e6)[0]["status"] == "expired"
    print("queued_jobs self-check OK")

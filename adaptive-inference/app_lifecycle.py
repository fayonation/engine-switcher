#!/usr/bin/python3
"""Opt-in idle desktop-app release and restoration (policy + bookkeeping).

The controller keeps every decision and every side effect. This module owns the
hard allowlist, the idle-session policy, the cooldown and manual-override rules,
the failed-load/restart protection and the persisted audit state. It never runs
a command and never sends a signal: the controller registers one adapter per
allowlisted app, and that adapter performs the application's own graceful close
and start.

Controller contract: docs/lifecycle.md.
"""
from __future__ import annotations

import json
import os
import secrets
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA = 1
STATE_PATH = Path.home() / ".local/state/local-model/app-lifecycle.json"
COOLDOWN_S = 180.0
RESTORE_BACKOFF_S = (30.0, 120.0, 600.0)
MAX_RESTORE_ATTEMPTS = 3
ROW_STATUSES = ("idle", "released", "restored", "manual", "quarantined")
ADAPTER_METHODS = ("probe", "prepare_release", "confirm_release", "restore")


@dataclass(frozen=True)
class AppSpec:
    app_id: str
    label: str
    restore_hint: str
    adapter: str = ""
    estimate_mib: int | None = None


# Owner-approved entries only. Adding an app is a reviewed change: it must have
# a graceful close and a non-interactive restore path, its adapter must report
# session and busy state, and it must never be a controller-managed model or
# visual server. There is deliberately no generic process fallback.
ALLOWLIST: dict[str, AppSpec] = {
    "hex": AppSpec("hex", "Hex", "restart hex.service; stored recordings stay on disk", "hex"),
    "sunshine": AppSpec("sunshine", "Sunshine",
                        "restart app-dev.lizardbyte.app.Sunshine.service", "sunshine"),
}


@dataclass(frozen=True)
class Policy:
    enabled: bool = False
    allowlist: frozenset[str] = frozenset()
    cooldown_s: float = COOLDOWN_S
    max_restore_attempts: int = MAX_RESTORE_ATTEMPTS


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if value == value and abs(value) < 1e12 else None


def _now(value) -> float:
    stamp = _number(value)
    return time.time() if stamp is None else stamp


def _count(value) -> int:
    number = _number(value)
    return 0 if number is None else max(0, min(int(number), 100))


def _mib(value) -> int:
    number = _number(value)
    return 0 if number is None or number < 0 else min(int(number), 10**9)


def _age(seconds) -> str:
    seconds = int(max(0.0, float(seconds or 0)))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m"
    return f"{seconds // 3600}h"


def backoff_s(attempts: int) -> float:
    """Delay after the Nth failed restore; the last value repeats."""
    index = min(max(0, int(attempts) - 1), len(RESTORE_BACKOFF_S) - 1)
    return RESTORE_BACKOFF_S[index]


def _ok(value) -> bool:
    return value is True or (isinstance(value, dict) and value.get("ok") is True)


def _measure(measure_free_mib) -> int | None:
    if measure_free_mib is None:
        return None
    try:
        value = measure_free_mib()
    except Exception:
        return None
    number = _number(value)
    return None if number is None else max(0, int(number))


def new_state() -> dict:
    return {"schema": SCHEMA, "apps": {}, "groups": {}, "updated": None}


def _blank_row() -> dict:
    return {"status": "idle", "released_at": None, "restored_at": None,
            "group": None, "attempts": 0, "next_restore_at": None,
            "manual_at": None, "last_error": ""}


def _clean_row(row: dict) -> dict:
    status = row.get("status")
    return {"status": status if status in ROW_STATUSES else "idle",
            "released_at": _number(row.get("released_at")),
            "restored_at": _number(row.get("restored_at")),
            "group": row.get("group") if isinstance(row.get("group"), str) else None,
            "attempts": _count(row.get("attempts")),
            "next_restore_at": _number(row.get("next_restore_at")),
            "manual_at": _number(row.get("manual_at")),
            "last_error": str(row.get("last_error") or "")[:300]}


def _clean_group(group: dict) -> dict:
    apps = group.get("apps")
    return {"created": _number(group.get("created")),
            "reason": str(group.get("reason") or "")[:200],
            "required_mib": _mib(group.get("required_mib")),
            "before_free_mib": _number(group.get("before_free_mib")),
            "after_free_mib": _number(group.get("after_free_mib")),
            "reclaimed_mib": _number(group.get("reclaimed_mib")),
            "shortfall": group.get("shortfall") if isinstance(group.get("shortfall"), bool) else None,
            "apps": [a for a in apps if isinstance(a, str)] if isinstance(apps, list) else [],
            "status": str(group.get("status") or "released")[:40],
            "cause": str(group.get("cause") or "")[:200],
            "cooldown_s": _number(group.get("cooldown_s")) or COOLDOWN_S,
            "max_restore_attempts": _count(group.get("max_restore_attempts")) or MAX_RESTORE_ATTEMPTS,
            "cancelled_at": _number(group.get("cancelled_at")),
            "last_restore": _number(group.get("last_restore")),
            "restored_free_mib": _number(group.get("restored_free_mib"))}


def load(path: Path | str | None = None) -> dict:
    """Every well-formed row; a missing or corrupt file means empty state."""
    try:
        raw = json.loads((Path(path) if path else STATE_PATH).read_text())
    except (OSError, ValueError):
        return new_state()
    if not isinstance(raw, dict) or raw.get("schema") != SCHEMA:
        return new_state()
    state = new_state()
    apps = raw.get("apps")
    if isinstance(apps, dict):
        for app_id, row in apps.items():
            if app_id in ALLOWLIST and isinstance(row, dict):
                state["apps"][app_id] = _clean_row(row)
    groups = raw.get("groups")
    if isinstance(groups, dict):
        for group_id, group in groups.items():
            if isinstance(group_id, str) and isinstance(group, dict):
                state["groups"][group_id] = _clean_group(group)
    return state


def save(state: dict, path: Path | str | None = None) -> None:
    """Atomic write with owner-only permissions."""
    target = Path(path) if path else STATE_PATH
    state["schema"] = SCHEMA
    state["updated"] = time.time()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=target.parent, prefix=".app-lifecycle-",
                                     suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(state, handle, indent=1, sort_keys=True)
        os.chmod(temporary, 0o600)
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _view(state: dict, app_id: str) -> dict:
    """A row for reading; never creates or mutates state."""
    row = (state.get("apps") or {}).get(app_id)
    return dict(_blank_row(), **row) if isinstance(row, dict) else _blank_row()


def _row(state: dict, app_id: str) -> dict:
    """A row for writing; creates a normalized row when absent."""
    apps = state.setdefault("apps", {})
    row = apps.get(app_id)
    if not isinstance(row, dict):
        row = _blank_row()
        apps[app_id] = row
    for key, value in _blank_row().items():
        row.setdefault(key, value)
    return row


def adapter_problem(adapter) -> str | None:
    """The adapter contract; any missing capability refuses the app."""
    if adapter is None:
        return "no adapter registered"
    missing = [name for name in ADAPTER_METHODS
               if not callable(getattr(adapter, name, None))]
    return "adapter lacks " + ", ".join(missing) if missing else None


def collect_probes(policy: Policy, adapters: dict) -> dict:
    """Read-only probes; an adapter error becomes unreadable, never consent."""
    probes = {}
    adapters = adapters if isinstance(adapters, dict) else {}
    for app_id in sorted(getattr(policy, "allowlist", frozenset()) or frozenset()):
        if app_id not in ALLOWLIST:
            continue
        adapter = adapters.get(app_id)
        if adapter_problem(adapter):
            probes[app_id] = None
            continue
        try:
            probes[app_id] = adapter.probe()
        except Exception:
            probes[app_id] = None
    return probes


def probe_blockers(probe) -> list[str]:
    """Why this probe is not proof of an idle, safe-to-close app."""
    if not isinstance(probe, dict):
        return ["state unreadable"]
    missing = sorted({"running", "busy", "sessions"} - set(probe))
    if missing:
        return ["state incomplete (" + ", ".join(missing) + ")"]
    if probe.get("unknown"):
        return ["state unverified"]
    if not probe.get("running"):
        return ["not running"]
    reasons = []
    sessions = probe.get("sessions")
    if isinstance(sessions, bool):
        if sessions:
            reasons.append("session state unknown")
    elif isinstance(sessions, (int, float)):
        if sessions > 0:
            reasons.append(f"{int(sessions)} active session(s)")
    elif isinstance(sessions, (list, tuple, set)):
        if sessions:
            reasons.append(f"{len(sessions)} active session(s)")
    elif sessions:
        reasons.append("session state unknown")
    for key, phrase in (("busy", "busy"), ("unsaved", "unsaved work"),
                        ("pinned", "pinned workload"),
                        ("requesting", "app is requesting work"),
                        ("capture", "capture or meeting active"),
                        ("managed", "controller-managed; use its managed release path")):
        if probe.get(key):
            reasons.append(phrase)
    return reasons


def release_context_blockers(context: dict | None) -> list[str]:
    context = context or {}
    reasons = []
    held = context.get("gpu_holder")
    if held:
        purpose = held.get("purpose") if isinstance(held, dict) else str(held)
        reasons.append("GPU busy with " + str(purpose or "another task"))
    if context.get("admission_busy"):
        reasons.append("inference or admission is busy")
    if context.get("capture_active"):
        reasons.append("capture or meeting active")
    return reasons


def restore_context_blockers(context: dict | None) -> list[str]:
    context = context or {}
    reasons = release_context_blockers(context)
    if context.get("target_active"):
        reasons.append("the requested workload is using the memory")
    return reasons


def _row_release_blockers(row: dict, policy: Policy, now: float) -> list[str]:
    status = row.get("status")
    if status == "released":
        return ["already released by this controller"]
    if status == "quarantined":
        return ["restart kept failing; owner action required"]
    if status == "manual":
        return ["manual change; leave it alone until cleared"]
    restored_at = row.get("restored_at")
    if restored_at is not None:
        ready = restored_at + float(getattr(policy, "cooldown_s", COOLDOWN_S) or 0)
        if now < ready:
            return [f"cooling down after restart ({_age(ready - now)} left)"]
    return []


def _decision(allowed: bool, apps, skipped, reasons, required_mib: int,
              estimated_mib, trial: bool, now: float, notes=None) -> dict:
    return {"allowed": allowed, "apps": list(apps), "skipped": skipped,
            "reasons": list(reasons), "notes": list(notes or []),
            "required_mib": required_mib, "estimated_mib": estimated_mib,
            "trial": trial, "now": now}


def plan_release(state: dict, policy: Policy, probes: dict, adapters: dict,
                 required_mib=0, context: dict | None = None, now=None) -> dict:
    """Decide whether releasing idle allowlisted apps is safe right now.

    Returns a JSON-ready plan. `allowed` is the only release consent; skipped
    apps carry human-readable reasons. A trial plan (unknown or short estimate)
    is still allowed because the release result is measured afterwards.
    """
    now = _now(now)
    probes = probes if isinstance(probes, dict) else {}
    adapters = adapters if isinstance(adapters, dict) else {}
    wanted = _mib(required_mib)
    if not getattr(policy, "enabled", False):
        return _decision(False, [], [], ["idle app release is disabled"], wanted,
                         None, False, now)
    allowlist = getattr(policy, "allowlist", frozenset()) or frozenset()
    planned, skipped, reasons, notes = [], [], [], []
    for app_id in sorted(set(allowlist) - set(ALLOWLIST)):
        skipped.append({"app": app_id, "reasons": ["not an allowlisted app"]})
    apps = sorted(set(allowlist) & set(ALLOWLIST))
    if not apps:
        reasons.append("no allowlisted apps are configured")
    reasons.extend(release_context_blockers(context))
    for app_id in apps:
        why = list(_row_release_blockers(_view(state, app_id), policy, now))
        problem = adapter_problem(adapters.get(app_id))
        if problem:
            why.append(problem)
        why.extend(probe_blockers(probes.get(app_id)))
        if why:
            skipped.append({"app": app_id, "reasons": why})
        else:
            planned.append(app_id)
    estimated = None
    if planned:
        values = [ALLOWLIST[app_id].estimate_mib for app_id in planned]
        if all(isinstance(value, int) and not isinstance(value, bool) for value in values):
            estimated = sum(values)
    trial = False
    if planned and wanted:
        if estimated is None:
            trial = True
            notes.append("reclaim is unmeasured; verify the actual memory delta")
        elif estimated < wanted:
            trial = True
            notes.append(f"estimated reclaim {estimated} MiB is short of {wanted} MiB")
    return _decision(bool(planned) and not reasons, planned, skipped, reasons,
                     wanted, estimated, trial, now, notes)


def release(state: dict, policy: Policy, plan: dict, adapters: dict,
            measure_free_mib=None, now=None, group_id=None, reason="") -> dict:
    """Perform a plan's two-phase adapter releases and record one group.

    `prepare_release(app)` returns an app-specific token; `confirm_release(app,
    token)` must return True before the app counts as released. A missing token,
    a failed confirmation or an adapter error releases nothing for that app.
    """
    now = _now(now)
    empty = {"ok": False, "group": None, "released": [], "skipped": [],
             "reclaimed_mib": None, "shortfall": None,
             "before_free_mib": None, "after_free_mib": None, "reasons": []}
    if not getattr(policy, "enabled", False):
        return dict(empty, reasons=["idle app release is disabled"])
    if not isinstance(plan, dict) or not plan.get("allowed"):
        return dict(empty, reasons=["release plan is not allowed"])
    allowlist = getattr(policy, "allowlist", frozenset()) or frozenset()
    apps = [app_id for app_id in plan.get("apps") or []
            if app_id in ALLOWLIST and app_id in allowlist]
    if not apps:
        return dict(empty, reasons=["plan has no allowlisted apps"])
    if isinstance(group_id, str) and group_id.strip() \
            and group_id.strip() in (state.get("groups") or {}):
        return dict(empty, reasons=["release group already exists"])
    adapters = adapters if isinstance(adapters, dict) else {}
    before = _measure(measure_free_mib)
    released, skipped = [], []
    for app_id in apps:
        row = _view(state, app_id)
        if row["status"] not in ("idle", "restored"):
            skipped.append({"app": app_id,
                            "reasons": [f"state changed to {row['status']}"]})
            continue
        adapter = adapters.get(app_id)
        problem = adapter_problem(adapter)
        if problem:
            skipped.append({"app": app_id, "reasons": [problem]})
            continue
        try:
            fresh = adapter.probe()
        except Exception as error:
            skipped.append({"app": app_id,
                            "reasons": ["release recheck failed: " + str(error)[:120]]})
            continue
        recheck = probe_blockers(fresh)
        if recheck:
            skipped.append({"app": app_id,
                            "reasons": ["release recheck: " + item for item in recheck]})
            continue
        try:
            token = adapter.prepare_release(app_id)
        except Exception as error:
            skipped.append({"app": app_id,
                            "reasons": ["prepare failed: " + str(error)[:120]]})
            continue
        if not isinstance(token, str) or not token.strip():
            skipped.append({"app": app_id,
                            "reasons": ["adapter did not prepare a release token"]})
            continue
        try:
            confirmed = adapter.confirm_release(app_id, token)
        except Exception as error:
            skipped.append({"app": app_id,
                            "reasons": ["confirm failed: " + str(error)[:120]]})
            continue
        if not _ok(confirmed):
            skipped.append({"app": app_id, "reasons": ["release was not confirmed"]})
            continue
        released.append(app_id)
    after = _measure(measure_free_mib) if released else before
    if not released:
        return dict(empty, skipped=skipped, before_free_mib=before,
                    after_free_mib=after,
                    reasons=["no allowlisted app could be released safely"])
    reclaimed = None
    if before is not None and after is not None:
        reclaimed = max(0, int(after) - int(before))
    wanted = _mib(plan.get("required_mib"))
    shortfall = None
    if wanted and reclaimed is not None:
        shortfall = reclaimed < wanted
    gid = (group_id.strip()[:64] if isinstance(group_id, str) and group_id.strip()
           else secrets.token_hex(6))
    group = {"created": now, "reason": str(reason)[:200], "required_mib": wanted,
             "before_free_mib": before, "after_free_mib": after,
             "reclaimed_mib": reclaimed, "shortfall": shortfall,
             "apps": list(released), "status": "released", "cause": "",
             "cooldown_s": float(getattr(policy, "cooldown_s", COOLDOWN_S) or 0),
             "max_restore_attempts": max(1, _count(getattr(
                 policy, "max_restore_attempts", MAX_RESTORE_ATTEMPTS))
                 or MAX_RESTORE_ATTEMPTS),
             "cancelled_at": None, "last_restore": None,
             "restored_free_mib": None}
    state.setdefault("groups", {})[gid] = group
    for app_id in released:
        _row(state, app_id).update(status="released", released_at=now, group=gid,
                                   attempts=0, next_restore_at=None, last_error="")
    return {"ok": True, "group": gid, "released": released, "skipped": skipped,
            "reclaimed_mib": reclaimed, "shortfall": shortfall,
            "before_free_mib": before, "after_free_mib": after,
            "reasons": []}


def restore(state: dict, group_id, adapters: dict, context: dict | None = None,
            now=None, force=False, measure_free_mib=None) -> dict:
    """Restore only apps this group released, with cooldown and backoff.

    Deferred while the target workload is active or the GPU gate is held,
    unless `force` (used after a failed load or an owner cancel). Manual changes
    and quarantine always win; repeated failures stop after the group's limit.
    """
    now = _now(now)
    groups = state.get("groups")
    group = groups.get(group_id) if isinstance(groups, dict) and isinstance(group_id, str) else None
    base = {"group": group_id, "restored": [], "skipped": [], "deferred": [],
            "failed": [], "reasons": []}
    if not isinstance(group, dict):
        return dict(base, status="unknown", reasons=["no such release group"])
    adapters = adapters if isinstance(adapters, dict) else {}
    max_attempts = max(1, _count(group.get("max_restore_attempts"))
                       or MAX_RESTORE_ATTEMPTS)
    if not force:
        blockers = restore_context_blockers(context)
        if blockers:
            group["status"] = "deferred"
            group["last_restore"] = now
            return dict(base, status="deferred", reasons=blockers)
    restored, skipped, deferred, failed = [], [], [], []
    for app_id in group.get("apps") or []:
        if not isinstance(app_id, str):
            continue
        if app_id not in ALLOWLIST:
            skipped.append({"app": app_id, "reasons": ["not an allowlisted app"]})
            continue
        row = _view(state, app_id)
        if row["status"] == "quarantined":
            skipped.append({"app": app_id,
                            "reasons": ["restart kept failing; owner action required"]})
            continue
        if row["status"] == "manual" or row["manual_at"] is not None:
            live = _row(state, app_id)
            live["status"] = "manual"
            live["next_restore_at"] = None
            skipped.append({"app": app_id,
                            "reasons": ["manual change; leaving it alone"]})
            continue
        if row["status"] != "released" or row["group"] != group_id:
            skipped.append({"app": app_id, "reasons": ["not released by this group"]})
            continue
        attempts = _count(row.get("attempts"))
        if attempts >= max_attempts:
            _row(state, app_id)["status"] = "quarantined"
            skipped.append({"app": app_id,
                            "reasons": ["restart kept failing; owner action required"]})
            continue
        retry_at = row.get("next_restore_at")
        if not force and retry_at is not None and now < retry_at:
            deferred.append({"app": app_id, "retry_in_s": int(retry_at - now)})
            continue
        detail = ""
        outcome = False
        problem = adapter_problem(adapters.get(app_id))
        if problem:
            detail = problem
        else:
            try:
                outcome = _ok(adapters[app_id].restore(app_id))
            except Exception as error:
                detail = str(error)[:200] or error.__class__.__name__
        if outcome:
            live = _row(state, app_id)
            live.update(status="restored", restored_at=now, group=None,
                        attempts=0, next_restore_at=None, last_error="")
            restored.append(app_id)
            continue
        attempts += 1
        live = _row(state, app_id)
        live["attempts"] = attempts
        live["last_error"] = (detail or "adapter restore was not confirmed")[:300]
        if attempts >= max_attempts:
            live["status"] = "quarantined"
            live["next_restore_at"] = None
        else:
            live["next_restore_at"] = now + backoff_s(attempts)
        failed.append({"app": app_id, "attempt": attempts,
                       "error": live["last_error"],
                       "retry_in_s": None if live["status"] == "quarantined"
                       else int(live["next_restore_at"] - now)})
    if failed:
        status = "partial" if restored else "failed_restore"
    elif deferred:
        status = "deferred"
    elif restored:
        status = "restored"
    elif skipped and all("manual" in " ".join(item["reasons"]) for item in skipped):
        status = "manual"
    else:
        status = "restored"
    group["status"] = status
    group["last_restore"] = now
    group["restored_free_mib"] = _measure(measure_free_mib)
    return dict(base, status=status, restored=restored, skipped=skipped,
                deferred=deferred, failed=failed)


def handle_load_failed(state: dict, group_id, adapters: dict, now=None,
                       measure_free_mib=None) -> dict:
    """The requested load failed: give the closed apps back immediately."""
    group = (state.get("groups") or {}).get(group_id)
    if isinstance(group, dict):
        group["cause"] = "load failed; restoring what this request closed"
    return restore(state, group_id, adapters, context={}, now=now, force=True,
                   measure_free_mib=measure_free_mib)


def cancel(state: dict, group_id, adapters: dict, now=None,
           measure_free_mib=None) -> dict:
    """Owner cancelled the request: restore everything this group closed."""
    now = _now(now)
    group = (state.get("groups") or {}).get(group_id)
    if isinstance(group, dict):
        group["cancelled_at"] = now
        group["cause"] = "cancelled; restoring what this request closed"
    result = restore(state, group_id, adapters, context={}, now=now, force=True,
                     measure_free_mib=measure_free_mib)
    result["cancelled"] = isinstance(group, dict)
    return result


def note_manual_change(state: dict, app_id: str, now=None, action="changed") -> dict:
    """The owner touched this app: never auto-restore or auto-release it."""
    now = _now(now)
    if app_id not in ALLOWLIST:
        return {"app": app_id, "ok": False, "reason": "not an allowlisted app"}
    row = _row(state, app_id)
    previous = row["status"]
    row.update(status="manual", manual_at=now, next_restore_at=None, last_error="")
    return {"app": app_id, "ok": True, "previous": previous,
            "action": str(action)[:80]}


def clear_manual(state: dict, app_id: str, now=None) -> dict:
    """Owner explicitly returns this app to controller policy."""
    now = _now(now)
    if app_id not in ALLOWLIST:
        return {"app": app_id, "ok": False, "reason": "not an allowlisted app"}
    row = _row(state, app_id)
    row.update(status="idle", manual_at=None, next_restore_at=None,
               attempts=0, last_error="")
    return {"app": app_id, "ok": True, "now": now}


def clear_quarantine(state: dict, app_id: str, now=None) -> dict:
    """Owner explicitly clears restart protection after fixing the app."""
    now = _now(now)
    if app_id not in ALLOWLIST:
        return {"app": app_id, "ok": False, "reason": "not an allowlisted app"}
    row = _row(state, app_id)
    if row["status"] == "quarantined":
        row.update(status="idle", attempts=0, next_restore_at=None, last_error="")
    return {"app": app_id, "ok": True, "status": row["status"], "now": now}


def status_lines(state: dict, now=None, limit=5, cooldown_s=COOLDOWN_S) -> list[str]:
    """Bounded, truthful rows for the tray and the widget."""
    now = _now(now)
    ranked = []
    for app_id in sorted(ALLOWLIST):
        row = _view(state, app_id)
        status = row.get("status")
        label = ALLOWLIST[app_id].label
        if status == "released":
            parts = [label, f"released {_age(now - (row['released_at'] or now))} ago"]
            retry_at = row.get("next_restore_at")
            if retry_at is not None and retry_at > now:
                parts.append(f"retry in {_age(retry_at - now)}")
            group = (state.get("groups") or {}).get(row.get("group") or "")
            if isinstance(group, dict) and group.get("shortfall"):
                parts.append("freed less than needed")
            parts.append("restores on demand")
        elif status == "quarantined":
            parts = [label, f"restart failed {row.get('attempts') or 0}x",
                     "owner action required"]
        elif status == "manual":
            parts = [label, "manual change", "not touched until cleared"]
        elif status == "restored":
            restored_at = row.get("restored_at")
            if restored_at is None or now - restored_at >= float(cooldown_s):
                continue
            parts = [label, f"restored {_age(now - restored_at)} ago",
                     "cooling down"]
        else:
            continue
        ranked.append((ROW_STATUSES.index(status), app_id, " · ".join(parts)))
    ranked.sort()
    return [text for _, _, text in ranked[:max(1, int(limit))]]


if __name__ == "__main__":
    policy = Policy(enabled=True, allowlist=frozenset({"hex"}))
    state = new_state()
    print(json.dumps({"allowlist": {key: spec.label for key, spec in ALLOWLIST.items()},
                      "policy": {"enabled": policy.enabled,
                                 "allowlist": sorted(policy.allowlist)},
                      "status": status_lines(state)}, indent=1))

#!/usr/bin/python3
"""Controller-side integration for opt-in idle Hex release and restoration.

Only Hex is eligible. Sunshine is deliberately absent: its unit stop has no
native session guarantee, so this layer never automates it.

Opt-in is one explicit file, disabled unless it exists, is not group/other
writable, and says `{"enabled": true, "allow": ["hex"]}`:

    ~/.config/local-model/lifecycle.json

The controller calls:

* `guarded_release(...)` before a queued load that is still short of memory,
  only when no managed model is active and Hex probes verified idle.
* `restore_after_transition(...)` after a transition and on the queue timer.
  It restores Hex once the target workload has departed; while a model is
  active or the GPU gate is held it stays deferred. Manual changes and
  quarantine always win, so repeated timer calls cannot cause a restart loop.

All state is the existing app_lifecycle audit file. This module never runs a
command itself; the Hex adapter does, and tests inject a fake adapter.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import app_adapters
import app_lifecycle as life

ALLOWED_APPS = frozenset({"hex"})
DEFAULT_CONFIG = (Path(os.environ.get("XDG_CONFIG_HOME",
                                      Path.home() / ".config"))
                  / "local-model/lifecycle.json")
PENDING_GROUP_STATUSES = {"released", "deferred", "partial", "failed_restore"}


def _hex_only_group(row) -> bool:
    """A group is in scope only when every app in it is Hex."""
    apps = row.get("apps") if isinstance(row, dict) else None
    return (isinstance(apps, list) and bool(apps)
            and all(app == "hex" for app in apps))


@dataclass(frozen=True)
class OptIn:
    enabled: bool
    allowlist: frozenset[str] = frozenset()
    reason: str = ""


def read_opt_in(path: Path | str | None = None) -> OptIn:
    """Read the explicit owner opt-in. Anything doubtful is disabled."""
    target = Path(path) if path else DEFAULT_CONFIG
    try:
        info = target.stat()
        raw = json.loads(target.read_text())
    except OSError:
        return OptIn(False, frozenset(), f"no lifecycle opt-in at {target}")
    except (TypeError, ValueError):
        return OptIn(False, frozenset(), "lifecycle opt-in is not valid JSON")
    if info.st_mode & 0o022:
        return OptIn(False, frozenset(),
                     "lifecycle opt-in is writable by group or others")
    if not isinstance(raw, dict) or raw.get("enabled") is not True:
        return OptIn(False, frozenset(), "lifecycle opt-in is not enabled")
    allow = raw.get("allow", ["hex"])
    if isinstance(allow, str):
        allow = [allow]
    if not isinstance(allow, list) or not all(isinstance(name, str) for name in allow):
        return OptIn(False, frozenset(), "lifecycle opt-in has an invalid allow list")
    requested = set(allow)
    unsupported = sorted(requested - ALLOWED_APPS)
    if unsupported:
        return OptIn(False, frozenset(),
                     "only hex is eligible; refusing opt-in for " + ", ".join(unsupported))
    if "hex" not in requested:
        return OptIn(False, frozenset(), "hex is not in the lifecycle allow list")
    return OptIn(True, frozenset({"hex"}), "enabled for hex")


def _state_path(path: Path | str | None) -> Path:
    return Path(path) if path else life.STATE_PATH


def _adapters(mapping) -> dict:
    if mapping is None:
        return {"hex": app_adapters.HexAdapter()}
    adapter = mapping.get("hex") if isinstance(mapping, dict) else None
    return {"hex": adapter} if adapter is not None else {}


def _policy(opt_in: OptIn) -> life.Policy:
    return life.Policy(enabled=opt_in.enabled, allowlist=opt_in.allowlist)


def _opt_dict(opt_in: OptIn) -> dict:
    return {"enabled": opt_in.enabled, "allowlist": sorted(opt_in.allowlist),
            "reason": opt_in.reason}


def _refused(opt_in: OptIn, reason: str, **extra) -> dict:
    result = {"ok": False, "group": None, "released": [], "skipped": [],
              "reasons": [reason], "notes": [], "opt_in": _opt_dict(opt_in)}
    result.update(extra)
    return result


def _undo_stranded_release(state: dict, opt_in: OptIn, adapters: dict,
                           now: float | None) -> bool:
    """Give Hex back if it stopped but its confirmation never completed."""
    probes = life.collect_probes(_policy(opt_in), adapters)
    probe = probes.get("hex")
    if not isinstance(probe, dict) or probe.get("running"):
        return False
    try:
        return bool(adapters["hex"].restore("hex"))
    except Exception:
        return False


def guarded_release(required_mib, active_models=(), context=None, reason="",
                    config_path=None, state_path=None, adapters=None,
                    measure_free_mib=None, now=None) -> dict:
    """Release Hex only for a measured shortage, with no active managed model.

    Call this before a queued load starts. `active_models` must be the live
    registry residents: a non-empty list (or `None` for unknown) refuses.
    """
    opt_in = read_opt_in(config_path)
    if not opt_in.enabled:
        return _refused(opt_in, opt_in.reason)
    shortfall = int(required_mib or 0)
    if shortfall <= 0:
        return _refused(opt_in, "no measured memory shortage")
    if active_models is None:
        return _refused(opt_in, "managed model state is unknown")
    residents = list(active_models)
    if residents:
        return _refused(opt_in, "a managed model is active; free it before "
                                "closing an app", active_models=residents)
    state = life.load(_state_path(state_path))
    policy = _policy(opt_in)
    adapter_map = _adapters(adapters)
    probes = life.collect_probes(policy, adapter_map)
    plan = life.plan_release(state, policy, probes, adapter_map,
                             required_mib=shortfall, context=context, now=now)
    if not plan["allowed"]:
        return _refused(opt_in, "release plan refused", plan=plan,
                        skipped=plan.get("skipped", []),
                        reasons=plan.get("reasons", []) or ["release plan refused"])
    released = life.release(state, policy, plan, adapter_map,
                            measure_free_mib=measure_free_mib, now=now,
                            reason=reason)
    if released.get("ok"):
        life.save(state, _state_path(state_path))
        return {"ok": True, "group": released["group"],
                "released": released["released"],
                "skipped": released.get("skipped", []),
                "reasons": [], "notes": plan.get("notes", []),
                "reclaimed_mib": released.get("reclaimed_mib"),
                "shortfall": released.get("shortfall"),
                "plan": plan, "opt_in": _opt_dict(opt_in)}
    # A quit can succeed while confirmation times out. Do not strand Hex.
    restored = _undo_stranded_release(state, opt_in, adapter_map, now)
    life.save(state, _state_path(state_path))
    return _refused(opt_in, "Hex release was not confirmed",
                    skipped=released.get("skipped", []), plan=plan,
                    stranded_restored=restored)


def restore_after_transition(active_models=(), context=None, failed=False,
                             group=None, config_path=None, state_path=None,
                             adapters=None, measure_free_mib=None,
                             now=None) -> dict:
    """Restore released apps once the target has departed.

    `active_models` is the live managed-model list; `None` means unknown and
    defers. A non-empty list defers (target still using memory). A failed
    transition with no active model restores immediately. Restores already
    track cooldown, backoff, quarantine and manual changes, so calling this on
    every timer tick is safe and cannot loop.
    """
    opt_in = read_opt_in(config_path)
    state = life.load(_state_path(state_path))
    groups = state.get("groups") if isinstance(state.get("groups"), dict) else {}
    pending = [group_id for group_id, row in groups.items()
               if isinstance(row, dict) and _hex_only_group(row)
               and row.get("status") in PENDING_GROUP_STATUSES]
    if group and group in groups and group not in pending \
            and _hex_only_group(groups[group]):
        pending.append(group)
    if not pending:
        return {"status": "idle", "groups": [], "restored": [],
                "deferred": [], "failed": [], "reasons": [],
                "opt_in": _opt_dict(opt_in)}
    if active_models is None:
        target_active = True
    else:
        target_active = bool(list(active_models))
    restore_context = dict(context or {})
    restore_context["target_active"] = target_active
    if failed and group and isinstance(groups.get(group), dict):
        groups[group]["cause"] = "target transition failed; restoring what this request closed"
    adapter_map = _adapters(adapters)
    results = []
    reasons = []
    if not opt_in.enabled:
        # Disabling opt-in must never leave a previously closed app stranded.
        reasons.append(opt_in.reason + "; restoring previously released apps")
    for group_id in sorted(set(pending)):
        result = life.restore(state, group_id, adapter_map,
                              context=restore_context, now=now,
                              measure_free_mib=measure_free_mib)
        results.append({"group": group_id, "status": result.get("status"),
                        "restored": result.get("restored", []),
                        "skipped": result.get("skipped", []),
                        "deferred": result.get("deferred", []),
                        "failed": result.get("failed", [])})
        reasons.extend(result.get("reasons", []))
    statuses = {item["status"] for item in results}
    if "failed_restore" in statuses or "partial" in statuses:
        status = "failed"
    elif "deferred" in statuses:
        status = "deferred"
    elif all(item["status"] == "restored" for item in results):
        status = "restored"
    elif "manual" in statuses:
        status = "manual"
    else:
        status = "restored"
    hex_row = (state.get("apps") or {}).get("hex") or {}
    if hex_row.get("status") == "quarantined" and status == "restored":
        status = "quarantined"
    life.save(state, _state_path(state_path))
    return {"status": status, "groups": results,
            "restored": [app for item in results for app in item["restored"]],
            "deferred": [app for item in results for app in item["deferred"]],
            "failed": [app for item in results for app in item["failed"]],
            "reasons": reasons, "opt_in": _opt_dict(opt_in)}


def note_manual_change(action="changed", config_path=None, state_path=None,
                       now=None) -> dict:
    """Record that the owner touched Hex; cancels any pending auto-restore."""
    state = life.load(_state_path(state_path))
    result = life.note_manual_change(state, "hex", now=now, action=action)
    life.save(state, _state_path(state_path))
    return result


def clear_manual(config_path=None, state_path=None, now=None) -> dict:
    """Explicit owner action returning Hex to lifecycle policy."""
    state = life.load(_state_path(state_path))
    result = life.clear_manual(state, "hex", now=now)
    life.save(state, _state_path(state_path))
    return result


def clear_quarantine(state_path=None, now=None) -> dict:
    """Explicit owner action after fixing a repeated restore failure."""
    state = life.load(_state_path(state_path))
    result = life.clear_quarantine(state, "hex", now=now)
    life.save(state, _state_path(state_path))
    return result


def cancel(group=None, state_path=None, adapters=None, measure_free_mib=None,
           now=None) -> dict:
    """Owner cancel: restore now, still preserving manual changes."""
    state = life.load(_state_path(state_path))
    groups = state.get("groups") if isinstance(state.get("groups"), dict) else {}
    targets = [group] if group else [
        group_id for group_id, row in groups.items()
        if isinstance(row, dict) and _hex_only_group(row)
        and row.get("status") in PENDING_GROUP_STATUSES]
    if group and group in groups and not _hex_only_group(groups[group]):
        targets = []
    adapter_map = _adapters(adapters)
    results = []
    for group_id in sorted(set(targets)):
        result = life.cancel(state, group_id, adapter_map, now=now,
                             measure_free_mib=measure_free_mib)
        results.append({"group": group_id, "status": result.get("status"),
                        "restored": result.get("restored", []),
                        "failed": result.get("failed", [])})
    if results:
        life.save(state, _state_path(state_path))
    return {"groups": results,
            "restored": [app for item in results for app in item["restored"]],
            "status": ("idle" if not results else
                       "restored" if all(item["status"] == "restored"
                                         for item in results) else "partial")}


def status_lines(state_path=None, now=None, limit=5) -> list[str]:
    """Bounded tray/widget rows; empty when nothing was ever released."""
    try:
        if not _state_path(state_path).exists():
            return []
    except OSError:
        return []
    state = life.load(_state_path(state_path))
    lines = life.status_lines(state, now=now, limit=limit)
    prefix = life.ALLOWLIST["hex"].label + " · "
    return [line for line in lines if line.startswith(prefix)]


def opt_in_status(config_path=None) -> dict:
    opt_in = read_opt_in(config_path)
    return {"enabled": opt_in.enabled, "allowlist": sorted(opt_in.allowlist),
            "reason": opt_in.reason}


if __name__ == "__main__":
    print(json.dumps({"opt_in": opt_in_status()}, indent=1))

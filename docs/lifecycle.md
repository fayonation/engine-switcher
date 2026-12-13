# Idle app release and restoration

`adaptive-inference/app_lifecycle.py` is the opt-in adapter for gracefully
closing an idle allowlisted desktop app so a model load can use its memory, then
reopening only what the controller closed.

It is deliberately **policy and bookkeeping only**. The module never runs a
command and never sends a signal. Each allowlisted app has a controller-side
adapter that performs that application's own graceful close and start.

Status: implemented with fixture tests (`tests/test_app_lifecycle.py`,
`tests/test_app_adapters.py`, `tests/test_lifecycle_control.py`). Release is
disabled by default. The controller integration exposes **only Hex**; Sunshine
has no native session guarantee and is not automated. Real-app close/reopen
remains owner-gated in ES5: this adapter supplies the decisions and protection,
not an automatic desktop killer.

## Safety model

- **Hard allowlist.** `app_lifecycle.ALLOWLIST` is the outer boundary. A policy
  may only narrow it (`Policy.allowlist`); an app id outside the constant is
  skipped as `not an allowlisted app`. Adding an app is a reviewed change: it
  needs a graceful close, a non-interactive restore path and an adapter that
  reports sessions and busy state. The controller integration
  (`lifecycle_control.py`) narrows this to **Hex only**; Sunshine stays
  unwired because its unit stop has no native session guarantee.
- **Opt-in twice.** `Policy.enabled` defaults to `False`, and the allowlist
  defaults to empty. Both must be set explicitly.
- **Two-phase release.** The adapter returns a release token from
  `prepare_release(app)`; `confirm_release(app, token)` must return `True`
  before the app is recorded as released. A missing token or a failed
  confirmation releases nothing for that app. The app is probed again
  immediately before release, so an app that became busy since planning is
  skipped rather than closed.
- **Idle proof, not guesses.** `probe()` must include `running`, `busy` and
  `sessions`. Missing fields, an unknown/unreadable probe, a busy app, any
  session, unsaved work, a pinned workload, an app requesting work, live capture
  or a controller-managed engine all refuse release. Unreadable is never treated
  as consent.
- **Workload context.** A held GPU gate, busy admission/inference or active
  capture blocks release even when the app itself looks idle.
- **Measured, not credited.** Free memory is sampled before and after release.
  A reclaim smaller than the request is recorded as a shortfall; an unknown
  estimate is a trial, not a guaranteed fit. No shared file cache is counted
  twice.
- **Only its own apps.** `restore()` only touches apps recorded in the group it
  is given, and only while their row still says `released` by that group. It
  never restarts something the controller did not close.
- **Cooldown.** After a successful restore the app is not eligible for release
  again until `Policy.cooldown_s` (default 180 s) has elapsed.
- **Restart protection.** Failed restores back off (30 s, 120 s, 600 s) and stop
  after `Policy.max_restore_attempts` (default 3) with status `quarantined`.
  There is no automatic fourth attempt; only `clear_quarantine()` (an owner
  action) re-enables the app.
- **Manual changes win.** `note_manual_change()` records that the owner touched
  an app. Pending restores for it are cancelled, future restores skip it, and
  release is blocked until `clear_manual()`.

## State

Default path: `~/.local/state/local-model/app-lifecycle.json` (owner-only
`0600`, atomic replace). Tests and dry runs pass an explicit path and never use
the real home directory.

```json
{
  "schema": 1,
  "apps": {
    "hex": {"status": "released", "group": "a1b2c3d4e5f6",
            "released_at": 1000.0, "restored_at": null,
            "attempts": 0, "next_restore_at": null,
            "manual_at": null, "last_error": ""}
  },
  "groups": {
    "a1b2c3d4e5f6": {"apps": ["hex"], "status": "released",
                    "before_free_mib": 1000, "after_free_mib": 1600,
                    "reclaimed_mib": 600, "shortfall": false,
                    "required_mib": 500, "cause": "",
                    "max_restore_attempts": 3, "last_restore": null}
  }
}
```

Row statuses: `idle`, `released`, `restored`, `manual`, `quarantined`.
Group statuses: `released`, `restored`, `deferred`, `partial`,
`failed_restore`, `manual`, `unknown` (returned, not persisted).

## Controller integration

Add `adaptive-inference/` to `sys.path` (the controller already does this for
`queued_jobs`), then:

```python
import app_lifecycle as life

state_path = life.STATE_PATH
state = life.load(state_path)
policy = life.Policy(enabled=True, allowlist=frozenset({"hex"}))
adapters = {"hex": HexAdapter()}          # app-native graceful close/start

# 1. Read-only probes and a safe decision before any release.
probes = life.collect_probes(policy, adapters)
plan = life.plan_release(
    state, policy, probes, adapters,
    required_mib=needed_mib,
    context={"gpu_holder": holder, "admission_busy": busy,
             "capture_active": capture},
)
if not plan["allowed"]:
    show(plan["reasons"], plan["skipped"])  # wait; never force a release
    return

# 2. Two-phase release, remembering the audit group.
result = life.release(state, policy, plan, adapters,
                      measure_free_mib=vram_free_mib, reason="load qwen")
life.save(state, state_path)
if not result["ok"]:
    show(result["skipped"])
    return

# 3. Load the requested model through the existing gate.

# 4a. Load failed: give the closed apps back immediately.
if load_failed:
    life.handle_load_failed(state, result["group"], adapters,
                            measure_free_mib=vram_free_mib)
# 4b. Otherwise restore at a safe boundary: job end, cancel, or idle.
else:
    life.restore(state, result["group"], adapters,
                 context={"target_active": model_is_serving,
                          "gpu_holder": gate_holder})
life.save(state, state_path)
```

`restore()` is idempotent: calling it again only reports already-restored rows.
A `deferred` result means "retry later"; it is not a failure.

### API

| Call | Purpose |
| --- | --- |
| `new_state()` / `load(path)` / `save(state, path)` | Audit state, corrupt/missing-safe, `0600` |
| `collect_probes(policy, adapters)` | Read-only probes; adapter errors become `None` |
| `plan_release(state, policy, probes, adapters, required_mib=0, context=None, now=None)` | Consent decision, skipped apps and reasons, trial notes |
| `release(state, policy, plan, adapters, measure_free_mib=None, now=None, group_id=None, reason="")` | Two-phase adapter release + one recorded group |
| `restore(state, group_id, adapters, context=None, now=None, force=False, measure_free_mib=None)` | Cooldown/backoff-protected restore of that group only |
| `handle_load_failed(state, group_id, adapters, ...)` | Forced restore after the target load fails |
| `cancel(state, group_id, adapters, ...)` | Owner cancel: records the cancel and restores the group |
| `note_manual_change(state, app_id, now=None, action=...)` / `clear_manual(...)` | Manual override lifecycle |
| `clear_quarantine(state, app_id, ...)` | Owner clears restart protection |
| `status_lines(state, now=None, limit=5, cooldown_s=...)` | Bounded tray/widget rows |

### Adapter contract

An adapter is any object with all four methods:

```python
class Adapter:
    def probe(self):
        """Read-only: running, busy, sessions, plus unsaved/pinned/requesting/
        capture/managed/unknown. Never raise for a normal busy state."""

    def prepare_release(self, app_id) -> str:
        """Ask the app to close gracefully; return a one-use token, or ''."""

    def confirm_release(self, app_id, token) -> bool:
        """Only True after the app has actually exited; False/raising = no release."""

    def restore(self, app_id) -> bool:
        """Start the app again; True only after the app is actually back."""
```

Adapters may use the application's documented API, CLI or systemd unit. They
must not fall back to a generic `kill`. Slow or hung adapters should time out
and report failure; the module's backoff then protects against a restart loop.

### Tray / CLI actions

- Show `status_lines()`; released rows say they restore on demand, quarantined
  rows say an owner action is required.
- A user reopening or closing an app calls `note_manual_change()`. A restore
  already pending for that app is cancelled, never replayed.
- A "Cancel" button calls `cancel(group_id)`; this both records the cancel and
  restores the group.
- "Retry now" may call `restore()`; it still respects manual overrides and
  quarantine. Clearing those is a separate explicit owner action.

## Controller integration: Hex only (`lifecycle_control.py`)

`adaptive-inference/lifecycle_control.py` wires the adapter into the model
controller without widening eligibility. **Only Hex is accepted.** A config
that names Sunshine or any other app is refused as a whole, not partially
honoured.

### Explicit opt-in

Disabled unless this owner-controlled, non-group/other-writable file exists and
says so:

```json
{"enabled": true, "allow": ["hex"]}
```

Path: `~/.config/local-model/lifecycle.json` (respects `XDG_CONFIG_HOME`).
Missing, malformed, `enabled` not `true`, group/other-writable, or an
unsupported app name all mean **disabled**. There is no default enablement and
no environment-variable shortcut.

### Controller behaviour

1. **Queued shortage.** Before a queued switch/add starts, after idle visual
   models/servers have been released, if VRAM is still short and **no managed
   model is active**, `guarded_release()` probes Hex, releases it with the
   two-phase adapter, and waits briefly for the measured delta. Busy, meeting,
   capture, model preparation, unknown unit identity, manual override or
   quarantine all refuse. If Hex was stopped but confirmation failed, it is
   started again immediately rather than stranded.
2. **Post-transition restoration.** After the transition (and on every queue
   timer run with no ticket), `restore_after_transition()` restores Hex once
   `active_models` is empty and the GPU gate is free. While the target model is
   active, model state is unknown, or a gate holder exists, it returns
   `deferred` and does nothing. A failed transition with no model left restores
   immediately.
3. **No loops.** Restoration uses the adapter's cooldown, exponential backoff
   and three-attempt quarantine. A completed group is excluded from later
   ticks; repeated timer calls are idempotent. After three failed restores Hex
   stays quarantined until `clear_quarantine()`.
4. **Manual changes win.** `note_manual_change()` cancels the pending restore
   and blocks future release. Disabling or deleting the opt-in file does not
   strand Hex: already-released groups are still restored, but no new release is
   considered.

Controller calls (all accept injected `config_path`, `state_path`, `adapters`,
`measure_free_mib`, `now` for tests):

| Call | Purpose |
| --- | --- |
| `guarded_release(required_mib, active_models, context, reason)` | Opt-in, shortage-gated Hex release; returns `{ok, group, ...}` |
| `restore_after_transition(active_models, context, failed, group)` | Restore after target departure; defers while memory is in use |
| `note_manual_change()` / `clear_manual()` / `clear_quarantine()` | Owner overrides |
| `cancel(group=None)` | Restore now; manual changes still win |
| `status_lines()` / `opt_in_status()` | Tray rows and explicit state |

### Minimal controller patch

The patch for `src/local-model.py` (kept outside this repo change so its owner
can apply it) adds a `lifecycle_store()` import helper and three queue-path
calls:

- at `cmd_queue ... run`, restore when the queue is empty (timer-driven target
  departure);
- after the admission window is reserved, call `guarded_release()` only when
  the measured free VRAM is below the queued load's `target_free` and the
  preflight says a VRAM release can help, then wait up to 10 s for the measured
  reclaim;
- in the queue `finally`, call `restore_after_transition()` with the live
  `running(regged)` list, `failed=not ok`, and the group from this attempt.

The patch does not touch switch preflight, visual-server release, or any other
lifecycle path. Hex release remains the last memory step after idle visual
caches, exactly as the plan orders it.

### Verification

`tests/test_lifecycle_control.py` runs the whole fake flow with no host
commands: opt-in → verified idle → release → target active/deferred → target
departure/restored → repeated ticks with no extra restore → manual override
preserved → failed restore backoff/quarantine.

## What this does not do

- It does not choose apps, kill processes, run shell commands or touch windows.
- It does not restart apps the controller did not close.
- It does not migrate model state, promise KV reuse or change the requested
  model, quality, context or provider.
- It does not enable itself. A controller must pass an enabled policy and a
  non-empty allowlist derived from owner approval.

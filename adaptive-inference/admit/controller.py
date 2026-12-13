"""Thread-safe admission state machine and bounded priority queue.

One process, one lock, one writer.  Every capacity change (grant, release,
expiry, restart) happens under a single re-entrant lock, so a check and its
grant cannot interleave with another caller.  The module performs no I/O and
reads no clock except through the injected clock.
"""

from __future__ import annotations

import json
import math
import re
import threading
import uuid
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from .clock import RealClock
from .policy import (
    MAX_SLOTS_HARD_LIMIT,
    PRIORITIES,
    AdmitConfig,
    normalize_priority,
)

# Lease states.  ``requested`` is transient inside admit(); the public
# snapshots only ever show the remaining states.
REQUESTED = "requested"
QUEUED = "queued"
GRANTED = "granted"
ACTIVE = "active"
RELEASED = "released"
EXPIRED = "expired"
CANCELLED = "cancelled"
FAILED = "failed"

TERMINAL_STATES = frozenset({RELEASED, EXPIRED, CANCELLED, FAILED})
LIVE_STATES = frozenset({REQUESTED, QUEUED, GRANTED, ACTIVE})

OUTCOME_STATE = {
    "completed": RELEASED,
    "client_cancel": CANCELLED,
    "disconnect": CANCELLED,
    "cancelled": CANCELLED,
    "gate_shutdown": CANCELLED,
    "timeout": EXPIRED,
    "deadline": EXPIRED,
    "expired": EXPIRED,
    "engine_error": FAILED,
    "upstream_error": FAILED,
    "auth_error": FAILED,
    "failed": FAILED,
    "crash": FAILED,
    "oom": FAILED,
    "gate_restarted": FAILED,
}

_SAFE_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")
_SAFE_MODEL = re.compile(r"^[A-Za-z0-9_.:/@+-]{1,200}$")
_SAFE_REASON = re.compile(r"^[a-z0-9_]{1,64}$")

# Operator pause and floor step-down policy.  A floor violation needs two
# consecutive metric updates from the same lease before capacity is reduced,
# and the reduction heals after a quiet period measured on the injected clock.
DEFAULT_PAUSE_REASON = "manual_pause"
FLOOR_VIOLATION_UPDATES = 2
FLOOR_RECOVERY_S = 60.0
MAX_PAUSE_REASON_CHARS = 200
MAX_FLOOR_EVENTS = 32

_USAGE_KEYS = {
    "completion_tokens",
    "prompt_tokens",
    "ttft_ms",
    "decode_ms",
    "itl_ms_p50",
    "itl_ms_p95",
    "stream_tps",
    "tps_window",
    "tokens",
    "method",
    "measurement",
    "tap_error",
    "upstream_attempts",
    "first_token_at",
    "last_token_at",
    "sample",
    "floor_status",
}


def _clean_usage(usage) -> dict:
    """Keep counters and timings only; never prompt/completion text."""
    if not isinstance(usage, dict):
        return {}
    out = {}
    for key, value in usage.items():
        if key not in _USAGE_KEYS:
            continue
        if isinstance(value, bool):
            out[key] = value
        elif isinstance(value, (int, float)):
            if isinstance(value, float) and not math.isfinite(value):
                continue
            out[key] = value
        elif isinstance(value, str):
            out[key] = value[:80]
    return out


def _safe_id(value, name: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID.match(value):
        raise ValueError(f"{name} must match {_SAFE_ID.pattern}")
    return value


def _safe_model(value) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not _SAFE_MODEL.match(value):
        raise ValueError("model contains unsupported characters")
    return value


def _safe_client(value) -> str:
    if value is None or value == "":
        return "anonymous"
    if not isinstance(value, str):
        raise ValueError("client must be a string")
    return _safe_id(value[:128], "client")


@dataclass
class Lease:
    lease_id: str
    request_id: str
    model: str | None
    priority: str
    client: str
    state: str = REQUESTED
    generation: int = 1
    fingerprint: str = ""

    created_at: float = 0.0
    queued_at: float | None = None
    granted_at: float | None = None
    active_at: float | None = None
    finished_at: float | None = None
    deadline_at: float | None = None
    expires_at: float | None = None

    slot: int | None = None
    reason: str = "requested"
    outcome: str | None = None
    cancel_requested: bool = False
    task_id: str | None = None
    parent_id: str | None = None
    context_tokens: int | None = None
    max_tokens: int | None = None

    metrics: dict = field(default_factory=dict)
    upstream_attempts: int = 0
    upstream_handle: object | None = None
    history: deque = field(default_factory=lambda: deque(maxlen=12))

    def transition(self, state: str, now: float, reason: str | None = None) -> None:
        self.state = state
        if reason:
            self.reason = reason
        self.history.append({"state": state, "at": now, "reason": self.reason})
        if state in TERMINAL_STATES:
            self.finished_at = now


class AdmissionController:
    """Atomic global-slot admission, leases, bounded queue and metrics."""

    def __init__(self, config: AdmitConfig | None = None, clock=None):
        self.config = config or AdmitConfig()
        self.clock = clock or RealClock()
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)

        self._leases: dict[str, Lease] = {}
        self._by_request: dict[str, Lease] = {}
        self._queue: list[Lease] = []
        self._used_slots: set[int] = set()
        self._seq = 0
        self._generation = 1
        self._blockers: list[str] = []
        self._started_at = self.clock.now()
        self._stopped = False

        # Operator pause: a hard stop on admissions, including queued leases.
        self._paused = False
        self._pause_reason: str | None = None

        # Floor step-down: a capacity ceiling derived from floor violations.
        # ``_configured_max_slots`` is the ceiling the service was started with;
        # ``config.max_slots`` is the dynamic (resident-derived) ceiling.
        self._configured_max_slots = self.config.max_slots
        self.floor_cap = self.config.max_slots
        self.floor_violations = 0
        self._floor_streak: dict[str, int] = {}
        self._floor_last_violation_at: float | None = None
        self._floor_last_event: dict | None = None
        self._floor_events: deque = deque(maxlen=MAX_FLOOR_EVENTS)
        self._floor_event_seq = 0

        self._recent_admissions: dict[str, deque] = defaultdict(deque)
        self._counters: Counter = Counter()
        self._state_counts: Counter = Counter()
        self._method_counts: Counter = Counter()
        self._completed_tps: deque = deque(maxlen=200)
        self._completed_tokens = 0
        self._last_error: str | None = None
        self._upstream_attempts = 0
        self._upstream_errors = 0
        self._upstream_retries = 0

    # -- helpers ---------------------------------------------------------

    def set_max_slots(self, value: int) -> int:
        """Change the global slot ceiling under the admission lock.

        Raising it grants queued work; lowering it lets active leases finish
        and blocks new grants until the active count is below the new ceiling.
        Returns the effective value.
        """
        try:
            slots = int(value)
        except (TypeError, ValueError):
            return self.config.max_slots
        slots = max(1, min(MAX_SLOTS_HARD_LIMIT, slots))
        with self._lock:
            if slots == self.config.max_slots:
                return slots
            previous = self.config.max_slots
            self.config.max_slots = slots
            # When no step-down is active, keep the floor ceiling aligned with
            # the effective slot count.  An active step-down is never widened
            # here; only the timed recovery can lift it.
            if self.floor_cap == previous:
                self.floor_cap = slots
            self._grant_next_locked()
            self._cv.notify_all()
            return slots

    def _now(self) -> float:
        return self.clock.now()

    def _effective_max_slots_locked(self) -> int:
        """Ceiling new grants honor (floor step-down never unloads a model)."""
        return max(1, min(self.config.max_slots, self.floor_cap))

    @staticmethod
    def _clean_pause_reason(value) -> str:
        if value is None:
            return DEFAULT_PAUSE_REASON
        text = str(value).strip()
        return text[:MAX_PAUSE_REASON_CHARS] or DEFAULT_PAUSE_REASON

    def _append_floor_event_locked(self, event: dict) -> None:
        """Stamp an event with a stable sequence and keep the bounded log."""
        self._floor_event_seq += 1
        stamped = dict(event)
        stamped["seq"] = self._floor_event_seq
        self._floor_last_event = stamped
        self._floor_events.append(stamped)

    def _maybe_recover_floor_locked(self, now: float) -> bool:
        """Lift a floor step-down after a quiet interval.  Caller holds the lock."""
        if self.floor_cap >= self.config.max_slots:
            return False
        last = self._floor_last_violation_at
        if last is not None and now - last < FLOOR_RECOVERY_S:
            return False
        previous = self.floor_cap
        self.floor_cap = self.config.max_slots
        for lease_id in list(self._floor_streak):
            self._floor_streak[lease_id] = 0
        event = {
            "at": now,
            "lease_id": None,
            "reason": "floor_recovered",
            "detail": f"floor_cap {previous} -> {self.floor_cap} after {FLOOR_RECOVERY_S:.0f}s quiet",
            "floor_cap": self.floor_cap,
            "floor_violations": self.floor_violations,
        }
        self._append_floor_event_locked(event)
        self._counters["floor_recoveries"] += 1
        self._grant_next_locked()
        self._cv.notify_all()
        return True

    def _record_floor_violation_locked(self, lease: Lease, streak: int, now: float) -> None:
        """Apply (or refresh) a floor step-down.  Caller holds the lock."""
        self._floor_last_violation_at = now
        if streak < FLOOR_VIOLATION_UPDATES:
            return
        self.floor_cap = max(1, self.config.max_slots - 1)
        if streak == FLOOR_VIOLATION_UPDATES:
            self.floor_violations += 1
            self._counters["floor_violations"] += 1
            self._counters["floor_step_downs"] += 1
            event = {
                "at": now,
                "lease_id": lease.lease_id,
                "reason": "floor_violation_step_down",
                "detail": (
                    f"floor_status=violation on {streak} consecutive updates; "
                    f"floor_cap -> {self.floor_cap}"
                ),
                "floor_cap": self.floor_cap,
                "floor_violations": self.floor_violations,
            }
            self._append_floor_event_locked(event)
            self._cv.notify_all()

    def _new_lease(
        self,
        *,
        request_id: str,
        model: str | None,
        priority: str,
        client: str,
        fingerprint: str,
        deadline_s: float,
        task_id: str | None = None,
        parent_id: str | None = None,
        context_tokens: int | None = None,
        max_tokens: int | None = None,
    ) -> Lease:
        now = self._now()
        lease = Lease(
            lease_id="ls-" + uuid.uuid4().hex,
            request_id=request_id,
            model=model,
            priority=priority,
            client=client,
            generation=self._generation,
            fingerprint=fingerprint,
            created_at=now,
            task_id=task_id,
            parent_id=parent_id,
            context_tokens=context_tokens,
            max_tokens=max_tokens,
        )
        lease.transition(REQUESTED, now, "requested")
        lease.deadline_at = now + deadline_s
        self._seq += 1
        return lease

    def _active_slow_locked(self) -> int:
        return sum(
            1
            for lease in self._leases.values()
            if lease.priority == "slow" and lease.state in (GRANTED, ACTIVE)
        )

    def _recent_count_locked(self, client: str, now: float) -> int:
        recent = self._recent_admissions[client]
        cutoff = now - self.config.fairness_window_s
        while recent and recent[0] < cutoff:
            recent.popleft()
        return len(recent)

    def _score_locked(self, lease: Lease, now: float) -> float:
        if lease.queued_at is None:
            return float(self._seq)
        wait = max(0.0, now - lease.queued_at)
        aged = min(self.config.aging_cap_s, wait * self.config.aging_rate)
        fairness = min(
            self.config.fairness_cap_s,
            self._recent_count_locked(lease.client, now) * self.config.fairness_step_s,
        )
        return lease.queued_at - aged + fairness

    def _sorted_queue_locked(self) -> list[Lease]:
        now = self._now()
        return sorted(
            self._queue,
            key=lambda lease: (
                PRIORITIES[lease.priority],
                self._score_locked(lease, now),
                lease.created_at,
                lease.request_id,
            ),
        )

    def _queue_position_locked(self, target: Lease) -> int:
        for index, lease in enumerate(self._sorted_queue_locked(), start=1):
            if lease.lease_id == target.lease_id:
                return index
        return 0

    def _estimated_wait_ms_locked(self, position: int) -> int:
        seconds = max(0, position) * max(0.0, self.config.estimated_stream_s)
        return int(min(600.0, seconds) * 1000)

    def _grant_locked(self, lease: Lease, now: float, reason: str = "admitted") -> None:
        if self._queue and lease in self._queue:
            self._queue.remove(lease)
        free = [slot for slot in range(self.config.max_slots) if slot not in self._used_slots]
        if not free:
            raise RuntimeError("grant without a free slot")
        lease.slot = free[0]
        self._used_slots.add(lease.slot)
        lease.granted_at = now
        # The deadline is a total budget from request creation, so queue wait
        # consumes it.  The grace applies once, after the deadline.
        ttl = self.config.lease_ttl_for(
            max(0.0, (lease.deadline_at or now) - lease.created_at)
        )
        lease.expires_at = min(lease.created_at + ttl, now + self.config.max_lease_ttl_s)
        lease.transition(GRANTED, now, reason)
        self._state_counts[GRANTED] += 1
        self._counters["granted_total"] += 1
        self._recent_admissions[lease.client].append(now)
        self._cv.notify_all()

    def _expire_locked(self, lease: Lease, now: float, reason: str) -> None:
        if lease.state in TERMINAL_STATES:
            return
        if lease.state in (GRANTED, ACTIVE) and lease.slot is not None:
            self._used_slots.discard(lease.slot)
        if lease in self._queue:
            self._queue.remove(lease)
        lease.outcome = reason
        lease.transition(EXPIRED, now, reason)
        self._state_counts[EXPIRED] += 1
        self._counters["expired_total"] += 1
        self._cv.notify_all()

    def _finish_locked(self, lease: Lease, state: str, now: float, reason: str) -> None:
        if lease.state in (GRANTED, ACTIVE) and lease.slot is not None:
            self._used_slots.discard(lease.slot)
        if lease in self._queue:
            self._queue.remove(lease)
        lease.outcome = reason
        lease.transition(state, now, reason)
        self._state_counts[state] += 1
        self._cv.notify_all()

    def _grant_next_locked(self) -> list[Lease]:
        granted = []
        if self._paused or self._blockers or self._stopped:
            return granted
        now = self._now()
        # Expire anything already past its deadline before admitting more.
        for lease in list(self._queue):
            if lease.deadline_at is not None and now >= lease.deadline_at:
                self._expire_locked(lease, now, "deadline_exceeded")
        ceiling = self._effective_max_slots_locked()
        while len(self._used_slots) < ceiling:
            slow_active = self._active_slow_locked()
            candidate = None
            for lease in self._sorted_queue_locked():
                if lease.deadline_at is not None and now >= lease.deadline_at:
                    continue
                if lease.priority == "slow" and slow_active >= self.config.slow_active_limit:
                    continue
                candidate = lease
                break
            if candidate is None:
                break
            if candidate.priority == "slow":
                slow_active += 1
            self._grant_locked(candidate, now)
            granted.append(candidate)
        return granted

    def _reject(self, status: int, reason: str, detail: str | None = None) -> dict:
        self._counters["rejected_total"] += 1
        self._counters[f"rejected_{reason}"] += 1
        return {
            "http_status": status,
            "decision": "rejected",
            "reason": reason,
            "detail": detail,
            "retryable": status in (429, 503),
            "lease": None,
            "duplicate": False,
        }

    # -- public state changes -------------------------------------------

    def set_blockers(self, blockers) -> None:
        """Replace the capacity/upstream blockers and try to drain the queue."""
        cleaned = []
        for blocker in blockers or []:
            if isinstance(blocker, str) and _SAFE_REASON.match(blocker):
                cleaned.append(blocker)
        cleaned = sorted(set(cleaned))
        with self._cv:
            if cleaned == self._blockers:
                return
            self._blockers = cleaned
            self._cv.notify_all()
            if not cleaned:
                self._grant_next_locked()

    @property
    def blockers(self) -> list[str]:
        with self._lock:
            return list(self._blockers)

    @property
    def paused(self) -> bool:
        with self._lock:
            return self._paused

    def pause(self, reason: str | None = None) -> dict:
        """Stop all admissions.  Repeated calls are a no-op."""
        with self._cv:
            if not self._paused:
                self._paused = True
                self._pause_reason = self._clean_pause_reason(reason)
                self._counters["pause_total"] += 1
                self._cv.notify_all()
            return {
                "ok": True,
                "paused": True,
                "reason": self._pause_reason or DEFAULT_PAUSE_REASON,
            }

    def resume(self) -> dict:
        """Re-open admissions and drain any queued leases via the grant path."""
        with self._cv:
            was_paused = self._paused
            self._paused = False
            self._pause_reason = None
            if was_paused:
                self._counters["resume_total"] += 1
            self._grant_next_locked()
            self._cv.notify_all()
            return {"ok": True, "paused": False, "reason": None}

    def status(self) -> dict:
        """Control-API status view; no prompts, headers or token material."""
        with self._lock:
            now = self._now()
            self._maybe_recover_floor_locked(now)
            return {
                "ok": True,
                "paused": self._paused,
                "reason": self._pause_reason,
                "active_slots": len(self._used_slots),
                "max_slots": self._configured_max_slots,
                "effective_max_slots": self._effective_max_slots_locked(),
                "floor_cap": self.floor_cap,
                "floor_violations": self.floor_violations,
                "queue": len(self._queue),
                "generation": self._generation,
            }

    def floor_events(self) -> list[dict]:
        with self._lock:
            return [dict(event) for event in self._floor_events]

    def admit(self, request: dict, *, blockers=None, hard_reject: str | None = None) -> dict:
        """Create a lease, queue it, or reject it atomically.

        ``request`` is already validated by the caller but is re-checked here
        because the controller is also used directly by tests.
        """
        request_id = _safe_id(request.get("request_id"), "request_id")
        model = _safe_model(request.get("model"))
        priority = normalize_priority(request.get("priority"))
        client = _safe_client(request.get("client"))
        deadline_s = self.config.deadline_for(priority, request.get("deadline_s"))
        task_id = request.get("task_id")
        if task_id is not None:
            task_id = _safe_id(task_id, "task_id")
        parent_id = request.get("parent_id")
        if parent_id is not None:
            parent_id = _safe_id(parent_id, "parent_id")
        context_tokens = request.get("context_tokens")
        max_tokens = request.get("max_tokens")
        for name, value in (("context_tokens", context_tokens), ("max_tokens", max_tokens)):
            if value is not None and (not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer")

        fingerprint = json.dumps(
            {
                "model": model,
                "priority": priority,
                "client": client,
                "deadline_s": deadline_s,
                "task_id": task_id,
                "parent_id": parent_id,
                "context_tokens": context_tokens,
                "max_tokens": max_tokens,
            },
            sort_keys=True,
            separators=(",", ":"),
        )

        with self._cv:
            now = self._now()
            self._maybe_recover_floor_locked(now)
            self._counters["admit_total"] += 1
            if self._paused:
                return self._reject(503, "admission_paused")
            if self._stopped:
                return self._reject(503, "gate_shutdown")
            existing = self._by_request.get(request_id)
            if existing is not None:
                if existing.fingerprint and existing.fingerprint != fingerprint:
                    return self._reject(409, "duplicate_request_mismatch")
                self._counters["duplicate_total"] += 1
                return {
                    "http_status": 202 if existing.state == QUEUED else 200,
                    "decision": "queued" if existing.state == QUEUED else "admitted",
                    "reason": existing.reason,
                    "lease": self._snapshot_locked(existing),
                    "duplicate": True,
                    "retryable": existing.state in LIVE_STATES,
                }

            if hard_reject:
                return self._reject(409, hard_reject)

            active_blockers = list(self._blockers if blockers is None else blockers)
            active_blockers = [
                b for b in active_blockers if isinstance(b, str) and _SAFE_REASON.match(b)
            ]
            # If capacity is available but older queue entries exist (for
            # example blockers just cleared), drain them before considering a
            # new request, so a newcomer cannot jump the queue.
            if not active_blockers and self._queue:
                self._grant_next_locked()

            lease = self._new_lease(
                request_id=request_id,
                model=model,
                priority=priority,
                client=client,
                fingerprint=fingerprint,
                deadline_s=deadline_s,
                task_id=task_id,
                parent_id=parent_id,
                context_tokens=context_tokens,
                max_tokens=max_tokens,
            )
            self._leases[lease.lease_id] = lease
            self._by_request[request_id] = lease

            can_grant = (
                not active_blockers
                and not any(
                    PRIORITIES[item.priority] <= PRIORITIES[priority]
                    for item in self._queue
                )
                and len(self._used_slots) < self._effective_max_slots_locked()
                and not (
                    priority == "slow"
                    and self._active_slow_locked() >= self.config.slow_active_limit
                )
            )
            if can_grant:
                self._grant_locked(lease, now)
                return {
                    "http_status": 200,
                    "decision": "admitted",
                    "reason": "admitted",
                    "lease": self._snapshot_locked(lease),
                    "duplicate": False,
                    "retryable": False,
                }

            queue_reason = active_blockers[0] if active_blockers else "capacity_insufficient"
            class_limit = int(self.config.class_queue_limit.get(priority, 0))
            class_queued = sum(1 for item in self._queue if item.priority == priority)
            client_queued = sum(1 for item in self._queue if item.client == client)

            if len(self._queue) >= self.config.max_queue:
                del self._leases[lease.lease_id]
                del self._by_request[request_id]
                status = 503 if active_blockers else 429
                return self._reject(
                    status,
                    queue_reason if active_blockers else "queue_full",
                    detail="queue_full",
                )
            if class_limit and class_queued >= class_limit:
                del self._leases[lease.lease_id]
                del self._by_request[request_id]
                return self._reject(429, "class_queue_full", detail=priority)
            if client_queued >= self.config.max_queued_per_client:
                del self._leases[lease.lease_id]
                del self._by_request[request_id]
                return self._reject(429, "client_queue_full", detail="max_queued_per_client")

            lease.queued_at = now
            lease.transition(QUEUED, now, queue_reason)
            self._queue.append(lease)
            self._state_counts[QUEUED] += 1
            self._counters["queued_total"] += 1
            self._cv.notify_all()
            return {
                "http_status": 202,
                "decision": "queued",
                "reason": queue_reason,
                "lease": self._snapshot_locked(lease),
                "duplicate": False,
                "retryable": True,
            }

    def activate(self, lease_id: str, generation: int | None = None) -> dict:
        with self._cv:
            lease = self._leases.get(lease_id)
            if lease is None:
                return {"http_status": 404, "reason": "unknown_lease"}
            if generation is not None and generation != self._generation:
                return {"http_status": 409, "reason": "lease_generation_stale"}
            if lease.state == ACTIVE:
                return {"http_status": 200, "lease": self._snapshot_locked(lease)}
            if lease.state != GRANTED:
                return {"http_status": 409, "reason": f"lease_not_granted:{lease.state}"}
            now = self._now()
            if lease.expires_at is not None and now >= lease.expires_at:
                self._expire_locked(lease, now, "lease_ttl_exceeded")
                self._grant_next_locked()
                return {"http_status": 410, "reason": "lease_expired"}
            lease.active_at = now
            lease.transition(ACTIVE, now, "active")
            self._state_counts[ACTIVE] += 1
            self._counters["activated_total"] += 1
            return {"http_status": 200, "lease": self._snapshot_locked(lease)}

    def attach_upstream(self, lease_id: str, handle) -> bool:
        """Attach a cancellable upstream handle; return False if already cancelled."""
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return False
            lease.upstream_handle = handle
            return not lease.cancel_requested

    def detach_upstream(self, lease_id: str) -> None:
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is not None:
                lease.upstream_handle = None

    def update_stream_metrics(self, lease_id: str, metrics: dict) -> None:
        cleaned = _clean_usage(metrics)
        now = self._now()
        with self._lock:
            self._maybe_recover_floor_locked(now)
            lease = self._leases.get(lease_id)
            if lease is None or lease.state not in LIVE_STATES:
                return
            lease.metrics.update(cleaned)
            # Floor status travels with the live tap metrics.  Only two
            # consecutive violations from the same lease step capacity down;
            # any other status clears that lease's streak.
            if cleaned.get("floor_status") == "violation":
                streak = self._floor_streak.get(lease_id, 0) + 1
                self._floor_streak[lease_id] = streak
                self._record_floor_violation_locked(lease, streak, now)
            elif self._floor_streak.get(lease_id, 0):
                self._floor_streak[lease_id] = 0

    def release(
        self,
        lease_id: str,
        *,
        outcome: str = "completed",
        usage: dict | None = None,
        generation: int | None = None,
        reason: str | None = None,
    ) -> dict:
        with self._cv:
            lease = self._leases.get(lease_id)
            if lease is None:
                return {"http_status": 404, "reason": "unknown_lease"}
            if generation is not None and generation != self._generation:
                return {"http_status": 409, "reason": "lease_generation_stale"}
            if lease.state in TERMINAL_STATES:
                self._counters["duplicate_release_total"] += 1
                return {
                    "http_status": 200,
                    "duplicate": True,
                    "lease": self._snapshot_locked(lease),
                }
            now = self._now()
            state = OUTCOME_STATE.get(outcome, FAILED)
            final_reason = reason or outcome
            if state == RELEASED:
                self._counters["completed_total"] += 1
            elif state == CANCELLED:
                self._counters["cancelled_total"] += 1
            elif state == FAILED:
                self._counters["failed_total"] += 1
            if usage:
                cleaned = _clean_usage(usage)
                lease.metrics.update(cleaned)
                self._record_usage_locked(cleaned)
            self._finish_locked(lease, state, now, final_reason)
            self._grant_next_locked()
            return {
                "http_status": 200,
                "duplicate": False,
                "lease": self._snapshot_locked(lease),
            }

    def cancel(self, *, lease_id: str | None = None, request_id: str | None = None) -> dict:
        """Cancel a queued or active lease.

        A queued lease becomes terminal immediately.  An active stream is
        marked and its upstream handle is closed; the stream handler performs
        the single terminal release when it unwinds, so the slot is not freed
        while the engine may still be decoding.
        """
        handle = None
        with self._cv:
            lease = None
            if lease_id:
                lease = self._leases.get(lease_id)
            elif request_id:
                lease = self._by_request.get(request_id)
            if lease is None:
                return {"http_status": 404, "reason": "unknown_lease"}
            if lease.state in TERMINAL_STATES:
                return {
                    "http_status": 409,
                    "reason": "too_late",
                    "lease": self._snapshot_locked(lease),
                }
            now = self._now()
            if lease.state == QUEUED:
                lease.cancel_requested = True
                self._finish_locked(lease, CANCELLED, now, "cancelled")
                self._counters["cancelled_total"] += 1
                self._grant_next_locked()
                return {
                    "http_status": 200,
                    "cancelled": True,
                    "lease": self._snapshot_locked(lease),
                }
            if lease.state == GRANTED:
                lease.cancel_requested = True
                self._finish_locked(lease, CANCELLED, now, "cancelled")
                self._counters["cancelled_total"] += 1
                self._grant_next_locked()
                return {
                    "http_status": 200,
                    "cancelled": True,
                    "lease": self._snapshot_locked(lease),
                }
            lease.cancel_requested = True
            lease.reason = "cancel_requested"
            handle = lease.upstream_handle
            snapshot = self._snapshot_locked(lease)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass
        return {
            "http_status": 202,
            "cancelled": True,
            "pending": True,
            "lease": snapshot,
        }

    def sweep(self) -> dict:
        """Expire deadlines and TTLs.  Called by a timer and by tests."""
        handles = []
        with self._cv:
            now = self._now()
            self._maybe_recover_floor_locked(now)
            for lease in list(self._queue):
                if lease.deadline_at is not None and now >= lease.deadline_at:
                    self._expire_locked(lease, now, "deadline_exceeded")
            for lease in list(self._leases.values()):
                if lease.state in (GRANTED, ACTIVE):
                    if lease.expires_at is not None and now >= lease.expires_at:
                        handles.append(lease.upstream_handle)
                        lease.upstream_handle = None
                        self._expire_locked(lease, now, "lease_ttl_exceeded")
            self._grant_next_locked()
            self._prune_locked(now)
            self._cv.notify_all()
            snapshot = {
                "expired_total": self._counters["expired_total"],
                "queue_depth": len(self._queue),
                "active": self._active_count_locked(),
            }
        for handle in handles:
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
        return snapshot

    def restart(self) -> dict:
        """Simulate a gate restart: drop live leases, bump generation.

        The next generation cannot be released by an old client (the lease is
        unknown), and no slot or queue entry survives, so a restart cannot leak
        capacity.  Engine-side reconciliation is a cutover concern (T10).
        """
        with self._cv:
            now = self._now()
            dropped = 0
            for lease in list(self._leases.values()):
                if lease.state in LIVE_STATES:
                    if lease.slot is not None:
                        self._used_slots.discard(lease.slot)
                    lease.outcome = "gate_restarted"
                    lease.transition(FAILED, now, "gate_restarted")
                    dropped += 1
            self._queue.clear()
            self._used_slots.clear()
            self._by_request.clear()
            self._generation += 1
            self._counters["gate_restarts"] += 1
            self._last_error = "gate_restarted"
            self._cv.notify_all()
            return {
                "dropped": dropped,
                "generation": self._generation,
                "active": 0,
                "queue_depth": 0,
            }

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

    def wait_for_change(self, timeout: float = 0.2) -> bool:
        """Block until a state change or timeout.  Used by proxy waiters."""
        with self._cv:
            return self._cv.wait(timeout)

    # -- snapshots -------------------------------------------------------

    def _active_count_locked(self) -> int:
        return sum(1 for lease in self._leases.values() if lease.state == ACTIVE)

    def _snapshot_locked(self, lease: Lease, position: int | None = None) -> dict:
        now = self._now()
        if position is None and lease.state == QUEUED:
            position = self._queue_position_locked(lease)
        estimated_wait_ms = (
            self._estimated_wait_ms_locked(position)
            if lease.state == QUEUED
            else 0
        )
        return {
            "lease_id": lease.lease_id,
            "request_id": lease.request_id,
            "model": lease.model,
            "priority": lease.priority,
            "client": lease.client,
            "state": lease.state,
            "generation": lease.generation,
            "reason": lease.reason,
            "outcome": lease.outcome,
            "slot": lease.slot,
            "queue_position": position or 0,
            "estimated_wait_ms": estimated_wait_ms,
            "created_at": lease.created_at,
            "queued_at": lease.queued_at,
            "granted_at": lease.granted_at,
            "active_at": lease.active_at,
            "finished_at": lease.finished_at,
            "deadline_at": lease.deadline_at,
            "expires_at": lease.expires_at,
            "wait_s": round(max(0.0, (lease.granted_at or now) - lease.created_at), 3),
            "age_s": round(max(0.0, (lease.finished_at or now) - lease.created_at), 3),
            "expires_in_s": None
            if lease.expires_at is None
            else round(max(0.0, lease.expires_at - now), 3),
            "cancel_requested": lease.cancel_requested,
            "task_id": lease.task_id,
            "parent_id": lease.parent_id,
            "context_tokens": lease.context_tokens,
            "max_tokens": lease.max_tokens,
            "metrics": dict(lease.metrics),
            "upstream_attempts": lease.upstream_attempts,
            "history": list(lease.history),
        }

    def lease(self, lease_id: str) -> dict | None:
        with self._lock:
            lease = self._leases.get(lease_id)
            if lease is None:
                return None
            return self._snapshot_locked(lease)

    def lease_for_request(self, request_id: str) -> dict | None:
        with self._lock:
            lease = self._by_request.get(request_id)
            if lease is None:
                return None
            return self._snapshot_locked(lease)

    def queue(self) -> list[dict]:
        with self._lock:
            now = self._now()
            out = []
            for index, lease in enumerate(self._sorted_queue_locked(), start=1):
                snap = self._snapshot_locked(lease, position=index)
                snap["estimated_wait_ms"] = self._estimated_wait_ms_locked(index)
                snap["wait_s"] = round(max(0.0, now - (lease.queued_at or now)), 3)
                out.append(snap)
            return out

    def counts(self) -> dict:
        with self._lock:
            by_priority = {name: 0 for name in PRIORITIES}
            for lease in self._queue:
                by_priority[lease.priority] += 1
            ceiling = self._effective_max_slots_locked()
            return {
                "max_slots": self.config.max_slots,
                "slots_used": len(self._used_slots),
                "slots_available": max(0, ceiling - len(self._used_slots)),
                "effective_max_slots": ceiling,
                "floor_cap": self.floor_cap,
                "floor_violations": self.floor_violations,
                "paused": self._paused,
                "pause_reason": self._pause_reason,
                "granted": sum(
                    1 for lease in self._leases.values() if lease.state == GRANTED
                ),
                "active": self._active_count_locked(),
                "queued": len(self._queue),
                "queue_max": self.config.max_queue,
                "queue_by_priority": by_priority,
                "leases_tracked": len(self._leases),
                "blockers": list(self._blockers),
                "generation": self._generation,
            }

    def metrics(self) -> dict:
        with self._lock:
            now = self._now()
            self._maybe_recover_floor_locked(now)
            active = []
            live_tps = []
            for lease in self._leases.values():
                if lease.state != ACTIVE:
                    continue
                metric = dict(lease.metrics)
                active.append(
                    {
                        "lease_id": lease.lease_id,
                        "model": lease.model,
                        "priority": lease.priority,
                        "tokens": metric.get("tokens"),
                        "ttft_ms": metric.get("ttft_ms"),
                        "tps_window": metric.get("tps_window"),
                        "stream_tps": metric.get("stream_tps"),
                        "method": metric.get("method"),
                        "measurement": metric.get("measurement"),
                    }
                )
                if isinstance(metric.get("tps_window"), (int, float)):
                    live_tps.append(float(metric["tps_window"]))
            mean_tps = (
                sum(self._completed_tps) / len(self._completed_tps)
                if self._completed_tps
                else None
            )
            return {
                "slots": {
                    "max": self.config.max_slots,
                    "used": len(self._used_slots),
                    "available": max(
                        0, self._effective_max_slots_locked() - len(self._used_slots)
                    ),
                    "effective_max": self._effective_max_slots_locked(),
                },
                "queue": {
                    "depth": len(self._queue),
                    "max": self.config.max_queue,
                    "by_priority": {
                        name: sum(1 for lease in self._queue if lease.priority == name)
                        for name in PRIORITIES
                    },
                },
                "leases": {
                    "granted": sum(
                        1 for lease in self._leases.values() if lease.state == GRANTED
                    ),
                    "active": self._active_count_locked(),
                    "released": self._state_counts.get(RELEASED, 0),
                    "expired": self._state_counts.get(EXPIRED, 0),
                    "cancelled": self._state_counts.get(CANCELLED, 0),
                    "failed": self._state_counts.get(FAILED, 0),
                },
                "counters": dict(sorted(self._counters.items())),
                "streams": {
                    "active": active,
                    "active_count": len(active),
                    "sum_tps_window": round(sum(live_tps), 3) if live_tps else None,
                    "completed": len(self._completed_tps),
                    "completed_tokens": self._completed_tokens,
                    "mean_stream_tps": None if mean_tps is None else round(mean_tps, 3),
                },
                "measurement": {
                    "methods": dict(sorted(self._method_counts.items())),
                    "tap_errors": self._counters.get("sse_tap_error_total", 0),
                },
                "upstream": {
                    "attempts": self._upstream_attempts,
                    "errors": self._upstream_errors,
                    "retries": self._upstream_retries,
                },
                "admission": {
                    "paused": self._paused,
                    "reason": self._pause_reason,
                },
                "floor": {
                    "cap": self.floor_cap,
                    "max_slots": self.config.max_slots,
                    "effective_max_slots": self._effective_max_slots_locked(),
                    "violations": self.floor_violations,
                    "last_violation_at": self._floor_last_violation_at,
                    "last_event": dict(self._floor_last_event)
                    if self._floor_last_event is not None
                    else None,
                    "events": [dict(event) for event in self._floor_events],
                },
                "blockers": list(self._blockers),
                "generation": self._generation,
            }

    def _record_usage_locked(self, usage: dict) -> None:
        tokens = usage.get("tokens")
        if not isinstance(tokens, int) or tokens < 0:
            tokens = usage.get("completion_tokens")
        if isinstance(tokens, int) and tokens >= 0:
            self._completed_tokens += tokens
        tps = usage.get("tps_window")
        if isinstance(tps, (int, float)) and math.isfinite(float(tps)):
            self._completed_tps.append(float(tps))
        method = usage.get("method")
        if isinstance(method, str):
            self._method_counts[method] += 1
        if usage.get("tap_error"):
            self._counters["sse_tap_error_total"] += 1

    def note_upstream_attempt(self, retry: bool = False) -> None:
        with self._lock:
            self._upstream_attempts += 1
            if retry:
                self._upstream_retries += 1

    def note_upstream_error(self, reason: str = "upstream_error") -> None:
        with self._lock:
            self._upstream_errors += 1
            self._counters[f"upstream_{reason}"] += 1
            self._last_error = reason

    def _prune_locked(self, now: float) -> None:
        ttl = self.config.idempotency_ttl_s
        stale_ids = [
            request_id
            for request_id, lease in self._by_request.items()
            if lease.state in TERMINAL_STATES
            and lease.finished_at is not None
            and now - lease.finished_at > ttl
        ]
        for request_id in stale_ids:
            lease = self._by_request.pop(request_id, None)
            if lease is not None:
                self._leases.pop(lease.lease_id, None)
                self._floor_streak.pop(lease.lease_id, None)
        if len(self._leases) > self.config.completed_history * 2:
            terminal = sorted(
                (
                    lease
                    for lease in self._leases.values()
                    if lease.state in TERMINAL_STATES
                ),
                key=lambda item: item.finished_at or 0.0,
            )
            for lease in terminal[: len(self._leases) - self.config.completed_history]:
                self._leases.pop(lease.lease_id, None)
                self._floor_streak.pop(lease.lease_id, None)
                if self._by_request.get(lease.request_id) is lease:
                    self._by_request.pop(lease.request_id, None)
        # Bound the per-client fairness map to clients seen in the window.
        cutoff = now - self.config.fairness_window_s
        for client in list(self._recent_admissions):
            recent = self._recent_admissions[client]
            while recent and recent[0] < cutoff:
                recent.popleft()
            if not recent:
                del self._recent_admissions[client]

    def debug_state(self) -> dict:
        """Small test hook; contains no prompts or headers."""
        with self._lock:
            return {
                "leases": {
                    lease_id: lease.state for lease_id, lease in self._leases.items()
                },
                "queue": [lease.lease_id for lease in self._queue],
                "used_slots": sorted(self._used_slots),
                "generation": self._generation,
                "blockers": list(self._blockers),
                "paused": self._paused,
                "pause_reason": self._pause_reason,
                "effective_max_slots": self._effective_max_slots_locked(),
                "floor_cap": self.floor_cap,
                "floor_violations": self.floor_violations,
            }

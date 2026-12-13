"""Pure admission policy: seed capacity, priority classes, queue config.

No file, network, clock or subprocess access belongs in this module.  The
formulas come from ``design.md`` §4.4 and ``T03-admission-design.md`` §5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# The owner policy floor for interactive/worker streams.  It is a scheduling
# objective, not a measurement and not a guarantee.
FAST_FLOOR_TPS = 50.0

# Strict scheduling order.  Lower number wins.
PRIORITIES = {"lead": 0, "fast": 1, "bulk": 2, "slow": 3}

# Accept the design's long names as aliases without creating new classes.
PRIORITY_ALIASES = {
    "lead": "lead",
    "fast": "fast",
    "fast_worker": "fast",
    "worker": "fast",
    "bulk": "bulk",
    "slow": "slow",
    "slow_specialist": "slow",
    "specialist": "slow",
}

# Default deadline per class (seconds), used when the caller omits one.
CLASS_DEADLINE_S = {"lead": 120.0, "fast": 600.0, "bulk": 1800.0, "slow": 900.0}

# Bounded queue defaults (global and per class).  Sum can exceed the global
# bound; the global bound is authoritative.
CLASS_QUEUE_LIMIT = {"lead": 8, "fast": 16, "bulk": 8, "slow": 2}

MAX_SLOTS_HARD_LIMIT = 16
MAX_QUEUE_HARD_LIMIT = 64


def normalize_priority(value, default: str = "fast") -> str:
    """Return a canonical priority name or raise ``ValueError``."""
    if value is None or value == "":
        value = default
    if not isinstance(value, str):
        raise ValueError("priority must be a string")
    key = value.strip().lower()
    try:
        return PRIORITY_ALIASES[key]
    except KeyError as exc:
        raise ValueError(f"unknown priority: {value!r}") from exc


def seed_fast_slots(solo_tps, configured_parallel, slow: bool = False) -> int:
    """Seed slot count from a measured solo decode rate.

    ``floor(solo_tps / 50)`` capped by the engine's configured ``--parallel``.
    A rate below 50 yields zero normal fast slots.  An explicitly qualified
    slow specialist gets exactly one lane (never more), because the floor does
    not apply to that class.
    """
    try:
        parallel = int(configured_parallel)
    except (TypeError, ValueError):
        parallel = 0
    parallel = max(0, min(parallel, MAX_SLOTS_HARD_LIMIT))

    if slow:
        return 1 if parallel >= 1 else 0

    if solo_tps is None:
        return 0
    try:
        rate = float(solo_tps)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(rate) or rate < FAST_FLOOR_TPS:
        return 0
    return max(0, min(int(rate // FAST_FLOOR_TPS), parallel))


def seed_capacity(solo_tps, configured_parallel, slow_qualified: bool = False) -> dict:
    """Return the seed view for one model profile.

    ``fast_slots`` is the normal worker/lead capacity.  ``slow_slots`` is 1
    only when the model is explicitly qualified for the slow lane; it is not
    a promise that a slow model can serve a fast request.
    """
    return {
        "solo_tps": None if solo_tps is None else float(solo_tps),
        "configured_parallel": int(configured_parallel or 0),
        "fast_slots": seed_fast_slots(solo_tps, configured_parallel, slow=False),
        "slow_slots": seed_fast_slots(solo_tps, configured_parallel, slow=True)
        if slow_qualified
        else 0,
        "slow_qualified": bool(slow_qualified),
        "floor_tps": FAST_FLOOR_TPS,
    }


def effective_slots(*layers) -> int:
    """Minimum of the non-null configured layers (engine/Bifrost/sidecar)."""
    values = []
    for layer in layers:
        if layer is None:
            continue
        try:
            values.append(int(layer))
        except (TypeError, ValueError):
            continue
    if not values:
        return 0
    return max(0, min(values))


@dataclass
class AdmitConfig:
    """Runtime policy knobs.  Defaults are the design's starting values."""

    max_slots: int = 1
    max_queue: int = 32
    class_queue_limit: dict = field(default_factory=lambda: dict(CLASS_QUEUE_LIMIT))
    max_queued_per_client: int = 8
    slow_active_limit: int = 1

    # Aging/fairness, seconds.  Aging applies within a class; the per-client
    # term stops one agent from owning the queue after a burst.
    aging_rate: float = 2.0
    aging_cap_s: float = 120.0
    fairness_step_s: float = 10.0
    fairness_cap_s: float = 60.0
    fairness_window_s: float = 60.0

    # Lease lifetime.  ``deadline_s`` is the caller's total budget; the lease
    # is held until deadline + grace, never longer than max_lease_ttl_s.
    lease_grace_s: float = 30.0
    max_lease_ttl_s: float = 900.0
    default_deadline_s: float | None = None  # per class when None
    max_deadline_s: float = 1800.0

    # Idempotency retention for a completed request_id.
    idempotency_ttl_s: float = 600.0
    completed_history: int = 4096

    # Estimated wait shown to clients; explicitly an estimate, not a promise.
    estimated_stream_s: float = 30.0

    def __post_init__(self) -> None:
        self.max_slots = max(1, min(int(self.max_slots), MAX_SLOTS_HARD_LIMIT))
        self.max_queue = max(1, min(int(self.max_queue), MAX_QUEUE_HARD_LIMIT))
        self.max_queued_per_client = max(1, int(self.max_queued_per_client))
        self.slow_active_limit = max(0, int(self.slow_active_limit))
        if self.aging_rate < 0:
            raise ValueError("aging_rate must be >= 0")
        if self.aging_cap_s < 0 or self.fairness_step_s < 0:
            raise ValueError("aging/fairness values must be >= 0")
        if self.lease_grace_s < 0:
            raise ValueError("lease_grace_s must be >= 0")
        if self.max_lease_ttl_s <= 0:
            raise ValueError("max_lease_ttl_s must be > 0")
        if self.max_deadline_s <= 0:
            raise ValueError("max_deadline_s must be > 0")
        if not self.class_queue_limit:
            self.class_queue_limit = dict(CLASS_QUEUE_LIMIT)

    def deadline_for(self, priority: str, requested_s=None) -> float:
        if requested_s is None:
            requested_s = self.default_deadline_s
        if requested_s is None:
            requested_s = CLASS_DEADLINE_S[priority]
        try:
            value = float(requested_s)
        except (TypeError, ValueError):
            value = CLASS_DEADLINE_S[priority]
        if not math.isfinite(value) or value <= 0:
            value = CLASS_DEADLINE_S[priority]
        return min(value, self.max_deadline_s)

    def lease_ttl_for(self, deadline_s: float) -> float:
        return min(self.max_lease_ttl_s, max(0.001, deadline_s) + self.lease_grace_s)

"""Clock adapters.

All policy decisions take an explicit ``now`` (seconds, monotonic domain).
The real service uses :class:`RealClock`; deterministic tests use
:class:`FakeClock` and advance it explicitly.
"""

from __future__ import annotations

import time


class RealClock:
    """Monotonic wall-independent clock used by the live service."""

    __slots__ = ()

    def now(self) -> float:
        return time.monotonic()


class FakeClock:
    """Deterministic clock for tests.

    ``advance`` is the only way time moves.  Nothing in the controller calls
    ``time`` directly, so a test never depends on wall time.
    """

    __slots__ = ("_now",)

    def __init__(self, start: float = 1000.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        seconds = float(seconds)
        if seconds < 0:
            raise ValueError("time cannot move backwards")
        self._now += seconds
        return self._now

    def set(self, seconds: float) -> None:
        self._now = float(seconds)

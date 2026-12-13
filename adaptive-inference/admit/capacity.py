"""Read-only capacity source for the admission gate.

The gate never reimplements fit math.  It calls the existing ``local-model
capacity --json`` command with a fixed argv, caches the result for about a
second, and fails closed when the sample is stale or unavailable.  Missing
measurements stay ``None``; they are never turned into zero.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import threading
from dataclasses import dataclass, field

from .clock import RealClock

DEFAULT_COMMAND = "local-model"
DEFAULT_ARGS = ("capacity", "--json")


@dataclass
class CapacityView:
    ok: bool
    stale: bool
    age_s: float | None
    snapshot: dict | None
    error: str | None
    fetched_at: float | None
    gateway_reachable: bool | None
    base_age_s: float = 0.0
    raw_reasons: list = field(default_factory=list)

    def blockers(self, model: str | None = None, require_resident: bool = False) -> list[str]:
        if not self.ok:
            if self.stale:
                return ["telemetry_stale"]
            return ["capacity_unavailable"]
        if self.snapshot is not None:
            gpu = self.snapshot.get("gpu")
            ram = self.snapshot.get("ram")
            if not isinstance(gpu, dict) or not isinstance(ram, dict):
                return ["telemetry_unavailable"]
            total = gpu.get("total_mib")
            free = gpu.get("free_mib")
            available = ram.get("available_mib")
            if not isinstance(total, (int, float)) or total <= 0:
                return ["telemetry_unavailable"]
            if not isinstance(free, (int, float)) or free < 0:
                return ["telemetry_unavailable"]
            if not isinstance(available, (int, float)) or available < 0:
                return ["telemetry_unavailable"]
            reservations = self.snapshot.get("reservations")
            if isinstance(reservations, list):
                active = [row for row in reservations
                          if isinstance(row, dict) and row.get("active", True)]
                if active:
                    return ["external_reservation"]
        if self.gateway_reachable is False:
            return ["upstream_unavailable"]
        if require_resident and model and self.snapshot:
            ids = set()
            for resident in self.snapshot.get("residents") or []:
                if not isinstance(resident, dict):
                    continue
                for key in ("id", "served"):
                    value = resident.get(key)
                    if isinstance(value, str) and value:
                        ids.add(value)
            if ids and model not in ids:
                return ["model_not_resident"]
            if not ids:
                return ["model_not_resident"]
        return []

    def as_dict(self, include_snapshot: bool = True) -> dict:
        payload = {
            "ok": self.ok,
            "stale": self.stale,
            "age_s": None if self.age_s is None else round(self.age_s, 3),
            "error": self.error,
            "gateway_reachable": self.gateway_reachable,
            "reasons": list(self.raw_reasons),
        }
        if include_snapshot and self.snapshot is not None:
            payload.update(self.snapshot)
        elif include_snapshot:
            # Explicitly null fields, never a fabricated zero.
            payload.update(
                {
                    "sampled_at": None,
                    "gpu": None,
                    "ram": None,
                    "residents": None,
                    "external_gpu": None,
                    "reservations": None,
                    "gateway": None,
                }
            )
        return payload


def parse_capacity_payload(text: str) -> dict:
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("capacity payload is not an object")
    if not isinstance(data.get("gpu", None), (dict, type(None))):
        raise ValueError("gpu must be an object or null")
    if not isinstance(data.get("ram", None), (dict, type(None))):
        raise ValueError("ram must be an object or null")
    return data


class CapacityProvider:
    """Cached subprocess adapter for ``local-model capacity --json``."""

    def __init__(
        self,
        command: str = DEFAULT_COMMAND,
        args: tuple[str, ...] = DEFAULT_ARGS,
        *,
        clock=None,
        cache_ttl_s: float = 1.0,
        stale_after_s: float = 5.0,
        timeout_s: float = 5.0,
        env: dict | None = None,
    ) -> None:
        self.command = command
        self.args = tuple(args)
        self.clock = clock or RealClock()
        self.cache_ttl_s = max(0.0, float(cache_ttl_s))
        self.stale_after_s = max(0.0, float(stale_after_s))
        self.timeout_s = max(0.1, float(timeout_s))
        self.env = dict(env) if env is not None else None

        self._lock = threading.Lock()
        self._fetch_lock = threading.Lock()
        self._last_snapshot: dict | None = None
        self._last_error: str | None = None
        self._fetched_at: float | None = None
        self._base_age_s = 0.0
        self._last_view: CapacityView | None = None
        self._last_checked_at: float | None = None
        self._calls = 0
        self._failures = 0

    @property
    def argv(self) -> list[str]:
        return [self.command, *self.args]

    def get(self, force: bool = False) -> CapacityView:
        now = self.clock.now()
        with self._lock:
            cached = self._last_view
            checked = self._last_checked_at
            if not force and cached is not None and checked is not None:
                if now - checked < self.cache_ttl_s:
                    return self._age_view(cached, now)

        # One fetch at a time; other callers wait and then use the cache.
        with self._fetch_lock:
            now = self.clock.now()
            with self._lock:
                cached = self._last_view
                checked = self._last_checked_at
                if not force and cached is not None and checked is not None:
                    if now - checked < self.cache_ttl_s:
                        return self._age_view(cached, now)
            return self._fetch(now)

    def _run(self) -> tuple[dict | None, str | None]:
        env = None
        if self.env is not None:
            env = dict(os.environ)
            env.update(self.env)
        try:
            proc = subprocess.run(
                self.argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=self.timeout_s,
                check=False,
                env=env,
            )
        except FileNotFoundError:
            return None, "command_not_found"
        except subprocess.TimeoutExpired:
            return None, "timeout"
        except OSError:
            return None, "exec_error"
        if proc.returncode != 0:
            return None, f"exit_{proc.returncode}"
        try:
            snapshot = parse_capacity_payload(proc.stdout)
        except (ValueError, json.JSONDecodeError):
            return None, "invalid_json"
        return snapshot, None

    def _fetch(self, now: float) -> CapacityView:
        with self._lock:
            self._calls += 1
        snapshot, error = self._run()
        with self._lock:
            self._last_checked_at = now
            if snapshot is None:
                self._failures += 1
                self._last_error = error or "unavailable"
                view = self._failure_view(now)
                self._last_view = view
                return view

            self._last_snapshot = snapshot
            self._fetched_at = now
            self._last_error = None
            base_age = 0.0
            freshness = snapshot.get("freshness_s")
            if isinstance(freshness, (int, float)) and math.isfinite(float(freshness)):
                base_age = max(0.0, float(freshness))
            self._base_age_s = base_age
            gateway = snapshot.get("gateway")
            reachable = None
            if isinstance(gateway, dict) and isinstance(gateway.get("reachable"), bool):
                reachable = gateway["reachable"]
            reasons = snapshot.get("reasons")
            raw_reasons = reasons if isinstance(reasons, list) else []
            view = CapacityView(
                ok=True,
                stale=False,
                age_s=base_age,
                snapshot=snapshot,
                error=None,
                fetched_at=now,
                gateway_reachable=reachable,
                base_age_s=base_age,
                raw_reasons=[str(item) for item in raw_reasons if isinstance(item, str)],
            )
            self._last_view = view
            return self._age_view(view, now)

    def _failure_view(self, now: float) -> CapacityView:
        age = None
        if self._fetched_at is not None:
            age = self._base_age_s + max(0.0, now - self._fetched_at)
        return CapacityView(
            ok=False,
            stale=True,
            age_s=age,
            snapshot=self._last_snapshot,
            error=self._last_error,
            fetched_at=self._fetched_at,
            gateway_reachable=None,
            base_age_s=self._base_age_s,
        )

    def _age_view(self, view: CapacityView, now: float) -> CapacityView:
        if view.fetched_at is None:
            return self._failure_view(now)
        age = view.base_age_s + max(0.0, now - view.fetched_at)
        stale = age > self.stale_after_s
        return CapacityView(
            ok=not stale,
            stale=stale,
            age_s=age,
            snapshot=view.snapshot,
            error="stale" if stale else view.error,
            fetched_at=view.fetched_at,
            gateway_reachable=view.gateway_reachable,
            base_age_s=view.base_age_s,
            raw_reasons=list(view.raw_reasons),
        )

    def stats(self) -> dict:
        with self._lock:
            return {
                "calls": self._calls,
                "failures": self._failures,
                "last_error": self._last_error,
                "cache_ttl_s": self.cache_ttl_s,
                "stale_after_s": self.stale_after_s,
            }

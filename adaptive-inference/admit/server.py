"""Threaded HTTP sidecar: inference proxy on loopback + separate control API.

The proxy forwards ``/v1/*`` to Bifrost without rewriting bodies.  It passes
``Authorization`` and ``x-bf-vk`` through unchanged, streams SSE chunk by
chunk, taps the same bytes for metrics, and releases the lease on completion,
error, cancel or client disconnect.

The control API is a separate listener.  It requires a bearer token when a
0600 token file exists, validates Host/Origin, and refuses to start on a
non-loopback bind.
"""

from __future__ import annotations

import hmac
import http.client as http_client
import ipaddress
import json
import logging
import os
import select
import socket
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import requests
import urllib3

from . import VERSION
from .capacity import CapacityProvider, CapacityView
from .clock import RealClock
from .controller import AdmissionController
from .policy import FAST_FLOOR_TPS, AdmitConfig, normalize_priority
from .sse import SSETap, json_usage_metrics

log = logging.getLogger("local_admit")

DEFAULT_TOKEN_FILE = "~/.local/state/adaptive/admit.token"
LEASE_PATHS = frozenset({"/v1/chat/completions", "/v1/completions", "/v1/responses"})
OUTCOMES = frozenset(
    {
        "completed",
        "client_cancel",
        "disconnect",
        "cancelled",
        "gate_shutdown",
        "timeout",
        "expired",
        "engine_error",
        "upstream_error",
        "auth_error",
        "failed",
        "crash",
        "oom",
        "gate_restarted",
    }
)
HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)
RETRY_STATUS = frozenset({500, 502, 503, 504})
ADMIT_FIELDS = frozenset(
    {
        "request_id",
        "idempotency_key",
        "model",
        "priority",
        "role",
        "client",
        "client_id",
        "deadline_s",
        "deadline_ms",
        "context_tokens",
        "max_tokens",
        "max_output_tokens",
        "task_id",
        "parent_id",
        "stream",
        "hold",
        "slow_mode",
        "allow_reroute",
    }
)
RELEASE_FIELDS = frozenset({"lease_id", "generation", "outcome", "usage", "error_code"})
CANCEL_FIELDS = frozenset({"lease_id", "request_id", "reason", "force"})
PAUSE_FIELDS = frozenset({"reason"})
CONTROL_POST_PATHS = frozenset({"/admit", "/release", "/cancel", "/pause", "/resume"})


class ConfigError(RuntimeError):
    pass


class BadRequest(ValueError):
    pass


def _is_loopback(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    return addr.is_loopback


def validate_loopback(host: str, what: str) -> None:
    if not _is_loopback(host):
        raise ConfigError(f"{what} must bind loopback, got {host!r}")
    if host != "localhost":
        addr = ipaddress.ip_address(host)
        if addr.version != 4:
            raise ConfigError("the MVP supports IPv4 loopback only; use 127.0.0.1")


def parse_upstream(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    if parts.scheme != "http":
        raise ConfigError("upstream must be http://127.0.0.1:<port>")
    if parts.username or parts.password:
        raise ConfigError("upstream must not contain credentials")
    host = parts.hostname
    if not host:
        raise ConfigError("upstream is missing a host")
    validate_loopback(host, "upstream")
    try:
        port = parts.port or 80
    except ValueError as exc:
        raise ConfigError("upstream port is invalid") from exc
    if not (1 <= port <= 65535):
        raise ConfigError("upstream port is out of range")
    return host, port


def load_control_token(path_value, *, required: bool = True) -> str | None:
    """Load the control bearer token, fail-closed by default.

    A missing token file is a startup error: without a token the control API
    would accept every local process on the machine.  ``required=False`` is an
    explicit opt-out for isolated fixtures (ephemeral test servers) and must
    never be used by the production entry point, which validates strictly.
    """
    path = Path(path_value).expanduser()
    if path.is_symlink():
        raise ConfigError("control token file must not be a symlink")
    if not path.exists():
        if required:
            raise ConfigError(
                f"control token file is missing: {path} "
                "(create a 0600 token or pass --token-file)")
        return None
    if not path.is_file():
        raise ConfigError("control token path is not a regular file")
    stat = path.stat()
    if stat.st_mode & 0o077:
        raise ConfigError("control token file must be 0600 (group/world bits set)")
    parent = path.parent
    if parent.exists() and (parent.stat().st_mode & 0o077):
        raise ConfigError("control token directory must be 0700 (or stricter)")
    value = path.read_text(encoding="utf-8").strip()
    if len(value) < 16:
        raise ConfigError("control token is too short (need at least 16 characters)")
    if any(char.isspace() for char in value):
        raise ConfigError("control token must not contain whitespace")
    return value


@dataclass
class ServiceConfig:
    inference_host: str = "127.0.0.1"
    inference_port: int = 18090
    control_host: str = "127.0.0.1"
    control_port: int = 18091
    upstream_url: str = "http://127.0.0.1:18081"

    max_slots: int = 1
    max_queue: int = 32
    max_queued_per_client: int = 8
    slow_active_limit: int = 1
    aging_rate: float = 2.0
    lease_grace_s: float = 30.0
    max_lease_ttl_s: float = 900.0

    token_file: str = DEFAULT_TOKEN_FILE
    local_model_cmd: str = field(
        default_factory=lambda: os.environ.get("LOCAL_ADMIT_LOCAL_MODEL", "local-model")
    )
    capacity_cache_s: float = 1.0
    capacity_stale_s: float = 5.0
    capacity_timeout_s: float = 5.0
    capacity_watchdog: bool = True

    metrics_window_s: float = 10.0
    connect_timeout_s: float = 5.0
    stream_idle_timeout_s: float = 300.0
    max_body_bytes: int = 32 * 1024 * 1024
    max_control_body_bytes: int = 16 * 1024
    max_connections: int = 32
    require_resident_model: bool = False
    retry_upstream_once: bool = True
    sweep_interval_s: float = 0.5
    capacity_watchdog_interval_s: float = 1.0

    def __post_init__(self) -> None:
        validate_loopback(self.inference_host, "inference bind")
        validate_loopback(self.control_host, "control bind")
        for name, port in (
            ("inference_port", self.inference_port),
            ("control_port", self.control_port),
        ):
            try:
                value = int(port)
            except (TypeError, ValueError) as exc:
                raise ConfigError(f"{name} must be an integer") from exc
            if not (0 <= value <= 65535):
                raise ConfigError(f"{name} is out of range")
            setattr(self, name, value)
        if (
            self.inference_port
            and self.control_port
            and self.inference_port == self.control_port
        ):
            raise ConfigError("inference and control ports must differ")
        _upstream_host, upstream_port = parse_upstream(self.upstream_url)
        if self.inference_port and upstream_port == self.inference_port:
            raise ConfigError("upstream must not point at the inference listener")
        if self.control_port and upstream_port == self.control_port:
            raise ConfigError("upstream must not point at the control listener")
        if self.max_slots < 1 or self.max_slots > 16:
            raise ConfigError("max_slots must be between 1 and 16")
        if self.max_queue < 1 or self.max_queue > 64:
            raise ConfigError("max_queue must be between 1 and 64")
        if self.max_body_bytes < 1024:
            raise ConfigError("max_body_bytes is too small")
        if self.max_control_body_bytes < 256:
            raise ConfigError("max_control_body_bytes is too small")
        if self.stream_idle_timeout_s <= 0:
            raise ConfigError("stream_idle_timeout_s must be positive")
        if self.max_connections < 1:
            raise ConfigError("max_connections must be positive")
        if not str(self.local_model_cmd).strip():
            raise ConfigError("local_model_cmd must not be empty")

    def admit_config(self) -> AdmitConfig:
        return AdmitConfig(
            max_slots=self.max_slots,
            max_queue=self.max_queue,
            max_queued_per_client=self.max_queued_per_client,
            slow_active_limit=self.slow_active_limit,
            aging_rate=self.aging_rate,
            lease_grace_s=self.lease_grace_s,
            max_lease_ttl_s=self.max_lease_ttl_s,
        )


class BoundedThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    block_on_close = False
    request_queue_size = 64

    def __init__(self, server_address, handler_class, max_connections=32):
        self._connections = threading.BoundedSemaphore(max(1, int(max_connections)))
        super().__init__(server_address, handler_class)

    def process_request(self, request, client_address):
        if not self._connections.acquire(blocking=False):
            try:
                self.shutdown_request(request)
            except OSError:
                pass
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()


class LocalAdmitService:
    """Wires the controller, capacity cache, metrics and both HTTP listeners."""

    def __init__(
        self,
        config: ServiceConfig | None = None,
        *,
        controller: AdmissionController | None = None,
        capacity_provider: CapacityProvider | None = None,
        clock=None,
        allow_insecure_no_token: bool = False,
    ):
        self.config = config or ServiceConfig()
        self.clock = clock or (getattr(controller, "clock", None) if controller else None)
        if self.clock is None:
            self.clock = RealClock()
        self.controller = controller or AdmissionController(
            self.config.admit_config(), clock=self.clock
        )
        self._configured_max_slots = max(1, int(self.controller.config.max_slots))
        self.capacity = capacity_provider or CapacityProvider(
            command=self.config.local_model_cmd,
            clock=self.clock,
            cache_ttl_s=self.config.capacity_cache_s,
            stale_after_s=self.config.capacity_stale_s,
            timeout_s=self.config.capacity_timeout_s,
        )
        # Validate the token while constructing, not later: the production CLI
        # passes no opt-out, so a missing or invalid token cannot start the
        # control API even if the file changes after the CLI's own check.
        # ``allow_insecure_no_token`` is for isolated fixtures only.
        self.token = load_control_token(
            self.config.token_file, required=not allow_insecure_no_token
        )
        self._token_path = str(Path(self.config.token_file).expanduser())

        self._inference_server: BoundedThreadingHTTPServer | None = None
        self._control_server: BoundedThreadingHTTPServer | None = None
        self._inference_thread: threading.Thread | None = None
        self._control_thread: threading.Thread | None = None
        self._sweeper_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._stopping = threading.Event()
        self._started_at = self.clock.now()
        self._started_wall = time.time()
        self._last_capacity: CapacityView | None = None
        self._upstream_lock = threading.Lock()
        self._last_upstream_status: int | None = None
        self._last_upstream_error: str | None = None
        self._probe_cache: dict | None = None
        self._probe_at: float | None = None

    # -- lifecycle -------------------------------------------------------

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    @property
    def inference_port(self) -> int:
        if self._inference_server is not None:
            return int(self._inference_server.server_address[1])
        return self.config.inference_port

    @property
    def control_port(self) -> int:
        if self._control_server is not None:
            return int(self._control_server.server_address[1])
        return self.config.control_port

    def start(self) -> None:
        if self._inference_server is not None:
            return
        inference = BoundedThreadingHTTPServer(
            (self.config.inference_host, self.config.inference_port),
            _handler_class(_ProxyHandler, self),
            max_connections=self.config.max_connections,
        )
        try:
            control = BoundedThreadingHTTPServer(
                (self.config.control_host, self.config.control_port),
                _handler_class(_ControlHandler, self),
                max_connections=self.config.max_connections,
            )
        except BaseException:
            inference.server_close()
            raise
        # Assert the effective address, not just the configured one.
        for server, what in ((inference, "inference"), (control, "control")):
            host = server.server_address[0]
            if not _is_loopback(str(host)):
                server.server_close()
                inference.server_close()
                control.server_close()
                raise ConfigError(f"{what} listener is not loopback: {host!r}")
        self._inference_server = inference
        self._control_server = control
        self._inference_thread = threading.Thread(
            target=inference.serve_forever,
            name="local-admit-inference",
            daemon=True,
        )
        self._control_thread = threading.Thread(
            target=control.serve_forever,
            name="local-admit-control",
            daemon=True,
        )
        self._inference_thread.start()
        self._control_thread.start()
        self._sweeper_thread = threading.Thread(
            target=self._sweep_loop, name="local-admit-sweeper", daemon=True
        )
        self._sweeper_thread.start()
        if self.config.capacity_watchdog:
            self._watchdog_thread = threading.Thread(
                target=self._capacity_loop, name="local-admit-capacity", daemon=True
            )
            self._watchdog_thread.start()
        log.info(
            "local-admit %s listening inference=%s:%d control=%s:%d upstream=%s auth=%s max_slots=%d",
            VERSION,
            self.config.inference_host,
            self.inference_port,
            self.config.control_host,
            self.control_port,
            self.config.upstream_url,
            "token" if self.token else "none",
            self.config.max_slots,
        )

    def stop(self) -> None:
        self._stopping.set()
        self.controller.stop()
        for server in (self._control_server, self._inference_server):
            if server is not None:
                try:
                    server.shutdown()
                except Exception:
                    pass
        for server in (self._control_server, self._inference_server):
            if server is not None:
                try:
                    server.server_close()
                except Exception:
                    pass
        for thread in (
            self._control_thread,
            self._inference_thread,
            self._sweeper_thread,
            self._watchdog_thread,
        ):
            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)
        log.info("local-admit stopped")

    def _sweep_loop(self) -> None:
        interval = max(0.05, float(self.config.sweep_interval_s))
        while not self._stopping.wait(interval):
            try:
                self.controller.sweep()
            except Exception:
                log.exception("sweeper failed")

    def _capacity_loop(self) -> None:
        interval = max(0.2, float(self.config.capacity_watchdog_interval_s))
        while not self._stopping.wait(interval):
            try:
                self.refresh_capacity()
            except Exception:
                log.exception("capacity refresh failed")

    # -- capacity --------------------------------------------------------

    def refresh_capacity(self, force: bool = False) -> CapacityView:
        view = self.capacity.get(force=force)
        self._last_capacity = view
        self.controller.set_blockers(view.blockers())
        self._apply_resident_slots(view)
        return view

    def _apply_resident_slots(self, view: CapacityView) -> None:
        """Keep the gate's global slots at the resident engine's configured slots.

        A pool model exposes 3 slots; a brain exposes 1. Unknown/empty/stale
        telemetry fails closed to one slot. The configured --max-slots is a hard
        cap, never exceeded.
        """
        if not view.ok or view.stale or not isinstance(view.snapshot, dict):
            return
        residents = view.snapshot.get("residents")
        if not isinstance(residents, list) or not residents:
            target = 1
        else:
            total = 0
            for resident in residents:
                if not isinstance(resident, dict):
                    continue
                try:
                    slots = int(resident.get("slots") or 1)
                except (TypeError, ValueError):
                    slots = 1
                total += max(1, slots)
            target = max(1, total)
        effective = min(self._configured_max_slots, target)
        if effective != self.controller.config.max_slots:
            self.controller.set_max_slots(effective)
            log.info(
                "resident slots -> gate max_slots=%s (resident slots=%s, configured cap=%s)",
                effective, target, self._configured_max_slots,
            )

    def _blockers_for(self, model: str | None) -> tuple[list[str], str | None]:
        view = self.refresh_capacity()
        blockers = view.blockers(model, require_resident=self.config.require_resident_model)
        hard = None
        if "model_not_resident" in blockers:
            hard = "load_required"
            blockers = [item for item in blockers if item != "model_not_resident"]
        return blockers, hard

    def _capacity_summary(self) -> dict:
        view = self._last_capacity
        if view is None:
            return {"ok": False, "stale": True, "age_s": None, "error": "not_sampled"}
        age = view.age_s
        if view.fetched_at is not None and age is not None:
            age = view.base_age_s + max(0.0, self.clock.now() - view.fetched_at)
        stale = bool(view.stale or (age is not None and age > self.config.capacity_stale_s))
        return {
            "ok": bool(view.ok and not stale),
            "stale": stale,
            "age_s": None if age is None else round(age, 3),
            "error": "stale" if stale and view.error is None else view.error,
        }

    # -- upstream probe --------------------------------------------------

    def probe_upstream(self) -> dict:
        now = self.clock.now()
        if self._probe_cache is not None and self._probe_at is not None:
            if now - self._probe_at < 1.0:
                payload = dict(self._probe_cache)
                payload["checked_age_s"] = round(now - self._probe_at, 3)
                return payload
        host, port = parse_upstream(self.config.upstream_url)
        reachable = False
        error = None
        try:
            with socket.create_connection((host, port), timeout=0.5):
                reachable = True
        except OSError as exc:
            error = type(exc).__name__
        with self._upstream_lock:
            payload = {
                "url": self.config.upstream_url,
                "reachable": reachable,
                "last_status": self._last_upstream_status,
                "last_error": self._last_upstream_error or error,
                "checked_age_s": 0.0,
            }
            self._probe_cache = payload
            self._probe_at = now
        return payload

    def note_upstream_status(self, status: int) -> None:
        with self._upstream_lock:
            self._last_upstream_status = int(status)
            self._last_upstream_error = None

    def note_upstream_error(self, error: str) -> None:
        with self._upstream_lock:
            self._last_upstream_error = str(error)[:80]

    # -- admission -------------------------------------------------------

    def admit_request(self, request: dict) -> dict:
        if self.controller.paused:
            # Do not touch capacity or silently grant while the gate is paused.
            result = self.controller.admit(request, blockers=[])
        else:
            model = request.get("model")
            blockers, hard = self._blockers_for(model)
            result = self.controller.admit(request, blockers=blockers, hard_reject=hard)
        result["capacity"] = self._capacity_summary()
        return result

    def pause_request(self, reason: str | None = None) -> dict:
        return self.controller.pause(reason)

    def resume_request(self) -> dict:
        return self.controller.resume()

    def status_payload(self) -> dict:
        return self.controller.status()

    def release_request(self, lease_id: str, outcome: str, usage=None, generation=None) -> dict:
        result = self.controller.release(
            lease_id, outcome=outcome, usage=usage or {}, generation=generation
        )
        return result

    def cancel_request(self, lease_id=None, request_id=None) -> dict:
        return self.controller.cancel(lease_id=lease_id, request_id=request_id)

    # -- read views ------------------------------------------------------

    def health(self) -> dict:
        counts = self.controller.counts()
        return {
            "status": "ok",
            "version": VERSION,
            "uptime_s": round(max(0.0, self.clock.now() - self._started_at), 3),
            "inference": {
                "bind": self.config.inference_host,
                "port": self.inference_port,
            },
            "control": {
                "bind": self.config.control_host,
                "port": self.control_port,
            },
            "upstream": self.probe_upstream(),
            "auth": "token" if self.token else "none",
            "capacity": self._capacity_summary(),
            "admission": counts,
            "policy": {
                "max_slots": self.config.max_slots,
                "max_queue": self.config.max_queue,
                "fast_floor_tps": FAST_FLOOR_TPS,
                "require_resident_model": self.config.require_resident_model,
            },
        }

    def capacity_payload(self) -> tuple[int, dict]:
        view = self.refresh_capacity()
        payload = view.as_dict()
        counts = self.controller.counts()
        source_admission = payload.get("admission")
        payload["source_admission"] = source_admission
        payload["admission"] = {
            "gate": "running",
            "max_slots": counts["max_slots"],
            "active_slots": counts["slots_used"],
            "queued": counts["queued"],
        }
        payload["gate"] = counts
        payload["source"] = {
            "command": f"{self.config.local_model_cmd} capacity --json",
            "cache_ttl_s": self.config.capacity_cache_s,
            "stale_after_s": self.config.capacity_stale_s,
        }
        payload["policy"] = {
            "fast_floor_tps": FAST_FLOOR_TPS,
            "max_slots": self.config.max_slots,
            "max_queue": self.config.max_queue,
            "require_resident_model": self.config.require_resident_model,
        }
        return (200 if view.ok else 503), payload

    def metrics_payload(self) -> dict:
        payload = self.controller.metrics()
        payload["gate"] = {
            "version": VERSION,
            "uptime_s": round(max(0.0, self.clock.now() - self._started_at), 3),
            "started_at": _iso_wall(self._started_wall),
            "auth": "token" if self.token else "none",
            "inference_port": self.inference_port,
            "control_port": self.control_port,
        }
        payload["capacity"] = self._capacity_summary()
        payload["upstream"] = self.probe_upstream()
        payload["policy"] = {
            "fast_floor_tps": FAST_FLOOR_TPS,
            "max_slots": self.config.max_slots,
            "max_queue": self.config.max_queue,
        }
        floor = dict(payload.get("floor") or {})
        floor["events"] = [
            self._decorate_floor_event(event) for event in floor.get("events", [])
        ]
        floor["last_event"] = self._decorate_floor_event(floor.get("last_event"))
        last_violation = floor.get("last_violation_at")
        if isinstance(last_violation, (int, float)):
            floor["last_violation_at"] = self._wall_iso(float(last_violation))
        payload["floor"] = floor
        self._log_floor_step_downs(floor)
        return payload

    def _decorate_floor_event(self, event: dict | None) -> dict | None:
        if not isinstance(event, dict):
            return None
        out = dict(event)
        at = out.get("at")
        if isinstance(at, (int, float)):
            out["at"] = self._wall_iso(float(at))
            out["at_monotonic"] = round(float(at), 3)
        return out

    def _log_floor_step_downs(self, floor: dict) -> None:
        """Emit one dated log line per new floor step-down or recovery."""
        event = floor.get("last_event") or {}
        signature = event.get("seq")
        if signature is None or signature == getattr(self, "_floor_log_seq", None):
            return
        self._floor_log_seq = signature
        log.warning(
            "floor status change at=%s reason=%s floor_cap=%s violations=%s detail=%s",
            event.get("at"),
            event.get("reason"),
            floor.get("cap"),
            floor.get("violations"),
            event.get("detail"),
        )

    def queue_payload(self) -> dict:
        queue = [self.decorate_lease(item) for item in self.controller.queue()]
        return {"count": len(queue), "queue": queue}

    def decorate_lease(self, snapshot: dict | None) -> dict | None:
        if snapshot is None:
            return None
        out = dict(snapshot)
        for key in (
            "created_at",
            "queued_at",
            "granted_at",
            "active_at",
            "finished_at",
            "deadline_at",
            "expires_at",
        ):
            value = out.get(key)
            if isinstance(value, (int, float)):
                out[key] = self._wall_iso(float(value))
        history = out.get("history")
        if isinstance(history, list):
            out["history"] = [
                {
                    **entry,
                    "at": self._wall_iso(entry["at"])
                    if isinstance(entry.get("at"), (int, float))
                    else entry.get("at"),
                }
                for entry in history
                if isinstance(entry, dict)
            ]
        return out

    def _wall_iso(self, monotonic_at: float) -> str:
        delta = monotonic_at - self.clock.now()
        return _iso_wall(time.time() + delta)

    def format_decision(self, result: dict) -> dict:
        lease = result.get("lease") or {}
        lease = self.decorate_lease(lease) or {}
        status = int(result.get("http_status", 500))
        reason = result.get("reason") or "unknown"
        retry_after = None
        if status in (202, 429, 503):
            estimate = lease.get("estimated_wait_ms")
            retry_after = int(estimate) if isinstance(estimate, int) else 1000
            retry_after = max(1000, min(60000, retry_after))
        payload = {
            "decision": result.get("decision", "rejected"),
            "reason": reason,
            "retryable": bool(result.get("retryable", status in (429, 503))),
            "duplicate": bool(result.get("duplicate", False)),
            "lease_id": lease.get("lease_id"),
            "request_id": lease.get("request_id"),
            "state": lease.get("state"),
            "priority": lease.get("priority"),
            "model": lease.get("model"),
            "generation": lease.get("generation"),
            "slot": lease.get("slot"),
            "queue_position": lease.get("queue_position", 0),
            "estimated_wait_ms": lease.get("estimated_wait_ms"),
            "retry_after_ms": retry_after,
            "deadline_at": lease.get("deadline_at"),
            "expires_at": lease.get("expires_at"),
            "expires_in_s": lease.get("expires_in_s"),
            "capacity": result.get("capacity"),
        }
        if result.get("detail"):
            payload["detail"] = result["detail"]
        if status >= 400:
            payload["error"] = {
                "code": reason,
                "message": reason.replace("_", " "),
                "retryable": payload["retryable"],
                "retry_after_ms": retry_after,
            }
        return payload

    def format_release(self, result: dict) -> dict:
        lease = self.decorate_lease(result.get("lease")) or {}
        status = int(result.get("http_status", 500))
        payload = {
            "released": lease.get("state") in ("released", "expired", "cancelled", "failed"),
            "lease_id": lease.get("lease_id"),
            "state": lease.get("state"),
            "outcome": lease.get("outcome"),
            "reason": result.get("reason") or lease.get("reason"),
            "generation": lease.get("generation"),
            "duplicate": bool(result.get("duplicate", False)),
            "metrics": lease.get("metrics") or {},
        }
        if status >= 400:
            payload["error"] = {
                "code": payload["reason"],
                "message": str(payload["reason"]).replace("_", " "),
            }
        return payload

    def format_cancel(self, result: dict) -> dict:
        lease = self.decorate_lease(result.get("lease")) or {}
        status = int(result.get("http_status", 500))
        payload = {
            "cancelled": bool(result.get("cancelled", False)),
            "pending": bool(result.get("pending", False)),
            "lease_id": lease.get("lease_id"),
            "request_id": lease.get("request_id"),
            "state": lease.get("state"),
            "reason": result.get("reason") or lease.get("reason"),
        }
        if status >= 400:
            payload["error"] = {
                "code": payload["reason"],
                "message": str(payload["reason"]).replace("_", " "),
            }
        return payload

    # -- validation ------------------------------------------------------

    def validate_admit(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - ADMIT_FIELDS
        if unknown:
            raise BadRequest("unknown field(s): " + ",".join(sorted(unknown)[:8]))
        request_id = body.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise BadRequest("request_id is required")
        priority = normalize_priority(body.get("priority"))
        deadline_s = body.get("deadline_s")
        if deadline_s is None and body.get("deadline_ms") is not None:
            try:
                deadline_s = float(body["deadline_ms"]) / 1000.0
            except (TypeError, ValueError) as exc:
                raise BadRequest("deadline_ms must be numeric") from exc
        if deadline_s is not None:
            try:
                deadline_s = float(deadline_s)
            except (TypeError, ValueError) as exc:
                raise BadRequest("deadline_s must be numeric") from exc
            if deadline_s <= 0:
                raise BadRequest("deadline_s must be positive")
        context_tokens = body.get("context_tokens")
        max_tokens = body.get("max_tokens", body.get("max_output_tokens"))
        for name, value in (("context_tokens", context_tokens), ("max_tokens", max_tokens)):
            if value is not None and (not isinstance(value, int) or value < 0):
                raise BadRequest(f"{name} must be a non-negative integer")
        return {
            "request_id": request_id,
            "model": body.get("model"),
            "priority": priority,
            "client": body.get("client", body.get("client_id", "anonymous")),
            "deadline_s": deadline_s,
            "context_tokens": context_tokens,
            "max_tokens": max_tokens,
            "task_id": body.get("task_id"),
            "parent_id": body.get("parent_id"),
            "stream": bool(body.get("stream", False)),
        }

    def validate_release(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - RELEASE_FIELDS
        if unknown:
            raise BadRequest("unknown field(s): " + ",".join(sorted(unknown)[:8]))
        lease_id = body.get("lease_id")
        if not isinstance(lease_id, str) or not lease_id:
            raise BadRequest("lease_id is required")
        outcome = body.get("outcome", "completed")
        if outcome not in OUTCOMES:
            raise BadRequest("unknown outcome")
        generation = body.get("generation")
        if generation is not None and (not isinstance(generation, int) or generation < 0):
            raise BadRequest("generation must be a non-negative integer")
        usage = body.get("usage")
        if usage is not None and not isinstance(usage, dict):
            raise BadRequest("usage must be an object")
        return {
            "lease_id": lease_id,
            "outcome": outcome,
            "generation": generation,
            "usage": usage or {},
        }

    def validate_cancel(self, body: dict) -> dict:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")
        unknown = set(body) - CANCEL_FIELDS
        if unknown:
            raise BadRequest("unknown field(s): " + ",".join(sorted(unknown)[:8]))
        lease_id = body.get("lease_id")
        request_id = body.get("request_id")
        if not lease_id and not request_id:
            raise BadRequest("lease_id or request_id is required")
        for name, value in (("lease_id", lease_id), ("request_id", request_id)):
            if value is not None and (not isinstance(value, str) or not value):
                raise BadRequest(f"{name} must be a non-empty string")
        return {"lease_id": lease_id, "request_id": request_id}


# ---------------------------------------------------------------------------
# HTTP handlers
# ---------------------------------------------------------------------------


def _iso_wall(epoch: float) -> str:
    return (
        datetime.fromtimestamp(epoch, tz=timezone.utc)
        .strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        + "Z"
    )


def _handler_class(base, service: LocalAdmitService):
    return type(f"Bound{base.__name__}", (base,), {"service": service})


class _BaseHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "local-admit/" + VERSION
    sys_version = ""
    timeout = 60
    service: LocalAdmitService = None  # type: ignore[assignment]

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        # Never log request paths, query strings or headers.
        return

    def _send_json(self, status: int, payload: dict, *, close: bool = False) -> None:
        body = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True

    def _send_error_json(self, status: int, code: str, *, detail=None, close=False) -> None:
        payload = {
            "error": {
                "code": code,
                "message": code.replace("_", " "),
                "retryable": status in (429, 503),
            }
        }
        if detail:
            payload["detail"] = detail
        self._send_json(status, payload, close=close)

    def _read_body(self, limit: int) -> bytes:
        if self.headers.get("Transfer-Encoding"):
            raise BadRequest("chunked request bodies are not supported")
        lengths = self.headers.get_all("Content-Length") or []
        if not lengths:
            raise BadRequest("Content-Length is required")
        if len(set(lengths)) > 1:
            raise BadRequest("conflicting Content-Length headers")
        try:
            length = int(lengths[0])
        except ValueError as exc:
            raise BadRequest("Content-Length must be an integer") from exc
        if length < 0:
            raise BadRequest("negative Content-Length")
        if length > limit:
            raise BadRequest("request body is too large")
        chunks = []
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(remaining)
            if not chunk:
                raise BadRequest("truncated request body")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _client_gone(self) -> bool:
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
        except (OSError, ValueError):
            return True
        if not readable:
            return False
        try:
            data = self.connection.recv(1, socket.MSG_PEEK)
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True
        return data == b""


class _ControlHandler(_BaseHandler):
    def _authority_ok(self) -> bool:
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        host = self.headers.get("Host")
        if host not in allowed:
            self._send_error_json(421, "bad_host", close=True)
            return False
        origin = self.headers.get("Origin")
        if origin is not None:
            allowed_origins = {
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
            }
            if origin not in allowed_origins:
                self._send_error_json(403, "bad_origin", close=True)
                return False
        site = self.headers.get("Sec-Fetch-Site")
        if site in ("cross-site", "same-site") and not (
            self.headers.get("X-Control-Token") or self.headers.get("Authorization")
        ):
            self._send_error_json(403, "cross_site", close=True)
            return False
        return True

    def _token_ok(self) -> bool:
        expected = self.service.token
        if expected is None:
            return True
        supplied = None
        auth = self.headers.get("Authorization")
        if auth and auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        if supplied is None:
            supplied = self.headers.get("X-Control-Token")
        if supplied is None:
            return False
        try:
            return hmac.compare_digest(supplied, expected)
        except TypeError:
            return False

    def _read_optional_json(self) -> dict:
        """Parse an optional control body; no body means an empty object."""
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type and content_type != "application/json":
            raise BadRequest("content_type must be application/json")
        if self.headers.get("Transfer-Encoding"):
            raise BadRequest("chunked request bodies are not supported")
        lengths = self.headers.get_all("Content-Length") or []
        if not lengths:
            return {}
        body = self._read_body(self.service.config.max_control_body_bytes)
        if not body.strip():
            return {}
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequest("invalid JSON body") from exc
        if not isinstance(payload, dict):
            raise BadRequest("body must be a JSON object")
        return payload

    def _handle_pause_resume(self, path: str) -> None:
        try:
            payload = self._read_optional_json()
        except BadRequest as exc:
            self._send_error_json(400, "bad_request", detail=str(exc)[:200], close=True)
            return
        allowed = PAUSE_FIELDS if path == "/pause" else frozenset()
        unknown = set(payload) - allowed
        if unknown:
            detail = "unknown field(s): " + ",".join(sorted(unknown)[:8])
            self._send_error_json(400, "bad_request", detail=detail, close=True)
            return
        if path == "/pause":
            reason = payload.get("reason")
            if reason is not None and not isinstance(reason, str):
                self._send_error_json(
                    400, "bad_request", detail="reason must be a string", close=True
                )
                return
            self._send_json(200, self.service.pause_request(reason))
            return
        self._send_json(200, self.service.resume_request())

    def _guard(self) -> bool:
        if not self._authority_ok():
            return False
        if not self._token_ok():
            self._send_json(
                401,
                {
                    "error": {
                        "code": "auth_required",
                        "message": "control token required",
                        "retryable": False,
                    }
                },
                close=True,
            )
            return False
        return True

    def do_GET(self):  # noqa: N802 - stdlib
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path == "/health":
            self._send_json(200, self.service.health())
            return
        if path == "/capacity":
            status, payload = self.service.capacity_payload()
            self._send_json(status, payload)
            return
        if path == "/queue":
            self._send_json(200, self.service.queue_payload())
            return
        if path == "/status":
            self._send_json(200, self.service.status_payload())
            return
        if path == "/metrics":
            self._send_json(200, self.service.metrics_payload())
            return
        if path.startswith("/leases/"):
            lease_id = unquote(path[len("/leases/") :])
            if not lease_id or "/" in lease_id:
                self._send_error_json(404, "not_found")
                return
            snapshot = self.service.controller.lease(lease_id)
            if snapshot is None:
                self._send_error_json(404, "unknown_lease")
                return
            self._send_json(200, {"lease": self.service.decorate_lease(snapshot)})
            return
        self._send_error_json(404, "not_found")

    def do_POST(self):  # noqa: N802 - stdlib
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path not in CONTROL_POST_PATHS:
            self._send_error_json(404, "not_found", close=True)
            return
        if path in ("/pause", "/resume"):
            self._handle_pause_resume(path)
            return
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if content_type != "application/json":
            self._send_error_json(415, "content_type_required", close=True)
            return
        try:
            body = self._read_body(self.service.config.max_control_body_bytes)
            try:
                payload = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise BadRequest("invalid JSON body") from exc
        except BadRequest as exc:
            self._send_json(
                400,
                {
                    "error": {
                        "code": "bad_request",
                        "message": str(exc),
                        "retryable": False,
                    }
                },
                close=True,
            )
            return
        try:
            if path == "/admit":
                request = self.service.validate_admit(payload)
                result = self.service.admit_request(request)
                status = int(result["http_status"])
                response = self.service.format_decision(result)
                retry_after = response.get("retry_after_ms")
                if isinstance(retry_after, int) and status in (429, 503):
                    self.send_response(status)
                    body_bytes = json.dumps(
                        response, separators=(",", ":"), sort_keys=True
                    ).encode("utf-8")
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body_bytes)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Retry-After", str(max(1, retry_after // 1000)))
                    self.end_headers()
                    self.wfile.write(body_bytes)
                    self.wfile.flush()
                else:
                    self._send_json(status, response)
                return
            if path == "/release":
                request = self.service.validate_release(payload)
                result = self.service.release_request(
                    request["lease_id"],
                    request["outcome"],
                    request["usage"],
                    request["generation"],
                )
                self._send_json(int(result["http_status"]), self.service.format_release(result))
                return
            if path == "/cancel":
                request = self.service.validate_cancel(payload)
                result = self.service.cancel_request(
                    lease_id=request["lease_id"], request_id=request["request_id"]
                )
                self._send_json(int(result["http_status"]), self.service.format_cancel(result))
                return
        except BadRequest as exc:
            self._send_error_json(400, "bad_request", detail=str(exc)[:200], close=True)
            return
        except ValueError as exc:
            self._send_error_json(400, "bad_request", detail=str(exc)[:200], close=True)
            return
        except Exception as exc:
            log.error("control request failed: %s", type(exc).__name__)
            self._send_error_json(500, "internal_error", close=True)
            return

    def do_DELETE(self):  # noqa: N802 - stdlib
        if not self._guard():
            return
        self._send_error_json(405, "method_not_allowed", close=True)


class _ProxyHandler(_BaseHandler):
    def do_GET(self):  # noqa: N802 - stdlib
        self._handle("GET")

    def do_POST(self):  # noqa: N802 - stdlib
        self._handle("POST")

    def do_PUT(self):  # noqa: N802 - stdlib
        self._handle("PUT")

    def do_PATCH(self):  # noqa: N802 - stdlib
        self._handle("PATCH")

    def do_DELETE(self):  # noqa: N802 - stdlib
        self._handle("DELETE")

    def _handle(self, method: str) -> None:
        parsed = urlsplit(self.path)
        if not parsed.path.startswith("/v1/"):
            self._send_error_json(404, "not_found")
            return
        if self._conflicting_credentials():
            self._send_error_json(400, "conflicting_credentials", close=True)
            return
        body = b""
        if method in ("POST", "PUT", "PATCH") or (
            method == "DELETE" and self.headers.get("Content-Length")
        ):
            try:
                body = self._read_body(self.service.config.max_body_bytes)
            except BadRequest as exc:
                status = 413 if "too large" in str(exc) else 411
                self._send_error_json(status, "bad_request", detail=str(exc), close=True)
                return

        leaseable = method == "POST" and parsed.path in LEASE_PATHS
        if not leaseable:
            self._forward(method, body, lease_id=None)
            return

        model, stream = self._peek_request(body)
        priority_header = self.headers.get("x-local-priority")
        try:
            priority = normalize_priority(priority_header or "fast")
        except ValueError as exc:
            self._send_error_json(400, "bad_priority", detail=str(exc), close=True)
            return
        deadline_s = None
        deadline_header = self.headers.get("x-local-deadline-s")
        if deadline_header:
            try:
                deadline_s = float(deadline_header)
            except ValueError:
                self._send_error_json(400, "bad_deadline", close=True)
                return
            if deadline_s <= 0:
                self._send_error_json(400, "bad_deadline", close=True)
                return
        request_id = self.headers.get("x-local-request-id") or (
            "px-" + uuid.uuid4().hex
        )
        client = self.headers.get("x-local-client") or "proxy"
        request = {
            "request_id": request_id,
            "model": model,
            "priority": priority,
            "client": client,
            "deadline_s": deadline_s,
            "stream": stream,
        }
        try:
            result = self.service.admit_request(request)
        except ValueError as exc:
            self._send_error_json(400, "bad_request", detail=str(exc)[:200], close=True)
            return
        status = int(result["http_status"])
        if status == 202:
            snapshot = self._wait_for_grant(result["lease"]["lease_id"])
            if snapshot is None:
                return
            if snapshot.get("state") == "queued":
                self._send_json(429, self._decision_error(snapshot, "deadline_exceeded"))
                return
            if snapshot.get("state") in ("expired", "cancelled", "failed"):
                self._send_json(
                    429, self._decision_error(snapshot, snapshot.get("reason"))
                )
                return
            activation = self.service.controller.activate(snapshot["lease_id"])
            if int(activation.get("http_status", 500)) != 200:
                self._send_json(
                    503,
                    self._decision_error(snapshot, activation.get("reason", "activate_failed")),
                )
                self.service.controller.release(
                    snapshot["lease_id"], outcome="client_cancel", reason="activate_failed"
                )
                return
            lease_id = snapshot["lease_id"]
        elif status == 200:
            lease_id = result["lease"]["lease_id"]
            activation = self.service.controller.activate(lease_id)
            if int(activation.get("http_status", 500)) != 200:
                self._send_json(
                    503, self._decision_error(result["lease"], "activate_failed")
                )
                self.service.controller.release(
                    lease_id, outcome="client_cancel", reason="activate_failed"
                )
                return
        else:
            self._send_json(status, self.service.format_decision(result), close=True)
            return

        self._forward(method, body, lease_id=lease_id)

    # -- proxy helpers ---------------------------------------------------

    def _conflicting_credentials(self) -> bool:
        auth = self.headers.get("Authorization")
        bf = self.headers.get("x-bf-vk")
        if not auth or not bf:
            return False
        value = auth.strip()
        if value.lower().startswith("bearer "):
            value = value[7:].strip()
        return not hmac.compare_digest(value, bf.strip())

    def _peek_request(self, body: bytes) -> tuple[str | None, bool]:
        if not body:
            return None, False
        try:
            data = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, False
        if not isinstance(data, dict):
            return None, False
        model = data.get("model")
        if not isinstance(model, str):
            model = None
        return model, bool(data.get("stream", False))

    def _upstream_headers(self) -> dict:
        headers = {}
        for key in self.headers.keys():
            lower = key.lower()
            if lower in HOP_BY_HOP:
                continue
            if lower.startswith("x-local-"):
                continue
            if lower in ("host", "content-length", "accept-encoding"):
                continue
            values = self.headers.get_all(key) or []
            if values:
                headers[key] = values[0] if len(values) == 1 else ", ".join(values)
        headers["Accept-Encoding"] = "identity"
        return headers

    def _wait_for_grant(self, lease_id: str) -> dict | None:
        while True:
            snapshot = self.service.controller.lease(lease_id)
            if snapshot is None:
                return None
            if snapshot["state"] != "queued":
                return snapshot
            deadline_at = snapshot.get("deadline_at")
            if deadline_at is not None and self.service.clock.now() >= deadline_at:
                self.service.controller.sweep()
                return self.service.controller.lease(lease_id)
            if self.service.stopping:
                self.service.controller.cancel(lease_id=lease_id)
                self.close_connection = True
                return None
            if self._client_gone():
                self.service.controller.cancel(lease_id=lease_id)
                self.close_connection = True
                return None
            self.service.controller.wait_for_change(0.1)

    def _decision_error(self, snapshot: dict, reason: str) -> dict:
        return {
            "error": {
                "code": reason,
                "message": str(reason).replace("_", " "),
                "retryable": True,
                "lease_id": snapshot.get("lease_id"),
                "state": snapshot.get("state"),
            }
        }

    def _forward(self, method: str, body: bytes, lease_id: str | None) -> None:
        headers = self._upstream_headers()
        if lease_id:
            headers["X-Local-Lease"] = lease_id
        url = self.service.config.upstream_url.rstrip("/") + self.path
        forward_started_at = self.service.clock.now()
        attempts = 0
        response = None
        while True:
            attempts += 1
            self.service.controller.note_upstream_attempt(retry=attempts > 1)
            try:
                response = requests.request(
                    method,
                    url,
                    headers=headers,
                    data=body if method in ("POST", "PUT", "PATCH") else None,
                    stream=True,
                    timeout=(
                        self.service.config.connect_timeout_s,
                        self.service.config.stream_idle_timeout_s,
                    ),
                    allow_redirects=False,
                )
            except requests.RequestException as exc:
                if (
                    lease_id
                    and attempts == 1
                    and self.service.config.retry_upstream_once
                    and self._lease_cancelled(lease_id) is False
                ):
                    self.service.note_upstream_error(type(exc).__name__)
                    continue
                self.service.note_upstream_error(type(exc).__name__)
                if lease_id:
                    self.service.controller.release(
                        lease_id, outcome="failed", reason="upstream_unavailable"
                    )
                self._send_error_json(502, "upstream_unavailable")
                return
            if response.status_code in RETRY_STATUS and attempts == 1 and self.service.config.retry_upstream_once:
                response.close()
                continue
            break

        self.service.note_upstream_status(response.status_code)
        if lease_id:
            if not self.service.controller.attach_upstream(lease_id, response):
                response.close()
                self.service.controller.release(
                    lease_id, outcome="client_cancel", reason="cancelled"
                )
                self._send_error_json(409, "cancelled")
                return
        try:
            if response.status_code >= 500:
                response.close()
                if lease_id:
                    self.service.controller.release(
                        lease_id, outcome="failed", reason="upstream_unavailable"
                    )
                self._send_error_json(502, "upstream_unavailable")
                return
            started_at = forward_started_at
            if response.status_code in (204, 304):
                self._send_proxy_headers(response, lease_id, stream=False)
                self.end_headers()
                if lease_id:
                    self.service.controller.release(
                        lease_id, outcome="completed", reason="completed"
                    )
                return
            if response.status_code >= 400:
                outcome = "failed"
                reason = (
                    "auth_error"
                    if response.status_code in (401, 403)
                    else "upstream_rate_limited"
                    if response.status_code == 429
                    else f"upstream_status_{response.status_code}"
                )
                self._stream_response(
                    response,
                    lease_id,
                    outcome=outcome,
                    reason=reason,
                    tap=None,
                    collect_json=False,
                    started_at=started_at,
                )
                return
            content_type = (response.headers.get("Content-Type") or "").lower()
            is_sse = "text/event-stream" in content_type
            tap = None
            if is_sse:
                tap = SSETap(
                    clock=self.service.clock,
                    started_at=started_at,
                    window_s=self.service.config.metrics_window_s,
                )
            self._stream_response(
                response,
                lease_id,
                outcome="completed",
                reason="completed",
                tap=tap,
                collect_json=not is_sse,
                started_at=started_at,
            )
        finally:
            try:
                response.close()
            except Exception:
                pass
            if lease_id:
                self.service.controller.detach_upstream(lease_id)

    def _lease_cancelled(self, lease_id: str) -> bool:
        snapshot = self.service.controller.lease(lease_id)
        return not snapshot or bool(snapshot.get("cancel_requested"))

    def _send_proxy_headers(self, response, lease_id: str | None, stream: bool = True) -> None:
        self.send_response(response.status_code)
        for key, value in response.headers.items():
            lower = key.lower()
            if lower in HOP_BY_HOP:
                continue
            if lower in ("content-length", "transfer-encoding", "connection"):
                continue
            self.send_header(key, value)
        if stream:
            self.send_header("Transfer-Encoding", "chunked")
        if lease_id:
            self.send_header("X-Local-Lease", lease_id)
        self.end_headers()

    def _write_chunk(self, chunk: bytes) -> None:
        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii") + chunk + b"\r\n")
        self.wfile.flush()

    def _stream_response(
        self,
        response,
        lease_id: str | None,
        *,
        outcome: str,
        reason: str,
        tap: SSETap | None,
        collect_json: bool,
        started_at: float,
    ) -> None:
        collected = bytearray()
        collect_limit = 2 * 1024 * 1024
        read_complete = False
        final_outcome = outcome
        final_reason = reason
        try:
            self._send_proxy_headers(response, lease_id, stream=True)
            last_metric_update = 0.0
            for chunk in response.raw.stream(8192, decode_content=False):
                if not chunk:
                    continue
                if lease_id and self._lease_cancelled(lease_id):
                    final_outcome = "client_cancel"
                    final_reason = "cancelled"
                    self.close_connection = True
                    break
                if tap is not None:
                    tap.feed(chunk)
                if collect_json and len(collected) < collect_limit:
                    collected.extend(chunk[: collect_limit - len(collected)])
                self._write_chunk(chunk)
                if lease_id and tap is not None:
                    now = self.service.clock.now()
                    if now - last_metric_update >= 0.5:
                        self.service.controller.update_stream_metrics(
                            lease_id, tap.result()
                        )
                        last_metric_update = now
            else:
                read_complete = True
                if tap is not None:
                    tap.finish()
            if read_complete:
                # A clean end (including a 4xx body) gets the terminal chunk.
                self._write_chunk(b"")
            usage = None
            if tap is not None:
                usage = tap.result()
            elif collect_json and collected and final_outcome == "completed":
                usage = json_usage_metrics(
                    bytes(collected),
                    started_at,
                    self.service.clock.now(),
                    self.service.config.metrics_window_s,
                )
            if lease_id:
                self.service.controller.release(
                    lease_id, outcome=final_outcome, usage=usage, reason=final_reason
                )
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.close_connection = True
            if lease_id:
                cancelled = self._lease_cancelled(lease_id)
                self.service.controller.release(
                    lease_id,
                    outcome="client_cancel",
                    usage=tap.result() if tap is not None else None,
                    reason="cancelled" if cancelled else "client_gone",
                )
        except requests.RequestException:
            self.close_connection = True
            self.service.controller.note_upstream_error("stream_interrupted")
            if lease_id:
                cancelled = self._lease_cancelled(lease_id)
                self.service.controller.release(
                    lease_id,
                    outcome="client_cancel" if cancelled else "failed",
                    usage=tap.result() if tap is not None else None,
                    reason="cancelled" if cancelled else "upstream_error",
                )
        except (urllib3.exceptions.HTTPError, http_client.HTTPException):
            self.close_connection = True
            self.service.controller.note_upstream_error("stream_interrupted")
            if lease_id:
                cancelled = self._lease_cancelled(lease_id)
                self.service.controller.release(
                    lease_id,
                    outcome="client_cancel" if cancelled else "failed",
                    usage=tap.result() if tap is not None else None,
                    reason="cancelled" if cancelled else "upstream_error",
                )
        except Exception as exc:
            self.close_connection = True
            if lease_id and self._lease_cancelled(lease_id):
                self.service.controller.release(
                    lease_id,
                    outcome="client_cancel",
                    usage=tap.result() if tap is not None else None,
                    reason="cancelled",
                )
            else:
                log.error("proxy stream failed: %s", type(exc).__name__)
                if lease_id:
                    self.service.controller.release(
                        lease_id,
                        outcome="failed",
                        usage=tap.result() if tap is not None else None,
                        reason="proxy_error",
                    )
        finally:
            if lease_id:
                self.service.controller.detach_upstream(lease_id)

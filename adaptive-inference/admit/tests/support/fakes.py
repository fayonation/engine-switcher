"""Deterministic fakes: SSE upstream, capacity command, gate harness, clock."""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import socket
import tempfile
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests

from admit.clock import FakeClock
from admit.server import LocalAdmitService, ServiceConfig

__all__ = [
    "FakeClock",
    "FakeUpstream",
    "GateHarness",
    "default_capacity_payload",
    "http_request",
    "wait_for",
]


def wait_for(predicate, timeout: float = 3.0, interval: float = 0.01):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    return last


class FakeUpstream:
    """Loopback fake Bifrost.  Behaviors are queued per request."""

    def __init__(self):
        self.requests: list[dict] = []
        self._behaviors: deque = deque()
        self._lock = threading.Lock()
        upstream = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "fake-upstream/1"

            def log_message(self, fmt, *args):
                return

            def do_GET(self):  # noqa: N802
                upstream._handle(self)

            def do_POST(self):  # noqa: N802
                upstream._handle(self)

            def do_PUT(self):  # noqa: N802
                upstream._handle(self)

            def do_DELETE(self):  # noqa: N802
                upstream._handle(self)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.block_on_close = False
        self.server.allow_reuse_address = True
        self.thread = threading.Thread(
            target=self.server.serve_forever, name="fake-upstream", daemon=True
        )
        self.thread.start()

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def enqueue(self, behavior) -> None:
        with self._lock:
            self._behaviors.append(behavior)

    def enqueue_json(self, payload, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.enqueue(
            {
                "status": status,
                "headers": {"Content-Type": "application/json"},
                "chunks": [body],
                "chunked": False,
            }
        )

    def enqueue_error(self, status: int, code: str = "upstream_error") -> None:
        self.enqueue_json({"error": {"code": code, "message": code}}, status=status)

    def enqueue_sse(
        self,
        chunks,
        *,
        delay: float = 0.0,
        close_after: bool = False,
        close_at: int | None = None,
    ) -> None:
        self.enqueue(
            {
                "status": 200,
                "headers": {"Content-Type": "text/event-stream"},
                "chunks": [bytes(item) for item in chunks],
                "chunked": True,
                "delay": delay,
                "close_after": close_after,
                "close_at": close_at,
            }
        )

    def _next(self):
        with self._lock:
            if self._behaviors:
                return self._behaviors.popleft()
        return None

    def _handle(self, handler: BaseHTTPRequestHandler) -> None:
        length = int(handler.headers.get("Content-Length") or 0)
        body = handler.rfile.read(length) if length else b""
        record = {
            "method": handler.command,
            "path": handler.path,
            "headers": {key.lower(): value for key, value in handler.headers.items()},
            "body": body,
        }
        with self._lock:
            self.requests.append(record)
        behavior = self._next()
        if callable(behavior):
            behavior(handler, record)
            return
        if behavior is None:
            behavior = {
                "status": 200,
                "headers": {"Content-Type": "application/json"},
                "chunks": [b'{"ok":true}'],
                "chunked": False,
            }
        status = int(behavior.get("status", 200))
        headers = behavior.get("headers") or {}
        chunks = behavior.get("chunks") or []
        chunked = bool(behavior.get("chunked", True))
        delay = float(behavior.get("delay") or 0.0)
        close_after = bool(behavior.get("close_after", False))
        close_at = behavior.get("close_at")

        try:
            handler.send_response(status)
            for key, value in headers.items():
                handler.send_header(key, value)
            handler.send_header("Connection", "close")
            if chunked:
                handler.send_header("Transfer-Encoding", "chunked")
            else:
                total = sum(len(item) for item in chunks)
                handler.send_header("Content-Length", str(total))
            handler.end_headers()

            for index, chunk in enumerate(chunks):
                if delay:
                    time.sleep(delay)
                if chunked:
                    handler.wfile.write(f"{len(chunk):X}\r\n".encode() + chunk + b"\r\n")
                else:
                    handler.wfile.write(chunk)
                handler.wfile.flush()
                if close_at is not None and index + 1 >= close_at:
                    handler.close_connection = True
                    try:
                        handler.connection.shutdown(socket.SHUT_RDWR)
                    except OSError:
                        pass
                    try:
                        handler.connection.close()
                    except OSError:
                        pass
                    return
            if chunked and not close_after:
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
            if close_after:
                handler.close_connection = True
                try:
                    handler.connection.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                try:
                    handler.connection.close()
                except OSError:
                    pass
        except (BrokenPipeError, ConnectionResetError, OSError):
            handler.close_connection = True

    def close(self) -> None:
        try:
            self.server.shutdown()
        except Exception:
            pass
        try:
            self.server.server_close()
        except Exception:
            pass
        if self.thread.is_alive():
            self.thread.join(timeout=2)


def default_capacity_payload(gateway_port: int | None = None, freshness_s: float = 0) -> dict:
    return {
        "schema": 1,
        "sampled_at": "2026-12-06T00:00:00Z",
        "freshness_s": freshness_s,
        "gpu": {
            "total_mib": 16303,
            "used_mib": 3000,
            "free_mib": 13303,
            "source": "fake",
        },
        "ram": {
            "total_mib": 63665,
            "available_mib": 50961,
            "source": "fake",
        },
        "reserve": {"vram_mib": 256},
        "residents": [
            {
                "id": "test-model",
                "port": 18080,
                "engine": "fake",
                "unit": "fake.service",
                "state": "active",
                "health": True,
                "served": "test-model",
                "vram_mib": 2540,
                "ram_mib": 891,
                "peak_vram_mib": 2540,
                "peak_ram_mib": 891,
            }
        ],
        "external_gpu": [],
        "reservations": [],
        "reservations_source": "none",
        "gateway": {"port": gateway_port or 18081, "reachable": True},
        "admission": {
            "gate": "not-running",
            "max_slots": None,
            "active_slots": 0,
            "queued": 0,
        },
        "reasons": [],
    }


class _CapacityScript:
    def __init__(self, root: pathlib.Path):
        self.root = root
        self.payload_path = root / "capacity.json"
        self.log_path = root / "capacity.log"
        self.script_path = root / "fake-local-model"
        self.write_payload(default_capacity_payload())
        self.script_path.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"log = pathlib.Path({str(self.log_path)!r})\n"
            "with log.open('a', encoding='utf-8') as handle:\n"
            "    handle.write(' '.join(sys.argv[1:]) + '\\n')\n"
            "print(pathlib.Path("
            f"{str(self.payload_path)!r}"
            ").read_text(encoding='utf-8'))\n",
            encoding="utf-8",
        )
        os.chmod(self.script_path, 0o700)

    def write_payload(self, payload: dict) -> None:
        self.payload_path.write_text(json.dumps(payload), encoding="utf-8")

    def calls(self) -> list[str]:
        if not self.log_path.exists():
            return []
        return [
            line.strip()
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class GateHarness:
    """Real sidecar on ephemeral loopback ports, fake upstream and capacity."""

    def __init__(
        self,
        *,
        max_slots: int = 1,
        max_queue: int = 32,
        token: bool = True,
        capacity_payload: dict | None = None,
        require_resident_model: bool = False,
        retry_upstream_once: bool = True,
        stream_idle_timeout_s: float = 5.0,
        capacity_stale_s: float = 5.0,
        clock=None,
    ):
        self._tmp = tempfile.TemporaryDirectory(prefix="admit-test-")
        self.root = pathlib.Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.upstream = FakeUpstream()
        self.capacity = _CapacityScript(self.root)
        if capacity_payload is not None:
            self.capacity.write_payload(capacity_payload)
        else:
            self.capacity.write_payload(default_capacity_payload(self.upstream.port))
        self.token_file = self.root / "admit.token"
        if token:
            self.token_file.write_text("test-token-" + "x" * 32 + "\n", encoding="utf-8")
            os.chmod(self.token_file, 0o600)
            self.token = self.token_file.read_text(encoding="utf-8").strip()
        else:
            self.token_file = self.root / "missing.token"
            self.token = None
        config = ServiceConfig(
            inference_port=0,
            control_port=0,
            upstream_url=self.upstream.url,
            max_slots=max_slots,
            max_queue=max_queue,
            token_file=str(self.token_file),
            local_model_cmd=str(self.capacity.script_path),
            capacity_watchdog=False,
            capacity_stale_s=capacity_stale_s,
            require_resident_model=require_resident_model,
            retry_upstream_once=retry_upstream_once,
            stream_idle_timeout_s=stream_idle_timeout_s,
        )
        self.service = LocalAdmitService(
            config, clock=clock, allow_insecure_no_token=not token
        )
        self.service.start()
        self.inference_port = self.service.inference_port
        self.control_port = self.service.control_port

    def control(self, method: str, path: str, body=None, *, token=None, headers=None):
        return http_request(
            self.control_port,
            method,
            path,
            body=body,
            token=self.token if token is None else token,
            headers=headers,
        )

    def proxy(self, path: str, body: bytes, *, headers=None, stream: bool = False, timeout=10):
        merged = {"Content-Type": "application/json"}
        merged.update(headers or {})
        return requests.request(
            "POST",
            f"http://127.0.0.1:{self.inference_port}{path}",
            data=body,
            headers=merged,
            stream=stream,
            timeout=timeout,
            proxies={"http": None, "https": None},
        )

    def close(self) -> None:
        try:
            self.service.stop()
        finally:
            self.upstream.close()
            self._tmp.cleanup()


def http_request(
    port: int,
    method: str,
    path: str,
    *,
    body=None,
    token=None,
    headers=None,
    timeout: float = 5.0,
):
    payload = None
    if body is not None:
        if isinstance(body, (dict, list)):
            payload = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        else:
            payload = bytes(body)
    merged = {"Accept": "application/json"}
    if payload is not None:
        merged["Content-Type"] = "application/json"
        merged["Content-Length"] = str(len(payload))
    if token:
        merged["Authorization"] = f"Bearer {token}"
    if headers:
        merged.update(headers)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=payload, headers=merged)
        response = conn.getresponse()
        data = response.read()
        parsed = None
        try:
            parsed = json.loads(data.decode("utf-8")) if data else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed = None
        return {
            "status": response.status,
            "headers": {key.lower(): value for key, value in response.getheaders()},
            "body": data,
            "json": parsed,
        }
    finally:
        conn.close()

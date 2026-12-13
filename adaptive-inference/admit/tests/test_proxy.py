"""End-to-end sidecar tests against a fake upstream (no GPU, no Bifrost)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import json
import os
import pathlib
import tempfile
import time
import unittest

import requests

from admit.server import ConfigError, ServiceConfig, load_control_token
from admit.tests.support.fakes import GateHarness, wait_for


AUTH = {"Authorization": "Bearer app-key-A", "x-bf-vk": "app-key-A"}


def chat_body(prompt="hello", model="test-model", stream=False):
    return json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": stream,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def success_payload():
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.harness = GateHarness()
        self.addCleanup(self.harness.close)

    def test_control_token_auth_and_endpoints(self):
        unauthenticated = self.harness.control("GET", "/health", token="")
        self.assertEqual(unauthenticated["status"], 401)
        self.assertNotIn(b"test-token", unauthenticated["body"])

        health = self.harness.control("GET", "/health")
        self.assertEqual(health["status"], 200, health["body"])
        self.assertEqual(health["json"]["status"], "ok")
        self.assertEqual(health["json"]["auth"], "token")
        self.assertNotIn(self.harness.token.encode(), health["body"])

        capacity = self.harness.control("GET", "/capacity")
        self.assertEqual(capacity["status"], 200, capacity["body"])
        self.assertIn("capacity --json", capacity["json"]["source"]["command"])
        self.assertEqual(capacity["json"]["gpu"]["free_mib"], 13303)

        admitted = self.harness.control(
            "POST",
            "/admit",
            {
                "request_id": "control-1",
                "model": "test-model",
                "priority": "fast",
                "client": "tester",
                "deadline_s": 60,
            },
        )
        self.assertEqual(admitted["status"], 200, admitted["body"])
        lease_id = admitted["json"]["lease_id"]
        self.assertEqual(admitted["json"]["state"], "granted")
        self.assertEqual(admitted["json"]["slot"], 0)

        duplicate = self.harness.control(
            "POST",
            "/admit",
            {
                "request_id": "control-1",
                "model": "test-model",
                "priority": "fast",
                "client": "tester",
                "deadline_s": 60,
            },
        )
        self.assertEqual(duplicate["status"], 200)
        self.assertTrue(duplicate["json"]["duplicate"])
        self.assertEqual(duplicate["json"]["lease_id"], lease_id)

        mismatch = self.harness.control(
            "POST",
            "/admit",
            {
                "request_id": "control-1",
                "model": "test-model",
                "priority": "lead",
                "client": "tester",
                "deadline_s": 60,
            },
        )
        self.assertEqual(mismatch["status"], 409)
        self.assertEqual(mismatch["json"]["reason"], "duplicate_request_mismatch")

        lease = self.harness.control("GET", f"/leases/{lease_id}")
        self.assertEqual(lease["status"], 200)
        self.assertEqual(lease["json"]["lease"]["state"], "granted")

        released = self.harness.control(
            "POST", "/release", {"lease_id": lease_id, "outcome": "completed"}
        )
        self.assertEqual(released["status"], 200)
        self.assertTrue(released["json"]["released"])
        self.assertEqual(released["json"]["state"], "released")

        queue = self.harness.control("GET", "/queue")
        self.assertEqual(queue["status"], 200)
        self.assertEqual(queue["json"]["count"], 0)

        metrics = self.harness.control("GET", "/metrics")
        self.assertEqual(metrics["status"], 200)
        self.assertEqual(metrics["json"]["slots"]["max"], 1)
        self.assertEqual(metrics["json"]["slots"]["used"], 0)

        bad = self.harness.control(
            "POST",
            "/admit",
            {"request_id": "x", "model": "test-model", "unexpected": True},
        )
        self.assertEqual(bad["status"], 400)

    def test_conflicting_credentials_never_reach_upstream(self):
        response = self.harness.proxy(
            "/v1/chat/completions",
            chat_body(),
            headers={"Authorization": "Bearer key-A", "x-bf-vk": "key-B"},
        )
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.harness.upstream.requests, [])
        self.assertEqual(self.harness.service.controller.counts()["slots_used"], 0)

    def test_auth_and_body_pass_through_byte_for_byte(self):
        self.harness.upstream.enqueue_json(success_payload())
        body = chat_body("CANARY-PROMPT-DO-NOT-LOG-héllo")
        headers = dict(AUTH)
        headers.update(
            {
                "x-local-priority": "lead",
                "x-local-request-id": "px-auth-1",
                "x-local-client": "tester",
                "X-Custom": "kept",
            }
        )
        response = self.harness.proxy("/v1/chat/completions", body, headers=headers)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["id"], "chatcmpl-test")
        self.assertEqual(len(self.harness.upstream.requests), 1)
        record = self.harness.upstream.requests[0]
        self.assertEqual(record["body"], body)
        self.assertEqual(record["headers"].get("authorization"), "Bearer app-key-A")
        self.assertEqual(record["headers"].get("x-bf-vk"), "app-key-A")
        self.assertEqual(record["headers"].get("x-custom"), "kept")
        self.assertNotIn("x-local-priority", record["headers"])
        self.assertNotIn("x-local-request-id", record["headers"])
        self.assertEqual(record["headers"].get("accept-encoding"), "identity")
        self.assertTrue(
            wait_for(
                lambda: self.harness.service.controller.counts()["slots_used"] == 0
            )
        )

        # Content-free status/metrics: the canary prompt never appears.
        for path in ("/metrics", "/health", "/queue"):
            result = self.harness.control("GET", path)
            self.assertEqual(result["status"], 200)
            self.assertNotIn(b"CANARY-PROMPT", result["body"])
            self.assertNotIn(b"app-key-A", result["body"])

    def test_sse_split_frames_are_forwarded_exactly_and_tapped(self):
        frames = [
            b'data: {"id":"1","choices":[{"delta":{"role":"assistant"}}]}\r\n\r\n',
            b'data: {"id":"1","choices":[{"delta":{"content":"he"}}]}\r\n\r\n',
            b'data: {"id":"1","choices":[{"delta":{"content":"ll"}}]}\r\n\r\n',
            b'data: {"id":"1","choices":[{"delta":{"content":"o"}}]}\r\n\r\n',
            b'data: {"id":"1","choices":[],"usage":{"completion_tokens":3}}\r\n\r\n',
            b"data: [DONE]\r\n\r\n",
        ]
        expected = b"".join(frames)
        pieces = [expected[index : index + 7] for index in range(0, len(expected), 7)]
        self.harness.upstream.enqueue_sse(pieces, delay=0.002)
        response = self.harness.proxy(
            "/v1/chat/completions",
            chat_body(stream=True),
            headers=dict(AUTH),
            stream=True,
        )
        self.assertEqual(response.status_code, 200)
        received = b"".join(response.iter_content(chunk_size=None))
        lease_id = response.headers.get("X-Local-Lease")
        response.close()
        self.assertEqual(received, expected)
        self.assertTrue(lease_id)

        terminal = wait_for(
            lambda: self.harness.service.controller.lease(lease_id)["state"]
            in ("released", "expired", "cancelled", "failed")
        )
        self.assertTrue(terminal)
        snapshot = self.harness.service.controller.lease(lease_id)
        self.assertEqual(snapshot["state"], "released")
        self.assertEqual(snapshot["metrics"]["method"], "usage")
        self.assertEqual(snapshot["metrics"]["tokens"], 3)
        self.assertIsNotNone(snapshot["metrics"]["ttft_ms"])
        metrics = self.harness.service.controller.metrics()
        self.assertEqual(metrics["slots"]["used"], 0)
        self.assertEqual(metrics["measurement"]["methods"].get("usage"), 1)

    def test_upstream_5xx_retries_once_before_first_byte(self):
        self.harness.upstream.enqueue_error(500)
        self.harness.upstream.enqueue_json(success_payload())
        response = self.harness.proxy("/v1/chat/completions", chat_body(), headers=dict(AUTH))
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.harness.upstream.requests), 2)
        metrics = self.harness.service.controller.metrics()
        self.assertEqual(metrics["upstream"]["attempts"], 2)
        self.assertEqual(metrics["upstream"]["retries"], 1)
        self.assertTrue(
            wait_for(lambda: self.harness.service.controller.counts()["slots_used"] == 0)
        )

    def test_upstream_5xx_twice_returns_typed_502_and_releases(self):
        self.harness.upstream.enqueue_error(500)
        self.harness.upstream.enqueue_error(502)
        response = self.harness.proxy("/v1/chat/completions", chat_body(), headers=dict(AUTH))
        self.assertEqual(response.status_code, 502, response.text)
        self.assertEqual(response.json()["error"]["code"], "upstream_unavailable")
        self.assertEqual(len(self.harness.upstream.requests), 2)
        metrics = self.harness.service.controller.metrics()
        self.assertEqual(metrics["slots"]["used"], 0)
        self.assertEqual(metrics["leases"]["failed"], 1)

    def test_stream_cut_releases_slot_and_next_request_is_admitted(self):
        frames = [
            b'data: {"id":"1","choices":[{"delta":{"content":"a"}}]}\r\n\r\n',
            b'data: {"id":"1","choices":[{"delta":{"content":"b"}}]}\r\n\r\n',
        ]
        self.harness.upstream.enqueue_sse(frames, close_after=True)
        try:
            response = self.harness.proxy(
                "/v1/chat/completions", chat_body(stream=True), headers=dict(AUTH)
            )
            received = b"".join(response.iter_content(chunk_size=None))
            self.assertEqual(received, b"".join(frames))
        except requests.RequestException:
            pass
        released = wait_for(
            lambda: self.harness.service.controller.counts()["slots_used"] == 0
        )
        self.assertTrue(released)
        metrics = self.harness.service.controller.metrics()
        self.assertEqual(metrics["leases"]["failed"], 1)

        self.harness.upstream.enqueue_json(success_payload())
        response = self.harness.proxy(
            "/v1/chat/completions", chat_body(), headers=dict(AUTH)
        )
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.harness.upstream.requests), 2)

    def test_client_disconnect_releases_lease(self):
        frames = []
        payload = "x" * 8000
        for _ in range(600):
            frames.append(
                b'data: {"choices":[{"delta":{"content":"'
                + payload.encode("ascii")
                + b'"}}]}\n\n'
            )
        self.harness.upstream.enqueue_sse(frames, delay=0.001)
        response = self.harness.proxy(
            "/v1/chat/completions",
            chat_body(stream=True),
            headers=dict(AUTH),
            stream=True,
            timeout=10,
        )
        self.assertEqual(response.status_code, 200)
        next(response.iter_content(chunk_size=1))
        response.close()
        released = wait_for(
            lambda: self.harness.service.controller.counts()["slots_used"] == 0,
            timeout=5,
        )
        self.assertTrue(released, self.harness.service.controller.counts())

    def test_control_cancel_active_stream_releases_slot(self):
        frames = [
            b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            for _ in range(100)
        ]
        self.harness.upstream.enqueue_sse(frames, delay=0.02)
        response = self.harness.proxy(
            "/v1/chat/completions",
            chat_body(stream=True),
            headers=dict(AUTH),
            stream=True,
            timeout=10,
        )
        self.assertEqual(response.status_code, 200)
        lease_id = response.headers.get("X-Local-Lease")
        self.assertTrue(lease_id)
        next(response.iter_content(chunk_size=1))
        cancelled = self.harness.control(
            "POST", "/cancel", {"lease_id": lease_id}
        )
        self.assertEqual(cancelled["status"], 202, cancelled["body"])
        self.assertTrue(cancelled["json"]["pending"])
        try:
            for _ in response.iter_content(chunk_size=None):
                pass
        except requests.RequestException:
            pass
        response.close()
        terminal = wait_for(
            lambda: self.harness.service.controller.lease(lease_id)["state"]
            in ("released", "expired", "cancelled", "failed"),
            timeout=5,
        )
        self.assertTrue(terminal)
        self.assertEqual(
            self.harness.service.controller.lease(lease_id)["state"], "cancelled"
        )
        self.assertEqual(self.harness.service.controller.counts()["slots_used"], 0)

    def test_control_cancel_queued_then_active_release(self):
        first = self.harness.control(
            "POST",
            "/admit",
            {
                "request_id": "a",
                "model": "test-model",
                "priority": "fast",
                "client": "a",
                "deadline_s": 60,
            },
        )
        second = self.harness.control(
            "POST",
            "/admit",
            {
                "request_id": "b",
                "model": "test-model",
                "priority": "fast",
                "client": "b",
                "deadline_s": 60,
            },
        )
        self.assertEqual(first["status"], 200)
        self.assertEqual(second["status"], 202)
        cancelled = self.harness.control(
            "POST", "/cancel", {"lease_id": second["json"]["lease_id"]}
        )
        self.assertEqual(cancelled["status"], 200)
        self.assertEqual(cancelled["json"]["state"], "cancelled")
        released = self.harness.control(
            "POST", "/release", {"lease_id": first["json"]["lease_id"]}
        )
        self.assertEqual(released["status"], 200)
        self.assertEqual(self.harness.service.controller.counts()["queued"], 0)


class BoundaryTests(unittest.TestCase):
    def test_wildcard_and_non_loopback_binds_are_rejected(self):
        for host in ("0.0.0.0", "::", "192.168.1.10", "example.invalid"):
            with self.subTest(host=host):
                with self.assertRaises(ConfigError):
                    ServiceConfig(inference_host=host)

    def test_non_loopback_upstream_is_rejected(self):
        with self.assertRaises(ConfigError):
            ServiceConfig(upstream_url="http://192.168.1.10:18081")

    def test_control_token_file_mode_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            os.chmod(root, 0o700)
            token = root / "admit.token"
            token.write_text("x" * 32, encoding="utf-8")
            os.chmod(token, 0o644)
            with self.assertRaises(ConfigError):
                load_control_token(token)
            os.chmod(token, 0o600)
            self.assertEqual(load_control_token(token), "x" * 32)
            token.unlink()
            token.symlink_to(root / "missing-target")
            with self.assertRaises(ConfigError):
                load_control_token(token)
            token.unlink()
            token.write_text("x" * 32, encoding="utf-8")
            os.chmod(token, 0o600)
            os.chmod(root, 0o755)
            with self.assertRaises(ConfigError):
                load_control_token(token)

    def test_no_token_file_means_loopback_only_without_auth(self):
        harness = GateHarness(token=False)
        self.addCleanup(harness.close)
        health = harness.control("GET", "/health")
        self.assertEqual(health["status"], 200)
        self.assertEqual(health["json"]["auth"], "none")

    def test_get_v1_models_is_forwarded_without_a_lease(self):
        harness = GateHarness()
        self.addCleanup(harness.close)
        response = requests.get(
            f"http://127.0.0.1:{harness.inference_port}/v1/models",
            headers=dict(AUTH),
            timeout=5,
            proxies={"http": None, "https": None},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(harness.upstream.requests), 1)
        self.assertEqual(harness.upstream.requests[0]["method"], "GET")
        metrics = harness.service.controller.metrics()
        self.assertEqual(metrics["slots"]["used"], 0)
        self.assertEqual(metrics["counters"].get("admit_total"), None)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Operator pause/resume and the control status endpoint (no GPU, fake clock)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import unittest

from admit.clock import FakeClock
from admit.controller import AdmissionController
from admit.policy import AdmitConfig
from admit.tests.support.fakes import GateHarness


def request(request_id, **overrides):
    payload = {
        "request_id": request_id,
        "model": "test-model",
        "priority": "fast",
        "client": "test-client",
        "deadline_s": 600,
    }
    payload.update(overrides)
    return payload


class PauseControllerTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.controller = AdmissionController(
            AdmitConfig(max_slots=1, max_queue=8), clock=self.clock
        )

    def test_pause_and_resume_are_idempotent(self):
        self.assertEqual(
            self.controller.pause("maintenance"),
            {"ok": True, "paused": True, "reason": "maintenance"},
        )
        self.assertEqual(
            self.controller.pause("ignored second reason"),
            {"ok": True, "paused": True, "reason": "maintenance"},
        )
        self.assertTrue(self.controller.paused)
        self.assertEqual(
            self.controller.resume(),
            {"ok": True, "paused": False, "reason": None},
        )
        self.assertEqual(
            self.controller.resume(),
            {"ok": True, "paused": False, "reason": None},
        )
        self.assertFalse(self.controller.paused)

    def test_default_reason_and_status_shape(self):
        self.controller.pause()
        status = self.controller.status()
        self.assertEqual(
            set(status),
            {
                "ok", "paused", "reason", "active_slots", "max_slots",
                "effective_max_slots", "floor_cap", "floor_violations",
                "queue", "generation",
            },
        )
        self.assertEqual(status["reason"], "manual_pause")
        self.assertEqual(status["max_slots"], 1)
        self.assertEqual(status["effective_max_slots"], 1)
        self.assertEqual(status["floor_cap"], 1)
        self.assertEqual(status["floor_violations"], 0)
        self.assertEqual(status["queue"], 0)
        self.assertEqual(status["generation"], 1)

    def test_paused_admit_is_denied_without_creating_a_lease(self):
        self.controller.pause("hold")
        result = self.controller.admit(request("paused-1"))
        self.assertEqual(result["http_status"], 503)
        self.assertEqual(result["reason"], "admission_paused")
        self.assertIsNone(result["lease"])
        self.assertEqual(self.controller.debug_state()["leases"], {})
        self.assertEqual(self.controller.counts()["queued"], 0)

    def test_resume_grants_queued_work_via_existing_grant_path(self):
        first = self.controller.admit(request("r1"))
        second = self.controller.admit(request("r2"))
        self.assertEqual(first["http_status"], 200)
        self.assertEqual(second["http_status"], 202)
        lease_id = first["lease"]["lease_id"]
        self.controller.pause()
        self.controller.release(lease_id)
        # A release would normally grant the queue; pause must prevent it.
        self.assertEqual(self.controller.lease(second["lease"]["lease_id"])["state"], "queued")
        self.assertEqual(self.controller.counts()["slots_used"], 0)
        self.controller.resume()
        self.assertEqual(self.controller.lease(second["lease"]["lease_id"])["state"], "granted")
        self.assertEqual(self.controller.counts()["slots_used"], 1)


class ControlApiTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.harness = GateHarness(max_slots=1, clock=self.clock)

    def tearDown(self):
        self.harness.close()

    def test_pause_resume_and_denial_over_http(self):
        first = self.harness.control("POST", "/pause", {"reason": "maintenance"})
        self.assertEqual(first["status"], 200, first["body"])
        self.assertEqual(
            first["json"],
            {"ok": True, "paused": True, "reason": "maintenance"},
        )
        again = self.harness.control("POST", "/pause", {})
        self.assertEqual(again["json"], first["json"])

        status = self.harness.control("GET", "/status")
        self.assertEqual(status["status"], 200, status["body"])
        body = status["json"]
        self.assertTrue(body["ok"])
        self.assertTrue(body["paused"])
        self.assertEqual(body["reason"], "maintenance")
        self.assertEqual(body["active_slots"], 0)
        self.assertEqual(body["max_slots"], 1)
        self.assertEqual(body["effective_max_slots"], 1)
        self.assertEqual(body["floor_cap"], 1)
        self.assertEqual(body["floor_violations"], 0)
        self.assertEqual(body["queue"], 0)
        self.assertIsInstance(body["generation"], int)

        denied = self.harness.control("POST", "/admit", request("http-paused"))
        self.assertEqual(denied["status"], 503, denied["body"])
        self.assertEqual(denied["json"]["reason"], "admission_paused")
        self.assertEqual(denied["json"]["error"]["code"], "admission_paused")
        self.assertEqual(self.harness.service.controller.debug_state()["leases"], {})

        resumed = self.harness.control("POST", "/resume")
        self.assertEqual(resumed["status"], 200, resumed["body"])
        self.assertEqual(
            resumed["json"], {"ok": True, "paused": False, "reason": None}
        )
        self.assertEqual(
            self.harness.control("POST", "/resume")["json"], resumed["json"]
        )
        after = self.harness.control("GET", "/status")
        self.assertFalse(after["json"]["paused"])
        self.assertIsNone(after["json"]["reason"])
        granted = self.harness.control("POST", "/admit", request("http-ok"))
        self.assertEqual(granted["status"], 200, granted["body"])

    def test_pause_accepts_empty_body_and_rejects_bad_fields(self):
        empty = self.harness.control("POST", "/pause")
        self.assertEqual(empty["status"], 200, empty["body"])
        self.assertEqual(empty["json"]["reason"], "manual_pause")
        bad = self.harness.control("POST", "/pause", {"other": 1})
        self.assertEqual(bad["status"], 400, bad["body"])
        bad_reason = self.harness.control("POST", "/pause", {"reason": 7})
        self.assertEqual(bad_reason["status"], 400, bad_reason["body"])

    def test_status_is_token_protected(self):
        unauthenticated = self.harness.control("GET", "/status", token="wrong-token")
        self.assertEqual(unauthenticated["status"], 401, unauthenticated["body"])
        self.assertEqual(
            unauthenticated["json"]["error"]["code"], "auth_required"
        )


if __name__ == "__main__":
    unittest.main()

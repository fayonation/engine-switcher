#!/usr/bin/env python3
"""Floor-violation step-down and timed recovery (fake clock, no GPU)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import unittest

from admit.clock import FakeClock
from admit.controller import AdmissionController
from admit.policy import AdmitConfig
from admit.server import LocalAdmitService, ServiceConfig
from admit.tests.support.fakes import (
    GateHarness,
    default_capacity_payload,
)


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


def violation(controller, lease_id, *, tps=20.0):
    controller.update_stream_metrics(
        lease_id,
        {"floor_status": "violation", "tps_window": tps, "sample": "sufficient"},
    )


class FloorStepDownTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.controller = AdmissionController(
            AdmitConfig(max_slots=3, max_queue=8), clock=self.clock
        )

    def admit_granted(self, name):
        result = self.controller.admit(request(name))
        self.assertEqual(result["http_status"], 200, result)
        return result["lease"]["lease_id"]

    def test_two_consecutive_violations_step_down_once(self):
        lease_id = self.admit_granted("f1")
        violation(self.controller, lease_id)
        self.assertEqual(self.controller.status()["floor_cap"], 3)
        self.assertEqual(self.controller.status()["floor_violations"], 0)
        violation(self.controller, lease_id)
        status = self.controller.status()
        self.assertEqual(status["floor_cap"], 2)
        self.assertEqual(status["floor_violations"], 1)
        self.assertEqual(status["effective_max_slots"], 2)
        events = self.controller.floor_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["reason"], "floor_violation_step_down")
        self.assertEqual(events[0]["lease_id"], lease_id)
        self.assertEqual(events[0]["at"], 1000.0)
        self.assertIn("floor_status=violation", events[0]["detail"])
        # A third violation refreshes the timer but is not a second step-down.
        violation(self.controller, lease_id)
        self.assertEqual(self.controller.status()["floor_violations"], 1)
        self.assertEqual(self.controller.status()["floor_cap"], 2)

    def test_non_consecutive_and_insufficient_samples_do_not_step_down(self):
        first = self.admit_granted("f1")
        second = self.admit_granted("f2")
        violation(self.controller, first)
        self.controller.update_stream_metrics(
            first, {"floor_status": "ok", "tps_window": 80.0}
        )
        violation(self.controller, first)
        self.controller.update_stream_metrics(
            first, {"floor_status": "insufficient_sample", "tps_window": 20.0}
        )
        violation(self.controller, first)
        violation(self.controller, second)
        status = self.controller.status()
        self.assertEqual(status["floor_cap"], 3)
        self.assertEqual(status["floor_violations"], 0)
        self.assertEqual(self.controller.floor_events(), [])

    def test_step_down_blocks_new_grants_until_recovery(self):
        ids = [self.admit_granted(f"f{index}") for index in range(3)]
        queued = self.controller.admit(request("f4"))
        self.assertEqual(queued["http_status"], 202, queued)
        queued_id = queued["lease"]["lease_id"]

        violation(self.controller, ids[0])
        violation(self.controller, ids[0])
        self.assertEqual(self.controller.status()["floor_cap"], 2)

        self.controller.release(ids[0])
        self.assertEqual(
            self.controller.lease(queued_id)["state"],
            "queued",
            "a freed slot must not be re-granted above the floor cap",
        )
        self.assertEqual(self.controller.counts()["effective_max_slots"], 2)

        self.clock.advance(61.0)
        self.controller.sweep()
        status = self.controller.status()
        self.assertEqual(status["floor_cap"], 3)
        self.assertEqual(self.controller.lease(queued_id)["state"], "granted")
        reasons = [event["reason"] for event in self.controller.floor_events()]
        self.assertEqual(reasons, ["floor_violation_step_down", "floor_recovered"])

    def test_fresh_violation_restarts_the_recovery_window(self):
        lease_id = self.admit_granted("f1")
        violation(self.controller, lease_id)
        violation(self.controller, lease_id)
        self.clock.advance(50.0)
        violation(self.controller, lease_id)
        violation(self.controller, lease_id)
        self.clock.advance(50.0)
        self.assertEqual(self.controller.status()["floor_cap"], 2)
        self.clock.advance(11.0)
        self.assertEqual(self.controller.status()["floor_cap"], 3)
        self.assertEqual(self.controller.status()["floor_violations"], 1)

    def test_step_down_never_exceeds_a_one_slot_cap(self):
        single = AdmissionController(AdmitConfig(max_slots=1), clock=self.clock)
        lease_id = single.admit(request("solo"))["lease"]["lease_id"]
        violation(single, lease_id)
        violation(single, lease_id)
        self.assertEqual(single.status()["floor_cap"], 1)
        self.assertEqual(single.status()["effective_max_slots"], 1)


class FloorServiceSurfaceTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        payload = default_capacity_payload()
        payload["residents"][0]["slots"] = 3
        self.harness = GateHarness(
            max_slots=3, clock=self.clock, capacity_payload=payload
        )

    def tearDown(self):
        self.harness.close()

    def test_status_and_metrics_expose_step_down_and_dated_log(self):
        granted = []
        for index in range(3):
            result = self.harness.control("POST", "/admit", request(f"m{index}"))
            self.assertEqual(result["status"], 200, result["body"])
            granted.append(result["json"]["lease_id"])
        self.assertEqual(
            self.harness.service.controller.status()["effective_max_slots"], 3
        )

        violation(self.harness.service.controller, granted[0])
        violation(self.harness.service.controller, granted[0])

        status = self.harness.control("GET", "/status")
        self.assertEqual(status["status"], 200, status["body"])
        self.assertEqual(status["json"]["floor_cap"], 2)
        self.assertEqual(status["json"]["floor_violations"], 1)
        self.assertEqual(status["json"]["effective_max_slots"], 2)

        with self.assertLogs("local_admit", level="WARNING") as captured:
            metrics = self.harness.control("GET", "/metrics")
        self.assertEqual(metrics["status"], 200, metrics["body"])
        floor = metrics["json"]["floor"]
        self.assertEqual(floor["cap"], 2)
        self.assertEqual(floor["violations"], 1)
        self.assertEqual(floor["effective_max_slots"], 2)
        self.assertEqual(floor["last_event"]["reason"], "floor_violation_step_down")
        self.assertIn("T", floor["last_event"]["at"])
        self.assertIn("Z", floor["last_event"]["at"])
        self.assertIn("2026-", floor["last_event"]["at"])
        self.assertTrue(
            any("floor_violation_step_down" in line for line in captured.output),
            captured.output,
        )
        self.assertTrue(
            any("reason=floor_violation_step_down" in line for line in captured.output),
            captured.output,
        )


class FloorEventSerializationTests(unittest.TestCase):
    def test_events_are_plain_json_safe_dicts(self):
        import json

        controller = AdmissionController(AdmitConfig(max_slots=2), clock=FakeClock())
        lease_id = controller.admit(request("j1"))["lease"]["lease_id"]
        violation(controller, lease_id)
        violation(controller, lease_id)
        service = LocalAdmitService(
            ServiceConfig(
                inference_port=0,
                control_port=0,
                token_file=str(Path("/nonexistent/token")),
            ),
            controller=controller,
            allow_insecure_no_token=True,
        )
        floor = service.metrics_payload()["floor"]
        json.dumps(floor)
        self.assertEqual(floor["last_event"]["at_monotonic"], 1000.0)
        self.assertIsInstance(floor["last_event"]["at"], str)
        self.assertIsInstance(floor["last_event"]["seq"], int)


if __name__ == "__main__":
    unittest.main()

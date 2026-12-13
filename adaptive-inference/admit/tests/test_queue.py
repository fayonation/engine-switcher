"""Queue priority, FIFO, aging/fairness and deadlines (ADM-04, ADM-13)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import unittest

from admit.clock import FakeClock
from admit.controller import AdmissionController
from admit.policy import AdmitConfig


def make_controller(**overrides):
    clock = FakeClock()
    options = {
        "max_slots": 1,
        "max_queue": 32,
        "lease_grace_s": 2.0,
        "max_lease_ttl_s": 1000.0,
    }
    options.update(overrides)
    return AdmissionController(AdmitConfig(**options), clock=clock), clock


def request(request_id, priority="fast", client=None, deadline_s=60):
    return {
        "request_id": request_id,
        "model": "test-model",
        "priority": priority,
        "client": client or request_id,
        "deadline_s": deadline_s,
    }


class QueueOrderTests(unittest.TestCase):
    def test_strict_priority_then_fifo_within_class(self):
        controller, _clock = make_controller()
        controller.admit(request("holder", client="holder"))
        order = [
            ("b1", "bulk"),
            ("b2", "bulk"),
            ("f1", "fast"),
            ("f2", "fast"),
            ("l1", "lead"),
        ]
        ids = {}
        for request_id, priority in order:
            result = controller.admit(request(request_id, priority=priority))
            self.assertEqual(result["http_status"], 202)
            ids[request_id] = result["lease"]["lease_id"]

        expected = ["l1", "f1", "f2", "b1", "b2"]
        for expected_id in expected:
            controller.release(
                [lease for lease in controller._leases.values() if lease.state == "granted"][0].lease_id,
                outcome="completed",
            )
            granted = [
                lease.request_id
                for lease in controller._leases.values()
                if lease.state == "granted"
            ]
            self.assertEqual(granted, [expected_id])
        controller.release(
            [lease for lease in controller._leases.values() if lease.state == "granted"][0].lease_id,
            outcome="completed",
        )
        self.assertEqual(controller.counts()["queued"], 0)
        self.assertEqual(controller.counts()["slots_used"], 0)
        self.assertTrue(all(controller.lease(lease_id) for lease_id in ids.values()))

    def test_queue_positions_and_wait_estimate(self):
        controller, _clock = make_controller()
        controller.admit(request("holder", client="holder"))
        bulk = controller.admit(request("bulk", priority="bulk", client="bulk"))["lease"]
        fast = controller.admit(request("fast", priority="fast", client="fast"))["lease"]
        queue = controller.queue()
        self.assertEqual([item["request_id"] for item in queue], ["fast", "bulk"])
        self.assertEqual(queue[0]["queue_position"], 1)
        self.assertEqual(queue[1]["queue_position"], 2)
        self.assertGreater(queue[0]["estimated_wait_ms"], 0)
        self.assertGreater(
            queue[1]["estimated_wait_ms"], queue[0]["estimated_wait_ms"]
        )
        self.assertEqual(controller.lease(fast["lease_id"])["queue_position"], 1)
        self.assertEqual(controller.lease(bulk["lease_id"])["queue_position"], 2)

    def test_long_waiting_bulk_does_not_jump_a_fast_worker(self):
        controller, clock = make_controller()
        controller.admit(request("holder", client="holder"))
        controller.admit(request("old-bulk", priority="bulk", client="bulk"))
        clock.advance(300)
        controller.admit(request("fresh-fast", priority="fast", client="fast"))
        holder = [
            lease for lease in controller._leases.values() if lease.state == "granted"
        ][0]
        controller.release(holder.lease_id, outcome="completed")
        granted = [
            lease.request_id
            for lease in controller._leases.values()
            if lease.state == "granted"
        ]
        self.assertEqual(granted, ["fresh-fast"])

    def test_fifo_within_class(self):
        controller, clock = make_controller()
        controller.admit(request("holder", client="holder"))
        for index in range(5):
            controller.admit(request(f"b{index}", priority="bulk", client=f"c{index}"))
            clock.advance(1)
        holder = [
            lease for lease in controller._leases.values() if lease.state == "granted"
        ][0]
        controller.release(holder.lease_id, outcome="completed")
        expected = [f"b{index}" for index in range(5)]
        for expected_id in expected:
            granted = [
                lease.request_id
                for lease in controller._leases.values()
                if lease.state == "granted"
            ]
            self.assertEqual(granted, [expected_id])
            controller.release(
                [
                    lease.lease_id
                    for lease in controller._leases.values()
                    if lease.state == "granted"
                ][0],
                outcome="completed",
            )

    def test_client_fairness_ages_a_bursty_client_back(self):
        controller, clock = make_controller()
        # Give client "noisy" several recent admissions, then hold the slot.
        for index in range(3):
            lease = controller.admit(
                request(f"noisy-{index}", client="noisy")
            )["lease"]
            controller.release(lease["lease_id"], outcome="completed")
            clock.advance(0.1)
        holder = controller.admit(request("holder", client="noisy"))["lease"]
        self.assertEqual(holder["state"], "granted")
        clock.advance(1)
        noisy = controller.admit(request("noisy-queued", client="noisy"))["lease"]
        clock.advance(1)
        quiet = controller.admit(request("quiet-queued", client="quiet"))["lease"]
        self.assertEqual(noisy["state"], "queued")
        self.assertEqual(quiet["state"], "queued")
        controller.release(holder["lease_id"], outcome="completed")
        self.assertEqual(controller.lease(quiet["lease_id"])["state"], "granted")
        self.assertEqual(controller.lease(noisy["lease_id"])["state"], "queued")

    def test_queue_deadline_expires_and_never_grants(self):
        controller, clock = make_controller()
        controller.admit(request("holder", client="holder"))
        waiting = controller.admit(request("waiting", deadline_s=5))["lease"]
        self.assertEqual(waiting["state"], "queued")
        clock.advance(6)
        controller.sweep()
        expired = controller.lease(waiting["lease_id"])
        self.assertEqual(expired["state"], "expired")
        self.assertEqual(expired["outcome"], "deadline_exceeded")
        self.assertEqual(controller.counts()["queued"], 0)
        self.assertEqual(controller.counts()["slots_used"], 1)
        # The slot is still held by the active stream and is not double-granted.
        self.assertEqual(controller.counts()["active"], 0)
        self.assertEqual(controller.counts()["granted"], 1)


if __name__ == "__main__":
    unittest.main()

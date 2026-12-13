"""Atomic admission and the lease state machine (ADM-02, ADM-14, ADM-17)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import threading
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


def request(request_id, **overrides):
    payload = {
        "request_id": request_id,
        "model": "test-model",
        "priority": "fast",
        "client": "client-a",
        "deadline_s": 60,
    }
    payload.update(overrides)
    return payload


class FakeHandle:
    def __init__(self):
        self.closed = 0

    def close(self):
        self.closed += 1


class AtomicAdmissionTests(unittest.TestCase):
    def test_single_slot_is_atomic_under_threads(self):
        controller, _clock = make_controller(max_slots=1, max_queue=32)
        workers = 16
        barrier = threading.Barrier(workers)
        results = []
        lock = threading.Lock()

        def submit(index):
            barrier.wait()
            result = controller.admit(request(f"r{index}", client=f"c{index}"))
            with lock:
                results.append(result)

        threads = [threading.Thread(target=submit, args=(index,)) for index in range(workers)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())

        granted = [item for item in results if item["http_status"] == 200]
        queued = [item for item in results if item["http_status"] == 202]
        self.assertEqual(len(granted), 1, results)
        self.assertEqual(len(queued), workers - 1)
        self.assertEqual(controller.counts()["slots_used"], 1)
        self.assertEqual(controller.counts()["queued"], workers - 1)
        lease_ids = {
            item["lease"]["lease_id"] for item in results if item.get("lease")
        }
        self.assertEqual(len(lease_ids), workers)

        winner = granted[0]["lease"]
        replay = controller.admit(request(winner["request_id"], client=winner["client"]))
        self.assertEqual(replay["http_status"], 200)
        self.assertTrue(replay["duplicate"])
        self.assertEqual(replay["lease"]["lease_id"], winner["lease_id"])
        self.assertEqual(controller.counts()["slots_used"], 1)

        mismatch = controller.admit(request(winner["request_id"], priority="lead"))
        self.assertEqual(mismatch["http_status"], 409)
        self.assertEqual(mismatch["reason"], "duplicate_request_mismatch")

    def test_two_slots_grant_exactly_two(self):
        controller, _clock = make_controller(max_slots=2)
        first = controller.admit(request("a", client="a"))
        second = controller.admit(request("b", client="b"))
        third = controller.admit(request("c", client="c"))
        self.assertEqual(first["http_status"], 200)
        self.assertEqual(second["http_status"], 200)
        self.assertEqual(third["http_status"], 202)
        self.assertEqual(controller.counts()["slots_used"], 2)
        self.assertEqual(controller.counts()["queued"], 1)
        self.assertEqual(
            sorted([first["lease"]["slot"], second["lease"]["slot"]]), [0, 1]
        )

    def test_queue_full_and_per_client_bound(self):
        controller, _clock = make_controller(max_slots=1, max_queue=1)
        controller.admit(request("a", client="a"))
        self.assertEqual(controller.admit(request("b", client="b"))["http_status"], 202)
        full = controller.admit(request("c", client="c"))
        self.assertEqual(full["http_status"], 429)
        self.assertEqual(full["reason"], "queue_full")

        controller, _clock = make_controller(
            max_slots=1, max_queue=10, max_queued_per_client=1
        )
        controller.admit(request("a", client="same"))
        self.assertEqual(controller.admit(request("b", client="same"))["http_status"], 202)
        second = controller.admit(request("c", client="same"))
        self.assertEqual(second["http_status"], 429)
        self.assertEqual(second["reason"], "client_queue_full")

    def test_class_queue_bound(self):
        controller, _clock = make_controller(
            max_slots=1, max_queue=10, class_queue_limit={"lead": 1, "fast": 1, "bulk": 1, "slow": 1}
        )
        controller.admit(request("holder"))
        self.assertEqual(controller.admit(request("f1"))["http_status"], 202)
        second = controller.admit(request("f2"))
        self.assertEqual(second["http_status"], 429)
        self.assertEqual(second["reason"], "class_queue_full")

    def test_load_required_hard_reject_creates_no_lease(self):
        controller, _clock = make_controller()
        result = controller.admit(request("a"), hard_reject="load_required")
        self.assertEqual(result["http_status"], 409)
        self.assertEqual(result["reason"], "load_required")
        self.assertEqual(controller.counts()["leases_tracked"], 0)
        self.assertEqual(controller.counts()["slots_used"], 0)


class LeaseReleaseTests(unittest.TestCase):
    def test_release_complete(self):
        controller, _clock = make_controller()
        granted = controller.admit(request("a"))["lease"]
        released = controller.release(granted["lease_id"], outcome="completed")
        self.assertEqual(released["http_status"], 200)
        self.assertEqual(released["lease"]["state"], "released")
        self.assertEqual(controller.counts()["slots_used"], 0)
        self.assertEqual(controller.counts()["queued"], 0)

    def test_release_cancel_queued(self):
        controller, _clock = make_controller()
        controller.admit(request("a"))
        queued = controller.admit(request("b"))["lease"]
        result = controller.cancel(lease_id=queued["lease_id"])
        self.assertEqual(result["http_status"], 200)
        self.assertEqual(result["lease"]["state"], "cancelled")
        self.assertEqual(controller.counts()["queued"], 0)
        self.assertEqual(controller.counts()["slots_used"], 1)

    def test_release_cancel_active_closes_upstream_once(self):
        controller, _clock = make_controller()
        granted = controller.admit(request("a"))["lease"]
        controller.activate(granted["lease_id"])
        handle = FakeHandle()
        self.assertTrue(controller.attach_upstream(granted["lease_id"], handle))
        result = controller.cancel(lease_id=granted["lease_id"])
        self.assertEqual(result["http_status"], 202)
        self.assertTrue(result["pending"])
        self.assertEqual(handle.closed, 1)
        # Slot stays held until the stream handler unwinds exactly once.
        self.assertEqual(controller.counts()["slots_used"], 1)
        released = controller.release(
            granted["lease_id"], outcome="client_cancel", reason="client_gone"
        )
        self.assertEqual(released["lease"]["state"], "cancelled")
        self.assertEqual(controller.counts()["slots_used"], 0)

    def test_release_timeout_sweeper(self):
        controller, clock = make_controller(lease_grace_s=2.0)
        granted = controller.admit(request("a", deadline_s=10))["lease"]
        self.assertEqual(granted["state"], "granted")
        clock.advance(13)
        controller.sweep()
        state = controller.lease(granted["lease_id"])
        self.assertEqual(state["state"], "expired")
        self.assertEqual(state["outcome"], "lease_ttl_exceeded")
        self.assertEqual(controller.counts()["slots_used"], 0)
        self.assertEqual(controller.counts()["queued"], 0)
        # A late engine event cannot free a second time.
        again = controller.release(granted["lease_id"], outcome="completed")
        self.assertEqual(again["http_status"], 200)
        self.assertTrue(again["duplicate"])
        self.assertEqual(controller.counts()["slots_used"], 0)

    def test_release_engine_error_and_generation_fencing(self):
        controller, _clock = make_controller()
        granted = controller.admit(request("a"))["lease"]
        stale = controller.release(
            granted["lease_id"], outcome="engine_error", generation=99
        )
        self.assertEqual(stale["http_status"], 409)
        self.assertEqual(controller.counts()["slots_used"], 1)
        failed = controller.release(granted["lease_id"], outcome="engine_error")
        self.assertEqual(failed["lease"]["state"], "failed")
        self.assertEqual(controller.counts()["slots_used"], 0)

    def test_state_machine_history(self):
        controller, _clock = make_controller()
        granted = controller.admit(request("a"))["lease"]
        self.assertEqual(
            [entry["state"] for entry in granted["history"]],
            ["requested", "granted"],
        )
        controller.activate(granted["lease_id"])
        active = controller.lease(granted["lease_id"])
        self.assertEqual(
            [entry["state"] for entry in active["history"]],
            ["requested", "granted", "active"],
        )
        released = controller.release(granted["lease_id"], outcome="completed")["lease"]
        self.assertEqual(
            [entry["state"] for entry in released["history"]],
            ["requested", "granted", "active", "released"],
        )

        controller2, _clock2 = make_controller()
        controller2.admit(request("holder"))
        waiting = controller2.admit(request("waiting"))["lease"]
        self.assertEqual(
            [entry["state"] for entry in waiting["history"]],
            ["requested", "queued"],
        )
        controller2.release(
            [lease for lease in controller2._leases.values() if lease.state == "granted"][
                0
            ].lease_id,
            outcome="completed",
        )
        granted_waiting = controller2.lease(waiting["lease_id"])
        self.assertEqual(
            [entry["state"] for entry in granted_waiting["history"]],
            ["requested", "queued", "granted"],
        )
        controller2.activate(waiting["lease_id"])
        controller2.release(waiting["lease_id"], outcome="completed")
        final = controller2.lease(waiting["lease_id"])
        self.assertEqual(
            [entry["state"] for entry in final["history"]],
            ["requested", "queued", "granted", "active", "released"],
        )

    def test_duplicate_release_does_not_free_the_next_lease(self):
        controller, _clock = make_controller()
        first = controller.admit(request("a"))["lease"]
        second = controller.admit(request("b", client="b"))["lease"]
        controller.release(first["lease_id"], outcome="completed")
        self.assertEqual(controller.lease(second["lease_id"])["state"], "granted")
        again = controller.release(first["lease_id"], outcome="completed")
        self.assertTrue(again["duplicate"])
        self.assertEqual(controller.counts()["slots_used"], 1)
        self.assertEqual(controller.lease(second["lease_id"])["state"], "granted")

    def test_restart_drops_leases_and_advances_generation(self):
        controller, _clock = make_controller()
        first = controller.admit(request("a"))["lease"]
        controller.activate(first["lease_id"])
        queued = controller.admit(request("b", client="b"))["lease"]
        self.assertEqual(queued["state"], "queued")
        result = controller.restart()
        self.assertEqual(result["dropped"], 2)
        self.assertEqual(result["generation"], 2)
        self.assertEqual(controller.counts()["slots_used"], 0)
        self.assertEqual(controller.counts()["queued"], 0)
        self.assertEqual(controller.lease(first["lease_id"])["state"], "failed")
        stale = controller.release(first["lease_id"], outcome="completed", generation=1)
        self.assertEqual(stale["http_status"], 409)
        new = controller.admit(request("c", client="c"))
        self.assertEqual(new["http_status"], 200)
        self.assertEqual(new["lease"]["generation"], 2)
        self.assertEqual(controller.counts()["slots_used"], 1)

    def test_no_lease_leak_over_repeated_cycles(self):
        controller, _clock = make_controller()
        seen = set()
        for index in range(50):
            granted = controller.admit(request(f"r{index}", client=f"c{index % 3}"))
            self.assertEqual(granted["http_status"], 200)
            lease_id = granted["lease"]["lease_id"]
            self.assertNotIn(lease_id, seen)
            seen.add(lease_id)
            controller.activate(lease_id)
            controller.release(lease_id, outcome="completed")
            self.assertEqual(controller.counts()["slots_used"], 0)
            self.assertEqual(controller.counts()["queued"], 0)
        self.assertEqual(len(seen), 50)

    def test_slow_lane_is_separate_from_fast(self):
        controller, _clock = make_controller(max_slots=2, slow_active_limit=1)
        slow_one = controller.admit(request("s1", priority="slow", client="s"))
        self.assertEqual(slow_one["http_status"], 200)
        slow_two = controller.admit(request("s2", priority="slow", client="s2"))
        self.assertEqual(slow_two["http_status"], 202)
        fast = controller.admit(request("f1", priority="fast", client="f"))
        self.assertEqual(fast["http_status"], 200)
        controller.release(slow_one["lease"]["lease_id"], outcome="completed")
        self.assertEqual(
            controller.lease(slow_two["lease"]["lease_id"])["state"], "granted"
        )


class BlockerTests(unittest.TestCase):
    def test_blockers_queue_and_recover(self):
        controller, _clock = make_controller()
        controller.set_blockers(["telemetry_stale"])
        result = controller.admit(request("a"))
        self.assertEqual(result["http_status"], 202)
        self.assertEqual(result["reason"], "telemetry_stale")
        self.assertEqual(controller.counts()["slots_used"], 0)
        controller.set_blockers([])
        self.assertEqual(controller.lease(result["lease"]["lease_id"])["state"], "granted")
        self.assertEqual(controller.counts()["slots_used"], 1)

    def test_queue_full_under_blocker_returns_503(self):
        controller, _clock = make_controller(max_slots=1, max_queue=1)
        controller.set_blockers(["upstream_unavailable"])
        controller.admit(request("a"))
        result = controller.admit(request("b"))
        self.assertEqual(result["http_status"], 503)
        self.assertEqual(result["reason"], "upstream_unavailable")
        self.assertEqual(result["detail"], "queue_full")


if __name__ == "__main__":
    unittest.main()

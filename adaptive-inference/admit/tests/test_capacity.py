"""Capacity source: fixed argv, ~1 s cache, stale/missing fails closed."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import os
import pathlib
import tempfile
import unittest

from admit.capacity import CapacityProvider, CapacityView, parse_capacity_payload
from admit.clock import FakeClock
from admit.tests.support.fakes import (
    GateHarness,
    _CapacityScript,
    default_capacity_payload,
)


class CapacityProviderTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="admit-cap-")
        self.root = pathlib.Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.script = _CapacityScript(self.root)
        self.clock = FakeClock()
        self.provider = CapacityProvider(
            command=str(self.script.script_path),
            clock=self.clock,
            cache_ttl_s=1.0,
            stale_after_s=5.0,
            timeout_s=2.0,
        )

    def tearDown(self):
        self._tmp.cleanup()

    def test_fixed_argv_and_cache(self):
        first = self.provider.get()
        self.assertTrue(first.ok)
        self.assertFalse(first.stale)
        self.assertEqual(self.script.calls(), ["capacity --json"])
        self.assertEqual(first.snapshot["gpu"]["free_mib"], 13303)
        self.assertEqual(first.blockers(), [])

        self.clock.advance(0.5)
        second = self.provider.get()
        self.assertTrue(second.ok)
        self.assertEqual(self.script.calls(), ["capacity --json"])

        self.clock.advance(0.6)
        third = self.provider.get()
        self.assertTrue(third.ok)
        self.assertEqual(self.script.calls(), ["capacity --json", "capacity --json"])

        self.provider.get(force=True)
        self.assertEqual(len(self.script.calls()), 3)

    def test_stale_capacity_fails_closed(self):
        payload = default_capacity_payload(freshness_s=30)
        self.script.write_payload(payload)
        view = self.provider.get()
        self.assertFalse(view.ok)
        self.assertTrue(view.stale)
        self.assertEqual(view.error, "stale")
        self.assertIn("telemetry_stale", view.blockers())
        self.assertEqual(view.snapshot["gpu"]["free_mib"], 13303)  # last real sample

    def test_command_failure_has_no_fabricated_numbers(self):
        provider = CapacityProvider(
            command="/bin/false", clock=self.clock, cache_ttl_s=0, stale_after_s=5
        )
        view = provider.get()
        self.assertFalse(view.ok)
        self.assertTrue(view.stale)
        self.assertEqual(view.error, "exit_1")
        self.assertIsNone(view.snapshot)
        payload = view.as_dict()
        self.assertIsNone(payload["gpu"])
        self.assertIsNone(payload["ram"])
        self.assertIsNone(payload["sampled_at"])
        self.assertIn("telemetry_stale", view.blockers())

    def test_invalid_json_fails_closed(self):
        script = self.root / "bad-local-model"
        script.write_text("#!/bin/sh\nprintf 'not json\\n'\n", encoding="utf-8")
        os.chmod(script, 0o700)
        provider = CapacityProvider(command=str(script), clock=self.clock, cache_ttl_s=0)
        view = provider.get()
        self.assertFalse(view.ok)
        self.assertEqual(view.error, "invalid_json")

    def test_missing_gpu_or_ram_is_not_zero(self):
        payload = default_capacity_payload()
        payload["gpu"] = None
        self.script.write_payload(payload)
        view = self.provider.get()
        self.assertTrue(view.ok)
        self.assertIn("telemetry_unavailable", view.blockers())
        self.assertIsNone(view.snapshot["gpu"])

        payload = default_capacity_payload()
        payload["ram"] = None
        self.script.write_payload(payload)
        self.clock.advance(2)
        view = self.provider.get()
        self.assertTrue(view.ok)
        self.assertIn("telemetry_unavailable", view.blockers())

    def test_zero_total_gpu_is_invalid(self):
        payload = default_capacity_payload()
        payload["gpu"]["total_mib"] = 0
        self.script.write_payload(payload)
        view = self.provider.get()
        self.assertTrue(view.ok)
        self.assertIn("telemetry_unavailable", view.blockers())

    def test_gateway_unreachable_blocks_admission(self):
        payload = default_capacity_payload()
        payload["gateway"]["reachable"] = False
        self.script.write_payload(payload)
        view = self.provider.get()
        self.assertTrue(view.ok)
        self.assertIn("upstream_unavailable", view.blockers())

    def test_residency_check_is_opt_in(self):
        view = self.provider.get()
        self.assertEqual(view.blockers("other-model", require_resident=False), [])
        self.assertIn(
            "model_not_resident", view.blockers("other-model", require_resident=True)
        )
        self.assertEqual(view.blockers("test-model", require_resident=True), [])

    def test_parse_rejects_non_object(self):
        with self.assertRaises(ValueError):
            parse_capacity_payload("[]")
        with self.assertRaises(ValueError):
            parse_capacity_payload('{"gpu": []}')

    def test_snapshot_none_view_has_no_numbers(self):
        view = CapacityView(
            ok=False,
            stale=True,
            age_s=None,
            snapshot=None,
            error="command_not_found",
            fetched_at=None,
            gateway_reachable=None,
        )
        payload = view.as_dict()
        for key in ("gpu", "ram", "residents", "reservations", "sampled_at"):
            self.assertIsNone(payload[key])


class CapacityAdmissionTests(unittest.TestCase):
    def test_stale_capacity_queues_then_recovers(self):
        clock = FakeClock()
        harness = GateHarness(
            capacity_payload=default_capacity_payload(freshness_s=30), clock=clock
        )
        self.addCleanup(harness.close)
        first = harness.control(
            "POST",
            "/admit",
            {
                "request_id": "stale-1",
                "model": "test-model",
                "priority": "fast",
                "client": "c1",
                "deadline_s": 120,
            },
        )
        self.assertEqual(first["status"], 202, first["body"])
        self.assertEqual(first["json"]["reason"], "telemetry_stale")
        self.assertEqual(first["json"]["state"], "queued")
        self.assertEqual(harness.service.controller.counts()["slots_used"], 0)

        harness.capacity.write_payload(default_capacity_payload(freshness_s=0))
        clock.advance(1.2)
        second = harness.control(
            "POST",
            "/admit",
            {
                "request_id": "fresh-1",
                "model": "test-model",
                "priority": "fast",
                "client": "c2",
                "deadline_s": 120,
            },
        )
        self.assertEqual(second["status"], 202, second["body"])
        first_lease = harness.service.controller.lease_for_request("stale-1")
        self.assertEqual(first_lease["state"], "granted")
        self.assertEqual(second["json"]["state"], "queued")
        self.assertEqual(harness.service.controller.counts()["slots_used"], 1)


    def test_health_reports_live_capacity_age(self):
        clock = FakeClock()
        harness = GateHarness(clock=clock)
        self.addCleanup(harness.close)
        first = harness.control("GET", "/capacity")
        self.assertEqual(first["status"], 200)
        self.assertFalse(first["json"]["stale"])
        clock.advance(6)
        health = harness.control("GET", "/health")
        self.assertEqual(health["status"], 200)
        self.assertTrue(health["json"]["capacity"]["stale"])
        self.assertFalse(health["json"]["capacity"]["ok"])
        self.assertGreater(health["json"]["capacity"]["age_s"], 5)


if __name__ == "__main__":
    unittest.main()

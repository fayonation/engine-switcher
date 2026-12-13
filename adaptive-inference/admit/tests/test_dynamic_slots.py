#!/usr/bin/env python3
"""Dynamic slot tests: the gate follows the resident engine's configured slots."""
import unittest
from pathlib import Path

from admit.capacity import CapacityView
from admit.controller import AdmissionController
from admit.policy import AdmitConfig
from admit.server import LocalAdmitService, ServiceConfig


def view(residents, *, ok=True, stale=False):
    return CapacityView(ok=ok, stale=stale, age_s=0.0,
                        snapshot={"residents": residents} if residents is not None else None,
                        error=None, fetched_at=0.0, gateway_reachable=True)


class DynamicSlotTests(unittest.TestCase):
    def setUp(self):
        self.controller = AdmissionController(AdmitConfig(max_slots=3))
        self.service = LocalAdmitService(
            ServiceConfig(inference_port=0, control_port=0,
                          token_file=str(Path("/nonexistent/token"))),
            controller=self.controller, allow_insecure_no_token=True)

    def test_pool_slots_follow_resident(self):
        self.service._apply_resident_slots(view([{"id": "pool", "slots": 3}]))
        self.assertEqual(self.controller.config.max_slots, 3)
        self.service._apply_resident_slots(view([{"id": "brain", "slots": 1}]))
        self.assertEqual(self.controller.config.max_slots, 1)
        self.service._apply_resident_slots(view([{"id": "pool", "slots": 3}]))
        self.assertEqual(self.controller.config.max_slots, 3)

    def test_configured_cap_is_never_exceeded(self):
        self.controller.set_max_slots(3)
        self.service._apply_resident_slots(view([{"id": "big", "slots": 8}]))
        self.assertEqual(self.controller.config.max_slots, 3)

    def test_empty_or_stale_fails_closed(self):
        self.service._apply_resident_slots(view([{"id": "pool", "slots": 3}]))
        self.assertEqual(self.controller.config.max_slots, 3)
        self.service._apply_resident_slots(view([], ok=False, stale=True))
        self.assertEqual(self.controller.config.max_slots, 3)
        self.service._apply_resident_slots(view([]))
        self.assertEqual(self.controller.config.max_slots, 1)

    def test_setter_is_bounded(self):
        self.assertEqual(self.controller.set_max_slots(0), 1)
        self.assertEqual(self.controller.set_max_slots(99), 16)
        self.assertEqual(self.controller.set_max_slots(3), 3)


if __name__ == "__main__":
    unittest.main()

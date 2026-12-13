"""ADM-01: seed capacity from a measured solo rate (design §4.4 / T03 §5.1)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import unittest

from admit.policy import (
    FAST_FLOOR_TPS,
    AdmitConfig,
    effective_slots,
    normalize_priority,
    seed_capacity,
    seed_fast_slots,
)


class SeedCapacityTests(unittest.TestCase):
    def test_seed_table(self):
        table = [
            (257, 8, 5),
            (200, 8, 4),
            (100, 8, 2),
            (300, 8, 6),
            (400, 8, 8),
            (129, 8, 2),
            (56, 8, 1),
            (50, 8, 1),
            (49.9, 8, 0),
            (0, 8, 0),
        ]
        for solo, parallel, expected in table:
            with self.subTest(solo=solo, parallel=parallel):
                self.assertEqual(seed_fast_slots(solo, parallel), expected)

    def test_parallel_cap_is_three_layer_minimum(self):
        self.assertEqual(seed_fast_slots(400, 3), 3)
        self.assertEqual(seed_fast_slots(100, 1), 1)
        self.assertEqual(seed_fast_slots(100, 0), 0)
        self.assertEqual(effective_slots(5, 3, 1), 1)
        self.assertEqual(effective_slots(None, 3, 2), 2)
        self.assertEqual(effective_slots(None, None), 0)

    def test_slow_exception_is_explicit_and_lane_only(self):
        # 15.8 t/s unqualified has no normal fast slot.
        unqualified = seed_capacity(15.8, 4, slow_qualified=False)
        self.assertEqual(unqualified["fast_slots"], 0)
        self.assertEqual(unqualified["slow_slots"], 0)
        # Explicit slow qualification gets exactly one lane, never more.
        qualified = seed_capacity(15.8, 4, slow_qualified=True)
        self.assertEqual(qualified["fast_slots"], 0)
        self.assertEqual(qualified["slow_slots"], 1)
        self.assertEqual(seed_fast_slots(400, 8, slow=True), 1)
        self.assertEqual(seed_fast_slots(400, 0, slow=True), 0)

    def test_unknown_rate_never_fabricates_zero(self):
        self.assertEqual(seed_fast_slots(None, 4), 0)
        self.assertEqual(seed_fast_slots("bad", 4), 0)
        self.assertEqual(seed_fast_slots(float("nan"), 4), 0)
        self.assertEqual(seed_capacity(None, 4)["solo_tps"], None)

    def test_floor_constant(self):
        self.assertEqual(FAST_FLOOR_TPS, 50.0)

    def test_priority_aliases(self):
        self.assertEqual(normalize_priority("lead"), "lead")
        self.assertEqual(normalize_priority("fast_worker"), "fast")
        self.assertEqual(normalize_priority("slow_specialist"), "slow")
        self.assertEqual(normalize_priority(None), "fast")
        with self.assertRaises(ValueError):
            normalize_priority("urgent")

    def test_config_bounds(self):
        config = AdmitConfig()
        self.assertEqual(config.max_slots, 1)
        self.assertEqual(config.max_queue, 32)
        self.assertEqual(config.deadline_for("lead"), 120.0)
        self.assertEqual(config.deadline_for("fast"), 600.0)
        self.assertEqual(config.deadline_for("bulk"), 1800.0)
        self.assertEqual(config.deadline_for("slow"), 900.0)
        self.assertEqual(config.deadline_for("fast", 10), 10.0)
        self.assertLessEqual(config.lease_ttl_for(10), config.max_lease_ttl_s)


if __name__ == "__main__":
    unittest.main()

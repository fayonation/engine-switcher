"""Read-only boundary tests for the checkout workstation controller."""
import runpy
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from _isolation import ensure_isolated

BOX = ensure_isolated()
sys.path.insert(0, str(BOX.bin_dir))
controller = runpy.run_path(str(BOX.cli))
model = {"engine": "llama.cpp", "args": ["-ngl", "10"],
         "vram_mib": 10000, "ram_mib": 5000}


class Budget(unittest.TestCase):
    def setUp(self):
        self.available = 13192
        self.rows = []
        state = controller["budget_block"].__globals__
        mock = patch.dict(state, RAM_RESERVE_MIB=8192, VRAM_RESERVE_MIB=256,
                          ADD_VRAM_HEADROOM_MIB=512,
                          vram_free_mib=lambda: 10256,
                          ram_available_mib=lambda: self.available,
                          read_reservations=lambda: (self.rows, None))
        mock.start()
        self.addCleanup(mock.stop)

    def test_ram_cannot_be_bypassed_by_gpu_retry(self):
        self.available -= 1
        with patch.dict(controller["memory_problem"].__globals__, vram_free_mib=lambda: 10255):
            problem = controller["memory_problem"](model)
            self.assertIn("1 MiB more system RAM", problem)
            self.assertNotIn("MiB VRAM", problem)
        self.assertIsNone(controller["memory_problem"](model, extra_ram_mib=1))

    def test_reservation_and_expiry(self):
        self.rows.append({"active": True, "vram_mib": 1})
        self.assertIn("reserved", controller["memory_problem"](model))
        self.assertIn("reserved", controller["add_fit_problem"](model, ["chat"]))
        self.rows[0]["active"] = False
        self.assertIsNone(controller["memory_problem"](model))

    def test_cpu_layers_consume_ram(self):
        self.assertIsNone(controller["plan_fit"](model, 9800))
        plan = controller["plan_fit"](model, 9800, extra_ram_mib=1000)
        self.assertEqual(plan["moved_mib"], 1000)
        self.rows.append({"active": True, "ram_mib": 1})
        self.assertIsNone(controller["plan_fit"](model, 9800, extra_ram_mib=1000))

    def test_cache_not_reclaimed_twice(self):
        units = {"a.service": {"ControlGroup": "/a", "MemoryCurrent": str(24 << 20)}}
        registry = {"a": {"unit": "a.service"}, "alias": {"unit": "a.service"}}
        credit = controller["observed_reclaimable_ram_mib"]
        with TemporaryDirectory(dir="/tmp/opencode") as tmp, \
                patch.dict(credit.__globals__, status_units=lambda _: units):
            group = Path(tmp) / "a"
            group.mkdir()
            self.assertIsNone(credit(registry, ["a"], Path(tmp)))
            (group / "memory.stat").write_text("anon 8388608\nfile 16777216\nshmem 4194304\n")
            self.assertEqual(credit(registry, ["a", "alias"], Path(tmp)), 12)


if __name__ == "__main__":
    unittest.main()

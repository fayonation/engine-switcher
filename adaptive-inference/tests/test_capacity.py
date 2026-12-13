#!/usr/bin/env python3
"""Deterministic tests for `local-model capacity --json` (T04).

Loads the checkout CLI as a module (its __main__ guard means no side effects),
patches every outside boundary, and asserts the snapshot contract. Run through
the isolated runner:

    scripts/test-isolated.py test_capacity
"""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import unittest

from _isolation import ensure_isolated

CLI = ensure_isolated().cli


def load_cli():
    loader = importlib.machinery.SourceFileLoader(
        "local_model_under_test", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class CapacityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()
        cls.regged = {
            "m1": {"id": "m1", "unit": "local-model@m1.service", "port": 18080,
                   "engine": "llama.cpp", "vram_mib": 2540, "ram_mib": 1000,
                   "label": "test", "enabled": True},
        }

    def fake(self, **overrides):
        cli = self.cli
        values = {
            "gpu_memory": lambda: {"total_mib": 16303, "used_mib": 3200,
                                   "free_mib": 13103, "source": "nvidia-smi"},
            "ram_memory": lambda: {"total_mib": 63665, "available_mib": 50000,
                                   "source": "/proc/meminfo"},
            "status_units": lambda regged: {
                "local-model@m1.service": {"ActiveState": "active"}},
            "read_port_state": lambda mid: None,
            "model_health_ok": lambda model: True,
            "served_model": lambda port=18080: "m1",
            "peak_vram_mib": lambda model: 2540,
            "peak_ram_mib": lambda model: 1000,
            "foreign_gpu_holders": lambda regged: [],
            "health_ok": lambda port: True,
            "port_open": lambda port: False,
        }
        values.update(overrides)
        for name, value in values.items():
            setattr(cli, name, value)

    def capture(self, json_mode=True):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = self.cli.cmd_capacity(self.regged, json_mode=json_mode)
        return code, out.getvalue()

    def test_normal_snapshot(self):
        self.fake()
        code, text = self.capture()
        self.assertEqual(code, 0)
        data = json.loads(text)
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["gpu"]["free_mib"], 13103)
        self.assertEqual(data["ram"]["available_mib"], 50000)
        self.assertEqual(len(data["residents"]), 1)
        self.assertEqual(data["residents"][0]["id"], "m1")
        self.assertTrue(data["residents"][0]["health"])
        self.assertEqual(data["reasons"], [])

    def test_gpu_unknown_is_null_and_reasoned(self):
        self.fake(gpu_memory=lambda: None)
        code, text = self.capture()
        data = json.loads(text)
        self.assertIsNone(data["gpu"])
        self.assertIn("gpu_unavailable", data["reasons"])
        self.assertEqual(code, 0)

    def test_ram_unknown_is_null_and_reasoned(self):
        self.fake(ram_memory=lambda: None)
        code, text = self.capture()
        data = json.loads(text)
        self.assertIsNone(data["ram"])
        self.assertIn("ram_unavailable", data["reasons"])

    def test_systemd_unknown_is_reasoned(self):
        self.fake(status_units=lambda regged: {})
        code, text = self.capture()
        data = json.loads(text)
        self.assertEqual(data["residents"], [])
        self.assertIn("systemd_observations_unavailable", data["reasons"])

    def test_external_holders_are_reported(self):
        self.fake(foreign_gpu_holders=lambda regged: [{
            "pid": 45260, "comm": "hex", "mib": 20, "name": "hex",
            "unit": "hex.service", "stoppable": True, "guard": None}])
        code, text = self.capture()
        data = json.loads(text)
        self.assertEqual(data["external_gpu"][0]["comm"], "hex")
        self.assertEqual(data["external_gpu"][0]["mib"], 20)

    def test_human_output(self):
        self.fake()
        code, text = self.capture(json_mode=False)
        self.assertEqual(code, 0)
        self.assertIn("LOCAL capacity", text)
        self.assertIn("GPU:", text)
        self.assertIn("residents: m1", text)


if __name__ == "__main__":
    unittest.main()

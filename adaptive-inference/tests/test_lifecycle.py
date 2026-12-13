#!/usr/bin/env python3
"""Lifecycle hardening tests (T09): secondary-stop port, fixed-port add guard."""
import importlib.machinery
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from _isolation import ensure_isolated

CLI = ensure_isolated().cli


def load_cli():
    loader = importlib.machinery.SourceFileLoader("local_model_lifecycle", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class StartGraceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()
        cls.model = {"id": "m", "unit": "local-model@m.service", "port": 18080,
                     "vram_mib": 1000, "ram_mib": 1000, "engine": "llama.cpp",
                     "enabled": True, "alias": "m"}

    def test_immediate_inactive_is_not_a_failed_start(self):
        cli = self.cli
        states = iter(["inactive", "activating", "active"])
        ticks = iter(range(1000))

        def monotonic():
            return next(ticks) * 0.1

        with patch.object(cli, "unit_active_state",
                          side_effect=lambda unit: next(states)), \
             patch.object(cli, "served_model", return_value="m"), \
             patch.object(cli, "model_health_ok", return_value=True), \
             patch.object(cli, "observed_reclaimable_mib", return_value=1000), \
             patch.object(cli.time, "monotonic", side_effect=monotonic), \
             patch.object(cli.time, "sleep", return_value=None):
            ok, why = cli.wait_until_serving(self.model)
        self.assertTrue(ok, why)


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()
        cls.model = {"id": "m", "unit": "local-model@m.service", "port": 18080,
                     "vram_mib": 1000, "ram_mib": 1000, "engine": "llama.cpp",
                     "enabled": True}

    def test_stop_secondary_uses_state_port(self):
        cli = self.cli
        calls = []
        state = {"open": True}

        def port_open(port):
            if port == 18083:
                return state["open"]
            return port == 18080  # the primary's registry port

        def force_free(probe, dry_run):
            calls.append(probe["port"])
            state["open"] = False
            return True

        with patch.object(cli, "read_port_state", return_value=18083), \
             patch.object(cli, "drain_requests", return_value="idle"), \
             patch.object(cli, "systemctl",
                          return_value=SimpleNamespace(returncode=0, stderr="")), \
             patch.object(cli, "unit_active", return_value=False), \
             patch.object(cli, "port_open", side_effect=port_open), \
             patch.object(cli, "force_free_model", side_effect=force_free), \
             patch.object(cli, "vram_free_mib", return_value=20000), \
             patch.object(cli, "log"), \
             patch.object(cli, "STOP_TIMEOUT_S", 0):
            self.assertTrue(cli.stop_and_wait("m", self.model, False))
        self.assertEqual(calls, [18083])

    def test_stop_inactive_secondary_does_not_touch_primary(self):
        cli = self.cli
        calls, checked = [], []

        def port_open(port):
            checked.append(port)
            return port == 18083

        def force_free(probe, dry_run):
            calls.append(probe["port"])
            return True

        with patch.object(cli, "unit_active_state", return_value="inactive"), \
             patch.object(cli, "read_port_state", return_value=18083), \
             patch.object(cli, "port_open", side_effect=port_open), \
             patch.object(cli, "force_free_model", side_effect=force_free), \
             patch.object(cli, "served_model", return_value="m"), \
             patch.object(cli, "log"):
            code = cli.cmd_stop({"m": self.model}, "m", True, False)
        self.assertEqual(code, 0)
        self.assertEqual(calls, [18083])
        self.assertNotIn(18080, checked)

    def test_add_refuses_maya_fixed_port(self):
        cli = self.cli
        model = dict(self.model, id="maya", engine="maya", port=8080)
        with patch.dict(cli._os.environ, {"LOCAL_MODEL_MULTI": "1"}), \
             patch.object(cli, "allocate_secondary_port",
                          side_effect=AssertionError("must not allocate")), \
             patch.object(cli, "log"):
            self.assertEqual(cli.cmd_add({"maya": model}, "maya", False, True), 1)

    def test_add_refuses_script_fixed_port(self):
        cli = self.cli
        model = dict(self.model, id="scripted", engine="xolotl",
                     start_script="/tmp/start.sh", port=8155)
        with patch.dict(cli._os.environ, {"LOCAL_MODEL_MULTI": "1"}), \
             patch.object(cli, "allocate_secondary_port",
                          side_effect=AssertionError("must not allocate")), \
             patch.object(cli, "log"):
            self.assertEqual(cli.cmd_add({"scripted": model}, "scripted", False, True), 1)


if __name__ == "__main__":
    unittest.main()

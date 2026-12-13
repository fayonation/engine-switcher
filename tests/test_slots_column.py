#!/usr/bin/python3
"""Slots column: declared-concurrency math, the passive /slots probe and
the console header layout. Pure/mocked only — no Qt event loop, no engine."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import inspect
import json
import types
import unittest
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


switcher = load_module("local_model_switcher_slots", ROOT / "src/local-model-switcher.py")
controller = load_module("local_model_controller_slots", ROOT / "src/local-model.py")


class DeclaredSlots(unittest.TestCase):
    def test_explicit_slots_key_wins(self):
        entry = {"slots": 3, "engine": "llama.cpp", "args": ["--parallel", "1"]}
        self.assertEqual(switcher.declared_slots(entry), 3)

    def test_parallel_argument_is_parsed(self):
        entry = {"engine": "llama.cpp", "args": ["-m", "x.gguf", "--parallel", "4"]}
        self.assertEqual(switcher.declared_slots(entry), 4)

    def test_malformed_parallel_is_unknown(self):
        entry = {"engine": "llama.cpp", "args": ["--parallel", "lots"]}
        self.assertIsNone(switcher.declared_slots(entry))

    def test_llama_cpp_defaults_to_one_slot(self):
        self.assertEqual(switcher.declared_slots({"engine": "llama.cpp"}), 1)

    def test_silent_engines_declare_nothing(self):
        for engine in ("strata", "polystrata", "xolotl", "maya"):
            self.assertIsNone(switcher.declared_slots({"engine": engine}))

    def test_non_positive_slots_key_is_ignored(self):
        self.assertEqual(switcher.declared_slots({"slots": 0, "engine": "llama.cpp"}), 1)
        self.assertEqual(switcher.declared_slots({"slots": -2, "engine": "llama.cpp"}), 1)


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return json.dumps(self.payload).encode()

    def __iter__(self):
        return iter([json.dumps(self.payload).encode()])


def fake_controller(opener):
    """A controller module whose only host contacts go through the fake."""
    module = load_module("local_model_controller_probe", ROOT / "src/local-model.py")
    module.OPENER = opener
    module.backend_key = lambda: None
    return module


class LiveSlots(unittest.TestCase):
    def test_counts_engine_slots(self):
        opener = types.SimpleNamespace(
            open=lambda req, timeout: _Response([{"id": 0}, {"id": 1}, {"id": 2}]))
        module = fake_controller(opener)
        self.assertEqual(module.live_slots({"engine": "strata", "port": 18080}), 3)

    def test_silent_engines_are_not_probed(self):
        def forbidden(req, timeout):
            raise AssertionError("must not probe engines without /slots")
        module = fake_controller(types.SimpleNamespace(open=forbidden))
        self.assertIsNone(module.live_slots({"engine": "maya", "port": 18080}))
        self.assertIsNone(module.live_slots({"engine": "xolotl", "port": 18080}))

    def test_unreachable_or_odd_answers_are_none(self):
        def broken(req, timeout):
            raise urllib.error.URLError("down")
        module = fake_controller(types.SimpleNamespace(open=broken))
        self.assertIsNone(module.live_slots({"engine": "llama.cpp", "port": 1}))
        for payload in ({}, [], "nonsense"):
            opener = types.SimpleNamespace(open=lambda req, timeout, p=payload: _Response(p))
            module = fake_controller(opener)
            self.assertIsNone(module.live_slots({"engine": "llama.cpp", "port": 1}))

    def test_missing_port_is_none(self):
        module = fake_controller(types.SimpleNamespace(
            open=lambda req, timeout: _Response([{"id": 0}])))
        self.assertIsNone(module.live_slots({"engine": "llama.cpp"}))


class ConsoleLayout(unittest.TestCase):
    def test_slots_column_sits_before_state(self):
        source = inspect.getsource(switcher)
        self.assertIn('"VRAM GiB", "Slots", "State"', source)
        self.assertIn("QTableWidget(0, 8)", source)

    def test_state_cell_reads_column_seven(self):
        source = inspect.getsource(switcher)
        self.assertIn("listing.item(row, 7)", source)
        self.assertNotIn("listing.item(row, 6)", source)


if __name__ == "__main__":
    unittest.main()
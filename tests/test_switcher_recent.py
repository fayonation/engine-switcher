#!/usr/bin/python3
"""Recent-use ordering, last-used persistence and tray restoration in the switcher."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


switcher = load_module("local_model_switcher_recent", ROOT / "src/local-model-switcher.py")
controller = load_module("local_model_controller_recent", ROOT / "src/local-model.py")


class LastUsedTests(unittest.TestCase):
    def test_order_puts_recent_models_first_and_never_used_last(self):
        entries = [
            {"id": "alpha", "label": "Alpha"},
            {"id": "beta", "label": "Beta"},
            {"id": "gamma", "label": "Gamma"},
            {"id": "delta", "label": "Delta"},
        ]
        used = {"alpha": "2026-12-14T20:00:00Z",
                "beta": "2026-12-15T09:00:00Z",
                "gamma": "2026-12-13T08:00:00Z"}
        ordered = switcher.order_entries_by_last_used(entries, used)
        self.assertEqual([entry["id"] for entry in ordered],
                         ["beta", "alpha", "gamma", "delta"])

    def test_never_used_entries_sort_alphabetically(self):
        entries = [{"id": "z", "label": "Zeta"}, {"id": "a", "label": "alpha"}]
        ordered = switcher.order_entries_by_last_used(entries, {})
        self.assertEqual([entry["id"] for entry in ordered], ["a", "z"])

    def test_load_last_used_falls_back_to_successful_action_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            events = [
                {"time": "2026-12-14T10:00:00Z", "action": "start", "model": "one", "ok": True},
                {"time": "2026-12-14T11:00:00Z", "action": "start", "model": "one", "ok": False},
                {"time": "2026-12-14T12:00:00Z", "action": "switch", "model": "two", "ok": True},
                {"time": "2026-12-14T13:00:00Z", "action": "team_up", "members": ["one", "three"], "ok": True},
                {"time": "2026-12-14T14:00:00Z", "action": "stop", "model": "two", "ok": True},
            ]
            (state / "switch.log").write_text(
                "\n".join(json.dumps(event) for event in events) + "\nnot-json\n")
            used = switcher.load_last_used(state)
            self.assertEqual(used["one"], "2026-12-14T13:00:00Z")
            self.assertEqual(used["two"], "2026-12-14T12:00:00Z")
            self.assertEqual(used["three"], "2026-12-14T13:00:00Z")

    def test_load_last_used_prefers_file_and_merges_active(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            (state / "last-used.json").write_text(json.dumps(
                {"alpha": "2026-12-14T20:00:00Z", "bad": "later"}))
            (state / "active.json").write_text(json.dumps(
                {"id": "beta", "ts": "2026-12-15T09:00:00Z"}))
            used = switcher.load_last_used(state)
            self.assertEqual(used.get("alpha"), "2026-12-14T20:00:00Z")
            self.assertEqual(used.get("beta"), "2026-12-15T09:00:00Z")
            self.assertNotIn("bad", used)


class EnsureTrayTests(unittest.TestCase):
    def test_spawns_tray_when_not_running(self):
        from PyQt6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            runtime = Path(tmp) / "runtime"
            runtime.mkdir()
            tray = home / ".local/bin/local-model-tray"
            tray.parent.mkdir(parents=True)
            marker = Path(tmp) / "launched"
            tray.write_text(f"#!/bin/sh\nprintf launched > '{marker}'\n")
            tray.chmod(0o755)
            self.assertTrue(switcher.ensure_tray(home, runtime))
            deadline = time.monotonic() + 2
            while not marker.exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertEqual(marker.read_text(), "launched")

    def test_does_not_spawn_second_tray_when_lock_held(self):
        from PyQt6.QtCore import QLockFile
        from PyQt6.QtWidgets import QApplication
        QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            runtime = Path(tmp) / "runtime"
            runtime.mkdir()
            tray = home / ".local/bin/local-model-tray"
            tray.parent.mkdir(parents=True)
            marker = Path(tmp) / "launched"
            tray.write_text(f"#!/bin/sh\nprintf launched > '{marker}'\n")
            tray.chmod(0o755)
            lock = QLockFile(str(runtime / "local-model-tray.lock"))
            self.assertTrue(lock.tryLock(0))
            try:
                self.assertFalse(switcher.ensure_tray(home, runtime))
                time.sleep(0.1)
                self.assertFalse(marker.exists())
            finally:
                lock.unlock()


class ControllerLastUsedTests(unittest.TestCase):
    def test_record_last_used_merges_history_and_writes_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp)
            log = state / "switch.log"
            log.write_text(json.dumps(
                {"time": "2026-12-14T12:00:00Z", "action": "start",
                 "model": "older", "ok": True}) + "\n")
            with patch.object(controller, "STATE_DIR", state), \
                 patch.object(controller, "LOG", log), \
                 patch.object(controller, "LAST_USED", state / "last-used.json"):
                self.assertEqual(controller.read_last_used()["older"],
                                 "2026-12-14T12:00:00Z")
                controller.record_last_used("newer")
                data = json.loads((state / "last-used.json").read_text())
                self.assertIn("older", data)
                self.assertIn("newer", data)
                self.assertFalse((state / "last-used.tmp").exists())
                with patch.object(controller, "ACTIVE", state / "active.json"):
                    controller.record_active("older")
                data = json.loads((state / "last-used.json").read_text())
                self.assertGreaterEqual(data["older"], data["newer"])


if __name__ == "__main__":
    unittest.main()

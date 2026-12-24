#!/usr/bin/env python3
"""Offscreen Engine Switcher check: a running NInfer row can select a
next-load context, keep it across capacity refresh/unload, and pass it to
`local-model switch` as --context=N.  No real GUI, no controller.

Uses a temporary HOME and a fake local-model executable under /tmp/opencode.
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.makedirs("/tmp/opencode", exist_ok=True)
ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKE_CONTROLLER = r'''#!/usr/bin/python3
import json, pathlib, sys
here = pathlib.Path(__file__).resolve().parent
state = here / "state"
args = sys.argv[1:]
with open(here / "calls.log", "a") as handle:
    handle.write(json.dumps(args) + "\n")
running = state.read_text().strip() == "running" if state.exists() else True
if args[:1] == ["capacity"]:
    residents = [{"id": "bonsai-2.5-27b-uncensored-ninfer"}] if running else []
    print(json.dumps({
        "effective_available_mib": 40000, "reserve": {"ram_mib": 512},
        "ram": {"available_mib": 51000, "total_mib": 63600},
        "gpu": {"free_mib": 1100, "total_mib": 16300},
        "residents": residents}))
elif args[:1] == ["list"]:
    if running:
        print("bonsai-2.5-27b-uncensored-ninfer running")
elif args[:1] == ["stop"]:
    state.write_text("stopped")
    print("stopped")
elif args[:1] == ["switch"]:
    state.write_text("running")
    print("switched")
elif args[:1] == ["freevram"]:
    print(json.dumps({"shortfall": 0, "covers": True}))
else:
    print("OK")
'''


class SwitcherUnloadFlowTests(unittest.TestCase):
    def test_running_row_preset_survives_unload_and_is_passed(self):
        tmp = Path(tempfile.mkdtemp(prefix="swtest-", dir="/tmp/opencode"))
        try:
            home = tmp / "home"
            runtime = tmp / "runtime"
            (home / ".config/local-models").mkdir(parents=True)
            (home / ".local/bin").mkdir(parents=True)
            (home / ".local/state/local-model").mkdir(parents=True)
            runtime.mkdir()
            row = {
                "id": "bonsai-2.5-27b-uncensored-ninfer",
                "label": "Test NInfer · 256K",
                "engine": "ninfer-all",
                "unit": "local-model@bonsai-2.5-27b-uncensored-ninfer.service",
                "port": 18097, "served_id": "bonsai-2.5-27b-uncensored-ninfer",
                "vram_mib": 14000, "ram_mib": 3000, "enabled": True, "args": [],
            }
            (home / ".config/local-models/models.json").write_text(
                json.dumps({"models": [row]}))
            (home / ".local/state/local-model/decode-peaks.json").write_text(
                json.dumps({"models": {row["id"]: {"tps": 218.5, "tokens": 512,
                                                   "engine": "ninfer-all"}}}))
            for src, name in (
                ("src/local-model-tray.py", "local-model-tray"),
                ("src/local_model_context.py", "local_model_context.py"),
                ("src/local_model_profiles.py", "local_model_profiles.py"),
                ("src/local_model_speeds.py", "local_model_speeds.py"),
            ):
                shutil.copy(ROOT / src, home / ".local/bin" / name)
            controller = home / ".local/bin/local-model"
            controller.write_text(FAKE_CONTROLLER)
            controller.chmod(0o755)
            (controller.parent / "state").write_text("running")

            old_env = {k: os.environ.get(k) for k in
                       ("HOME", "XDG_RUNTIME_DIR")}
            os.environ["HOME"] = str(home)
            os.environ["XDG_RUNTIME_DIR"] = str(runtime)
            sys.path.insert(0, str(home / ".local/bin"))
            try:
                switcher = load_module("switcher_offscreen",
                                       ROOT / "src/local-model-switcher.py")
                from PyQt6.QtCore import QTimer
                from PyQt6.QtWidgets import (
                    QApplication, QComboBox, QPushButton, QTableWidget)

                switcher.ensure_tray = lambda *a, **k: False
                switcher.QMessageBox.question = staticmethod(
                    lambda *a, **k: switcher.QMessageBox.StandardButton.Yes)
                original_exec = QApplication.exec
                observed = {}

                def fake_exec(app=None):
                    def find():
                        return next(w for w in QApplication.topLevelWidgets()
                                    if w.windowTitle().startswith(
                                        "Engine Switcher"))

                    def inspect_initial():
                        dialog = find()
                        table = dialog.findChild(QTableWidget)
                        table.selectRow(0)
                        QApplication.processEvents()
                        presets = next(
                            w for w in dialog.findChildren(QComboBox)
                            if w.accessibleName() == "Next load context")
                        button = next(
                            b for b in dialog.findChildren(QPushButton)
                            if b.objectName() == "primary")
                        observed["state"] = table.item(0, 7).text()
                        observed["speed"] = table.item(0, 3).text()
                        observed["enabled"] = presets.isEnabled()
                        observed["items"] = [
                            presets.itemText(i) for i in range(presets.count())]
                        index = presets.findText("512K")
                        presets.setCurrentIndex(index)
                        observed["button_before"] = button.text()
                        button.click()
                        QTimer.singleShot(500, inspect_unloaded)

                    def inspect_unloaded():
                        dialog = find()
                        presets = next(
                            w for w in dialog.findChildren(QComboBox)
                            if w.accessibleName() == "Next load context")
                        button = next(
                            b for b in dialog.findChildren(QPushButton)
                            if b.objectName() == "primary")
                        observed["visible_after_unload"] = dialog.isVisible()
                        observed["button_after"] = button.text()
                        observed["preset_after"] = presets.currentText()
                        observed["preset_enabled"] = presets.isEnabled()
                        button.click()
                        QTimer.singleShot(3000, app.quit)

                    QTimer.singleShot(1500, inspect_initial)
                    return original_exec()

                QApplication.exec = fake_exec
                switcher.main()
                calls = [json.loads(line) for line in
                         (home / ".local/bin/calls.log").read_text().splitlines()]
                self.assertEqual(observed["state"], "Running")
                self.assertTrue(observed["enabled"], observed)
                self.assertIn("512K", observed["items"])
                self.assertIn("Max 218.5", observed["speed"])
                self.assertIn("996K", observed["items"])
                self.assertEqual(observed["button_before"], "Unload")
                self.assertTrue(observed["visible_after_unload"])
                self.assertEqual(observed["button_after"], "Switch model")
                self.assertEqual(observed["preset_after"], "512K")
                self.assertTrue(observed["preset_enabled"])
                self.assertEqual(calls[-1][0], "switch")
                self.assertIn("--context=524288", calls[-1])
            finally:
                if sys.path and sys.path[0] == str(home / ".local/bin"):
                    sys.path.pop(0)
                for key, value in old_env.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

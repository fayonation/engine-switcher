"""One-click Free & load in the tray and desktop picker (pure helpers)."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tray = load_module("local_model_tray_park", ROOT / "src/local-model-tray.py")
switcher = load_module("local_model_switcher_park",
                       ROOT / "src/local-model-switcher.py")


def check(*, shortfall, tolerance=1024, coverable=(), running_others=()):
    return {
        "model": "qwen4", "needed": 14956, "free_projected": 14908,
        "shortfall": shortfall, "tolerance": tolerance,
        "ram_needed": 1000, "ram_projected": 50000, "ram_shortfall": 0,
        "ram_block": None, "budget_block": None,
        "coverable": list(coverable), "covers": True,
        "running_others": list(running_others),
    }


class ParkDecisionTests(unittest.TestCase):
    def test_tiny_shortfall_with_running_approved_app_stays_tolerance_proceed(self):
        payload = check(shortfall=48, coverable=[
            {"name": "Brave", "mib": 0, "guard": None, "kind": "session",
             "app": "brave"},
            {"name": "hex", "mib": 20, "guard": None, "kind": "unit",
             "app": "hex"}], running_others=["qwen4-ram"])
        for module in (tray, switcher):
            decision, _ = module.decide_autocheck(payload)
            self.assertEqual(decision, "proceed")
        plan = tray.switch_plan("qwen4", payload)
        self.assertEqual(plan["flags"], ["switch", "qwen4", "--yes"])
        self.assertFalse(plan["needs_dialog"])

    def test_tiny_shortfall_without_parkable_room_stays_tolerance_proceed(self):
        payload = check(shortfall=48, coverable=[
            {"name": "hex", "mib": 20, "guard": None, "kind": "unit",
             "app": "hex"}])
        for module in (tray, switcher):
            decision, _ = module.decide_autocheck(payload)
            self.assertEqual(decision, "proceed")
        plan = tray.switch_plan("qwen4", payload)
        self.assertEqual(plan["flags"], ["switch", "qwen4", "--yes"])

    def test_large_shortfall_blocks_when_no_parkable_source_covers(self):
        payload = check(shortfall=2000, tolerance=1024, coverable=[
            {"name": "hex", "mib": 20, "guard": None, "kind": "unit",
             "app": "hex"}])
        for module in (tray, switcher):
            decision, _ = module.decide_autocheck(payload)
            self.assertEqual(decision, "block")
        plan = tray.switch_plan("qwen4", payload)
        self.assertIsNone(plan["flags"])
        self.assertFalse(plan["needs_dialog"])

    def test_large_shortfall_with_unmeasured_app_asks_controller_to_park(self):
        payload = check(shortfall=2000, tolerance=1024, coverable=[
            {"name": "Brave", "mib": 0, "guard": None, "kind": "session",
             "app": "brave"}])
        for module in (tray, switcher):
            decision, _ = module.decide_autocheck(payload)
            self.assertEqual(decision, "prompt-free")
        plan = tray.switch_plan("qwen4", payload)
        self.assertEqual(plan["flags"],
                         ["switch", "qwen4", "--yes", "--free-vram"])

    def test_large_shortfall_with_measured_small_app_blocks(self):
        payload = check(shortfall=2000, tolerance=1024, coverable=[
            {"name": "Brave", "mib": 4, "measured": True, "guard": None,
             "kind": "session", "app": "brave"}])
        for module in (tray, switcher):
            self.assertEqual(module.decide_autocheck(payload)[0], "block")
        plan = tray.switch_plan("qwen4", payload)
        self.assertIsNone(plan["flags"])

    def test_large_shortfall_with_measured_covering_app_asks_to_park(self):
        payload = check(shortfall=2000, tolerance=1024, coverable=[
            {"name": "Brave", "mib": 2500, "measured": True, "guard": None,
             "kind": "session", "app": "brave"}],
            running_others=["qwen4-ram"])
        for module in (tray, switcher):
            self.assertEqual(module.decide_autocheck(payload)[0], "prompt-choice")
        plan = tray.switch_plan("qwen4", payload)
        self.assertEqual(plan["flags"],
                         ["switch", "qwen4", "--yes", "--free-vram"])

    def test_guarded_holders_cannot_cover(self):
        payload = check(shortfall=2000, tolerance=1024, coverable=[
            {"name": "sunshine", "mib": 500, "guard": "moonlight-active",
             "kind": "unit", "app": "sunshine"}])
        for module in (tray, switcher):
            self.assertEqual(module.decide_autocheck(payload)[0], "block")

    def test_freevram_rows_show_parkable_apps_as_automatic(self):
        rows = tray.freevram_rows({"vram_holders": [
            {"name": "brave", "mib": 200, "unit": None, "stoppable": False,
             "guard": None, "parkable": True, "app": "brave"},
            {"name": "hex", "mib": 20, "unit": "hex.service",
             "stoppable": True, "guard": None}], "vram_startable": []})
        brave = [row for row in rows if row["name"] == "brave"][0]
        self.assertIn("parks on load", brave["label"])
        self.assertIn("reopens automatically", brave["tooltip"])
        self.assertFalse(brave["enabled"])
        hex_row = [row for row in rows if row["name"] == "hex"][0]
        self.assertTrue(hex_row["enabled"])


if __name__ == "__main__":
    unittest.main()

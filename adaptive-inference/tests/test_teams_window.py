"""Headless tests for the Teams window's pure card/action helpers."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import unittest

from _isolation import ensure_isolated

WINDOW = ensure_isolated().teams_bin

_loader = importlib.machinery.SourceFileLoader("local_model_teams_window", str(WINDOW))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
win = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(win)


def document():
    return {
        "version": 1,
        "teams": {
            "development-coresident": {
                "name": "Development (co-resident)",
                "mode": "co-resident",
                "brain": "brain-core",
                "pool": "liquid",
                "phases": ["brain", "pool"],
                "members": [
                    {"role": "brain", "model": "brain-core"},
                    {"role": "pool", "model": "liquid", "slots": 3},
                ],
                "state": "ready",
                "note": "stays resident",
            },
            "development": {
                "name": "Development",
                "brain": "brain-solo",
                "pool": "inkling",
                "phases": ["brain", "pool", "brain"],
                "state": "ready",
            },
        },
        "pools": {
            "liquid": {"model": "liquid", "slots_target": 3, "slots_configured": 3},
            "inkling": {"model": "inkling", "slots_target": 3,
                        "slots_configured": 3},
        },
    }


def registry():
    return [
        {"id": "brain-core", "label": "Core brain", "vram_mib": 10300,
         "engine": "llama.cpp", "enabled": True, "port": 18080},
        {"id": "liquid", "label": "Liquid pool", "vram_mib": 2500,
         "engine": "llama.cpp", "enabled": True, "port": 18087},
        {"id": "brain-solo", "label": "Solo brain", "vram_mib": 13300,
         "engine": "llama.cpp", "enabled": True, "port": 18080},
        {"id": "inkling", "label": "Inkling pool", "vram_mib": 14100,
         "engine": "polystrata", "enabled": True, "port": 18086},
    ]


class TeamsWindowHelpersTest(unittest.TestCase):
    def test_order_and_status(self):
        rows = win.team_rows(document(), registry(), {"brain-core", "liquid"},
                            {"liquid": 18083})
        self.assertEqual([r["id"] for r in rows],
                         ["development-coresident", "development"])
        self.assertEqual(rows[0]["status"], "loaded")
        self.assertEqual(rows[0]["loaded"], 2)
        self.assertEqual(rows[0]["members"][1]["port"], 18083)
        self.assertEqual(rows[1]["status"], "stopped")
        self.assertEqual(rows[0]["members"][0]["vram_mib"], 10300)

    def test_shared_pool_does_not_make_other_team_partial(self):
        rows = win.team_rows(document(), registry(), {"liquid"}, {})
        co = rows[0]
        self.assertEqual(co["status"], "stopped")
        self.assertEqual(co["loaded"], 0)
        self.assertFalse(co["members"][0]["loaded"])
        self.assertTrue(co["members"][1]["loaded"])

    def test_inactive_team_marks_shared_pool(self):
        rows = win.team_rows(document(), registry(),
                            {"brain-core", "liquid"}, {})
        # The co-resident fixture has only one team; add a second active team
        # sharing the same pool to exercise the guard.
        doc = document()
        doc["teams"]["development-fast-coresident"] = {
            "name": "Fast", "mode": "co-resident",
            "brain": "brain-fast", "pool": "liquid",
            "phases": ["brain", "pool"],
            "members": [{"role": "brain", "model": "brain-fast"},
                        {"role": "pool", "model": "liquid"}],
            "state": "ready",
        }
        rows = win.team_rows(doc, registry(),
                            {"brain-fast", "liquid"}, {})
        slow = next(r for r in rows if r["id"] == "development-coresident")
        self.assertEqual(slow["status"], "stopped")
        self.assertEqual(slow["members"][1].get("shared_with"), "Fast")

    def test_brain_loaded_but_pool_missing_is_partial(self):
        rows = win.team_rows(document(), registry(), {"brain-core"}, {})
        co = rows[0]
        self.assertEqual(co["status"], "partial")
        self.assertEqual(co["loaded"], 1)
        self.assertTrue(co["members"][0]["loaded"])
        self.assertFalse(co["members"][1]["loaded"])

    def test_unknown_member_is_visible(self):
        doc = document()
        doc["teams"]["development-coresident"]["members"].append(
            {"role": "grunt", "model": "missing"})
        rows = win.team_rows(doc, registry(), set(), {})
        missing = rows[0]["members"][-1]
        self.assertFalse(missing["registered"])
        self.assertEqual(missing["label"], "missing")

    def test_action_arguments(self):
        rows = win.team_rows(document(), registry(), set(), {})
        co, phase = rows
        self.assertEqual(win.load_team_args(co),
                         ["team", "up", "development-coresident", "--yes"])
        self.assertEqual(win.load_team_args(phase),
                         ["team", "load", "development", "--phase", "brain",
                          "--yes"])
        self.assertEqual(win.load_member_args(co, co["members"][1]),
                         ["add", "liquid", "--yes"])
        self.assertEqual(win.load_member_args(phase, phase["members"][1]),
                         ["switch", "inkling", "--yes"])
        self.assertEqual(win.stop_member_args(co["members"][0]),
                         ["stop", "brain-core", "--yes"])
        self.assertEqual(win.stop_team_args(co),
                         ["team", "down", "development-coresident", "--yes"])

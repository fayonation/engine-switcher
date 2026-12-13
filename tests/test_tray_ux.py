"""Headless ES3 tests for the KDE tray: favorites, search, placement,
Replace selected, Run alone, and the no-blocking-probe menu contract."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import inspect
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# The agent shell has no display; set this before PyQt6 is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tray = load_module("local_model_tray_es3", ROOT / "src/local-model-tray.py")
switcher = load_module("local_model_switcher_es3", ROOT / "src/local-model-switcher.py")


RAM_BLOCK = {
    "model": "big", "ram_shortfall": 1900,
    "ram_block": ("Need 1,900 MiB more system RAM. Projected: 9,000 MiB; "
                  "required: 10,900 MiB including 512 MiB reserve and 0 MiB "
                  "reserved for other work. Freeing VRAM alone won't help."),
}

VRAM_BLOCK = {
    "model": "big", "shortfall": 900, "budget_block": None, "ram_block": None,
    "covers": False,
    "coverable": [{"name": "sunshine", "mib": 100, "guard": "moonlight-active"}],
}


def model(model_id, **changes):
    entry = {
        "id": model_id,
        "label": changes.pop("label", model_id),
        "enabled": changes.pop("enabled", True),
        "unit": f"local-model@{model_id}.service",
        "port": changes.pop("port", 18080),
        "engine": changes.pop("engine", "llama.cpp"),
        "vram_mib": changes.pop("vram_mib", 1000),
        "context": changes.pop("context", 8192),
        "notes": changes.pop("notes", ""),
        "gguf": changes.pop("gguf", None),
        "served": changes.pop("served", None),
        "aliases": changes.pop("aliases", []),
        "args": changes.pop("args", []),
        "start_script": changes.pop("start_script", False),
        "preferred_warm": changes.pop("preferred_warm", False),
        "measured_tok_s": changes.pop("measured_tok_s", None),
        "measured_note": changes.pop("measured_note", ""),
    }
    entry.update(changes)
    return entry


class FavoritesTests(unittest.TestCase):
    def test_missing_and_corrupt_favorites_are_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "favorites.json"
            self.assertEqual(tray.load_favorites(path), [])
            path.write_text("{not json")
            self.assertEqual(tray.load_favorites(path), [])
            path.write_text(json.dumps({"ids": ["b", 3, "a", "b", ""]}))
            self.assertEqual(tray.load_favorites(path), ["b", "a"])

    def test_toggle_persists_owner_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "favorites.json"
            pins = tray.toggle_favorite("alpha", [], path)
            pins = tray.toggle_favorite("beta", pins, path)
            self.assertEqual(pins, ["alpha", "beta"])
            self.assertEqual(tray.load_favorites(path), ["alpha", "beta"])
            pins = tray.toggle_favorite("alpha", pins, path)
            self.assertEqual(pins, ["beta"])
            self.assertEqual(tray.load_favorites(path), ["beta"])

    def test_save_is_atomic_and_never_leaves_partial_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "favorites.json"
            self.assertEqual(tray.save_favorites(["x"], path), ["x"])
            self.assertEqual(json.loads(path.read_text())["ids"], ["x"])
            self.assertFalse(path.with_suffix(".tmp").exists())


class SearchTests(unittest.TestCase):
    MODELS = [
        model("qwen4-35b", label="Qwen4 35B Heretic", engine="strata",
              aliases=["heretic"]),
        model("glm-4.7-flash", label="GLM 4.7 Flash", engine="llama.cpp"),
        model("lfm3-1.7b", label="LFM3 1.7B", engine="llama.cpp",
              served="liquid/lfm3"),
    ]

    def test_empty_query_keeps_registry_order(self):
        self.assertEqual([m["id"] for m in tray.filter_models(self.MODELS, "  ")],
                         ["qwen4-35b", "glm-4.7-flash", "lfm3-1.7b"])

    def test_matches_label_id_engine_alias_and_served(self):
        ids = lambda q: [m["id"] for m in tray.filter_models(self.MODELS, q)]
        self.assertEqual(ids("heretic"), ["qwen4-35b"])
        self.assertEqual(ids("GLM"), ["glm-4.7-flash"])
        self.assertEqual(ids("strata"), ["qwen4-35b"])
        self.assertEqual(ids("liquid/lfm3"), ["lfm3-1.7b"])
        self.assertEqual(ids("nonexistent"), [])

    def test_terms_are_anded(self):
        self.assertEqual(
            [m["id"] for m in tray.filter_models(self.MODELS, "llama lfm3")],
            ["lfm3-1.7b"])
        self.assertEqual(tray.filter_models(self.MODELS, "llama qwen"), [])

    def test_pinned_rows_are_searchable_and_not_duplicated(self):
        running, pinned, groups = tray.ordered_model_sections(
            self.MODELS, {"glm-4.7-flash"}, ["qwen4-35b", "lfm3-1.7b"])
        self.assertEqual([m["id"] for m in running], ["glm-4.7-flash"])
        self.assertEqual([m["id"] for m in pinned], ["qwen4-35b", "lfm3-1.7b"])
        self.assertEqual(groups, [])
        self.assertEqual([m["id"] for m in tray.filter_models(self.MODELS, "qwen")],
                         ["qwen4-35b"])

    def test_loaded_favorite_appears_only_under_running(self):
        running, pinned, groups = tray.ordered_model_sections(
            self.MODELS, {"qwen4-35b"}, ["qwen4-35b"])
        self.assertEqual([m["id"] for m in running], ["qwen4-35b"])
        self.assertEqual(pinned, [])
        self.assertEqual(
            [m["id"] for _, entries in groups for m in entries],
            ["glm-4.7-flash", "lfm3-1.7b"])


class RowLabelTests(unittest.TestCase):
    def test_measured_speed_survives_every_marker(self):
        entry = model("a", label="A model", measured_tok_s=198.1)
        for loaded, favorite in ((False, False), (True, False), (False, True)):
            text = tray.menu_row_label(entry, loaded, favorite=favorite,
                                       placement="GPU")
            self.assertIn("~198.1 t/s (benchmark)", text)
            self.assertIn("GPU", text)
        self.assertTrue(tray.menu_row_label(entry, False, favorite=True)
                        .startswith("★ "))
        self.assertTrue(tray.menu_row_label(entry, True, favorite=True)
                        .startswith("● ★ "))

    def test_preferred_warm_is_distinct_from_pinned(self):
        entry = model("warm", preferred_warm=True)
        self.assertTrue(tray.menu_row_label(entry, False).startswith("◇ "))
        pinned = tray.menu_row_label(entry, False, favorite=True)
        self.assertTrue(pinned.startswith("★ "))
        self.assertNotIn("◇", pinned)


class PlacementTests(unittest.TestCase):
    def test_unloaded(self):
        self.assertEqual(tray.placement_label(model("a"), False), "unloaded")

    def test_cpu_split_and_gpu(self):
        self.assertEqual(tray.placement_label(model("a", args=["-ngl", "0"]), True), "CPU")
        self.assertEqual(tray.placement_label(model("a", args=["-ngl", "20"]), True), "split")
        self.assertEqual(tray.placement_label(model("a", args=["--n-gpu-layers=12"]), True), "split")
        self.assertEqual(tray.placement_label(
            model("a", args=["-ngl", "99", "--fit", "on"]), True), "split")
        self.assertEqual(tray.placement_label(model("a", args=["-ngl", "99"]), True), "GPU")
        self.assertEqual(tray.placement_label(
            model("a", args=[], vram_mib=14700, engine="strata"), True), "GPU")
        self.assertEqual(tray.placement_label(model("a", vram_mib=None), True), "unknown")

    def test_registry_rows_carry_placement_inputs(self):
        registry = {"models": [{
            "id": "p", "label": "P", "enabled": True, "unit": "u",
            "engine": "llama.cpp", "port": 18080, "vram_mib": 10,
            "selected_profile": "fast",
            "profiles": {"fast": {"engine": "strata", "args": ["-ngl", "0"]}},
            "preferred_warm": True,
        }]}
        entry = tray.registry_models(registry)[0]
        self.assertEqual(entry["args"], ["-ngl", "0"])
        self.assertEqual(entry["engine"], "strata")
        self.assertTrue(entry["preferred_warm"])


class ExplicitActionTests(unittest.TestCase):
    MODELS = [model("one"), model("two"), model("fixed", engine="maya"),
              model("off", enabled=False)]

    def test_replace_selected_calls_the_atomic_verb_for_one_resident(self):
        plan = tray.replacement_plan(
            "one", "two", self.MODELS, {"one", "fixed"})
        self.assertFalse(plan["replace_all"])
        self.assertEqual(plan["steps"],
                         [["replace", "two", "--from", "one", "--yes"]])
        self.assertIn("every other resident stays", plan["note"])

    def test_replace_never_falls_back_to_evicting_other_residents(self):
        for loaded in ({"one"}, {"one", "fixed"}):
            plan = tray.replacement_plan("one", "two", self.MODELS, loaded)
            self.assertEqual(len(plan["steps"]), 1)
            self.assertEqual(plan["steps"][0][:2], ["replace", "two"])
            self.assertNotIn("switch", plan["steps"][0])
            self.assertFalse(plan["replace_all"])

    def test_fixed_port_replacement_stays_selected_only(self):
        plan = tray.replacement_plan("one", "fixed", self.MODELS, {"one", "two"})
        self.assertEqual(plan["steps"],
                         [["replace", "fixed", "--from", "one", "--yes"]])
        self.assertFalse(plan["replace_all"])

    def test_replace_refuses_disabled_or_resident_targets(self):
        self.assertIn("disabled", tray.replacement_plan(
            "one", "off", self.MODELS, {"one"})["error"])
        self.assertIn("already resident", tray.replacement_plan(
            "one", "two", self.MODELS, {"one", "two"})["error"])
        self.assertIn("unknown", tray.replacement_plan(
            "one", "missing", self.MODELS, {"one"})["error"])

    def test_run_alone_calls_the_atomic_verb_only(self):
        self.assertEqual(tray.run_alone_plan("two"),
                         [["run-alone", "two", "--yes"]])
        self.assertNotIn("stop-all", tray.run_alone_plan("two")[0])


class WaitingAndErrorTests(unittest.TestCase):
    def test_waiting_note_reports_tickets_and_gate_queue(self):
        now = time.time()
        tickets = [
            {"model": "two", "status": "queued", "note": "needs 1.9 GiB",
             "created": now - 120},
            {"model": "other", "status": "queued", "note": "x", "created": now},
            {"model": "two", "status": "completed", "created": now},
        ]
        note = tray.waiting_note("two", tickets, {"queued": 3})
        self.assertIn("needs 1.9 GiB", note)
        self.assertIn("local-admit", note)
        self.assertNotIn("other", note)
        self.assertEqual(tray.waiting_note("two", [], {"queued": 0}), "")

    def test_recent_errors_reads_only_failure_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "tray.log"
            log.write_text(
                "Switch to A: exit 0\nall good\n"
                "Switch to B: exit 1\nfailed to start\n"
                "Unload: refusing; release unverified\n")
            lines = tray.recent_error_lines(log)
            self.assertEqual(lines[-1], "Unload: refusing; release unverified")
            self.assertTrue(any("failed" in line for line in lines))
            self.assertFalse(any("all good" in line for line in lines))
            self.assertEqual(tray.recent_error_lines(Path(tmp) / "missing.log"), [])


class MakeRoomTests(unittest.TestCase):
    def test_ram_block_offers_make_room_in_both_guis(self):
        for module in (tray, switcher):
            self.assertTrue(module.make_room_offer(RAM_BLOCK))

    def test_unrelated_blocks_never_offer_make_room(self):
        cases = [
            {},  # malformed / no RAM deficit
            {"ram_shortfall": 0, "budget_block": "Need 900 MiB more system RAM."},
            {"ram_shortfall": 900,
             "budget_block": "needs about 14000 MiB VRAM (+512 reserve)"},
            {"ram_shortfall": 900,
             "budget_block": "Need 900 MiB more system RAM. GPU budget short "
                             "by 400 MiB after protecting 400 MiB reserved "
                             "for other work. Wait for its release."},
            {"ram_shortfall": 900,
             "budget_block": "Need 900 MiB more system RAM. Projected: 1; "
                             "required: 2 including 512 MiB reserve and 300 MiB "
                             "reserved for other work. Freeing VRAM alone won't help."},
            {"ram_shortfall": 900,
             "budget_block": "Cannot verify reserved memory: unreadable state"},
            {"ram_shortfall": 900,
             "budget_block": "cannot read available system RAM from /proc/meminfo"},
            {"ram_shortfall": 900, "budget_block": ""},
            "not a dict",
        ]
        for module in (tray, switcher):
            for case in cases:
                self.assertFalse(module.make_room_offer(case), msg=repr(case))

    def test_switch_plan_exposes_make_room_only_for_ram(self):
        plan = tray.switch_plan("big", RAM_BLOCK)
        self.assertEqual(plan["decision"], "block")
        self.assertTrue(plan["make_room"])
        self.assertFalse(tray.switch_plan("big", VRAM_BLOCK)["make_room"])

    def test_single_command_preserves_existing_drain_flags(self):
        for module in (tray, switcher):
            self.assertEqual(
                module.make_room_arguments("big"),
                ["switch", "big", "--yes", "--make-room"])
            self.assertEqual(
                module.make_room_arguments(
                    "big", ["--allow-unknown-drain", "--free-vram"]),
                ["switch", "big", "--yes", "--allow-unknown-drain",
                 "--make-room"])

    def test_both_gui_paths_wire_the_button_and_explanation(self):
        tray_source = inspect.getsource(tray)
        picker_source = inspect.getsource(switcher)
        for source in (tray_source, picker_source):
            self.assertIn("Make room && load", source)
            self.assertIn("MAKE_ROOM_EXPLANATION", source)
            self.assertIn("cold RAM", source)
            self.assertIn("Loki", source)
        self.assertIn("make_room_arguments(model_id)", tray_source)
        self.assertIn("make_room_arguments(model_id, flags)", picker_source)


class FakeMessageBox:
    """Minimal standalone QMessageBox substitute for offscreen dialog tests."""
    Icon = SimpleNamespace(Information=1)
    ButtonRole = SimpleNamespace(AcceptRole=2, ActionRole=3, RejectRole=4)
    StandardButton = SimpleNamespace(Close=5)
    next_response = None
    last = None

    def __init__(self, parent=None):
        self.buttons = []
        self.text = ""
        self.default = None
        self._clicked = None

    def setIcon(self, icon):
        self.icon = icon

    def setWindowTitle(self, title):
        self.title = title

    def setText(self, text):
        self.text = text

    def addButton(self, label=None, role=None):
        text = label if isinstance(label, str) else "Close"
        self.buttons.append(text)
        return text

    def setDefaultButton(self, button):
        self.default = button

    def exec(self):
        type(self).last = self
        self._clicked = type(self).next_response
        if self._clicked not in self.buttons:
            self._clicked = self.buttons[-1] if self.buttons else None
        return 0

    def clickedButton(self):
        return self._clicked


class OffscreenDialogTests(unittest.TestCase):
    """Both GUI paths, offscreen: dialogs render, no process is started."""

    @classmethod
    def setUpClass(cls):
        from PyQt6.QtWidgets import QApplication
        cls.app = QApplication.instance() or QApplication([])

    def test_tray_ram_block_offers_all_actions_and_make_room(self):
        with patch.object(tray, "QMessageBox", FakeMessageBox):
            FakeMessageBox.next_response = "Make room && load"
            choice = tray.ask_block_choice(tray.switch_plan("big", RAM_BLOCK))
        self.assertEqual(choice, "make-room")
        box = FakeMessageBox.last
        self.assertEqual(box.buttons[:3],
                         ["Make room && load", "Queue for later",
                          "Review memory"])
        self.assertEqual(box.default, "Make room && load")
        self.assertIn("cold RAM", box.text)
        self.assertIn("Loki CPU backend", box.text)

    def test_tray_vram_block_has_no_make_room(self):
        with patch.object(tray, "QMessageBox", FakeMessageBox):
            FakeMessageBox.next_response = None
            choice = tray.ask_block_choice(tray.switch_plan("big", VRAM_BLOCK))
        self.assertEqual(choice, "cancel")
        self.assertNotIn("Make room && load", FakeMessageBox.last.buttons)
        self.assertNotIn("cold RAM", FakeMessageBox.last.text)

    def test_tray_queue_and_review_choices_still_work(self):
        for clicked, expected in (("Queue for later", "queue"),
                                  ("Review memory", "review")):
            with patch.object(tray, "QMessageBox", FakeMessageBox):
                FakeMessageBox.next_response = clicked
                self.assertEqual(
                    tray.ask_block_choice(tray.switch_plan("big", RAM_BLOCK)),
                    expected)

    def test_picker_ram_block_returns_true_only_when_chosen(self):
        with patch.object(switcher, "QMessageBox", FakeMessageBox):
            FakeMessageBox.next_response = "Make room && load"
            self.assertTrue(switcher.ask_make_room("Need RAM", True))
            self.assertIn("Make room && load", FakeMessageBox.last.buttons)
            self.assertIn("Loki CPU backend", FakeMessageBox.last.text)
            FakeMessageBox.next_response = None
            self.assertFalse(switcher.ask_make_room("Need RAM", True))

    def test_picker_unrelated_block_has_no_make_room(self):
        with patch.object(switcher, "QMessageBox", FakeMessageBox):
            FakeMessageBox.next_response = None
            self.assertFalse(switcher.ask_make_room("Not enough VRAM", False))
            self.assertNotIn("Make room && load", FakeMessageBox.last.buttons)


class NoBlockingProbeTests(unittest.TestCase):
    def test_module_has_no_synchronous_process_wait(self):
        source = inspect.getsource(tray)
        self.assertNotIn("waitForFinished", source)

    def test_populate_uses_only_cached_state(self):
        source = inspect.getsource(tray.main)
        for banned in ("probe_state(", "read_unit_states(",
                       "read_admission_status(", "subprocess.run("):
            self.assertNotIn(banned, source,
                             f"menu path still probes synchronously: {banned}")
        self.assertIn("cached_view()", source)
        self.assertIn("request_units(", source)
        self.assertIn("request_autocheck(", source)

    def test_tray_routes_to_windows_without_inline_models(self):
        app = tray.QApplication.instance() or tray.QApplication([])
        menu = tray.QMenu()
        calls = []
        tray.build_tray_menu(menu, lambda: calls.append("models"),
                            lambda: calls.append("settings"), lambda: calls.append("quit"))
        actions = [a for a in menu.actions() if not a.isSeparator()]
        self.assertEqual([a.text() for a in actions], ["Models…", "Settings…", "Quit Engine Switcher"])
        for action in actions:
            self.assertIsNone(action.menu())
            action.trigger()
        self.assertEqual(calls, ["models", "settings", "quit"])

    def test_ram_distinguishes_live_estimate_and_unknown(self):
        entry = {"ram_mib": 2048}
        self.assertEqual(switcher.memory_cell(entry, "ram_mib", 1536).text(), "1.5")
        self.assertEqual(switcher.memory_cell(entry, "ram_mib").text(), "≈ 2.0")
        self.assertEqual(switcher.memory_cell({}, "ram_mib").text(), "—")
        self.assertLess(switcher.Metric(9), switcher.Metric(100))

    def test_explicit_manual_actions_are_present(self):
        source = inspect.getsource(tray.main)
        for label in ("Switch to a model…", "Replace selected…",
                      "Add alongside (never evicts)…", "Run alone…"):
            self.assertIn(label, source)

    def test_obsolete_chained_actions_are_gone(self):
        source = inspect.getsource(tray)
        self.assertNotIn("start_sequence", source)
        self.assertNotIn("queued_actions", source)


class IconWiringTests(unittest.TestCase):
    def test_tray_uses_owner_assets_with_painted_fallback(self):
        source = inspect.getsource(tray.main)
        self.assertIn('setDesktopFileName("local-model-tray")', source)
        self.assertIn('engine-switcher-tray.svg', source)
        self.assertIn('engine-switcher.svg', source)
        self.assertIn("icons = Path.home()", source)
        self.assertIn("if icon.isNull():", source)
        self.assertIn('painter.drawText', source)


if __name__ == "__main__":
    unittest.main()

"""Headless tests for the Teams-window gate controls and tray gate header."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import unittest
from unittest.mock import MagicMock, patch

# The agent shell has no display; set this before PyQt6 is imported. Activate
# the sandbox first so Qt never sees the owner's real HOME.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from _isolation import ensure_isolated  # noqa: E402

BOX = ensure_isolated()

from PyQt6.QtGui import QCloseEvent  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton  # noqa: E402


def load_module(name, path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


win = load_module("local_model_teams_controls", BOX.teams_bin)
tray = load_module("local_model_tray_controls", BOX.tray_bin)

DOCUMENT = {
    "teams": {
        "development-coresident": {
            "name": "Development co-resident", "mode": "co-resident",
            "brain": "brain-core", "pool": "liquid",
            "members": [{"role": "brain", "model": "brain-core"},
                        {"role": "pool", "model": "liquid", "slots": 3}],
            "state": "ready",
        },
        "development": {
            "name": "Development", "brain": "brain-solo", "pool": "inkling",
            "state": "ready",
        },
    },
    "pools": {"liquid": {"model": "liquid", "slots_configured": 3},
              "inkling": {"model": "inkling", "slots_configured": 3}},
}

PREFLIGHT = {
    "team": "development-coresident", "shape": "brain+pool",
    "unload": ["other-brain"], "load": ["brain-core", "liquid"],
    "vram_estimate_mib": 12800, "ram_estimate_mib": 3500,
    "time_estimate_s": 45,
    "queue_impact": {"added": 1, "wait_s": 30},
    "blockers": [], "warnings": ["pool shared"],
}

STATUS = {
    "ok": True, "reachable": True, "paused": True, "reason": None,
    "active_slots": 2, "max_slots": 4, "effective_max_slots": 3,
    "queue": 1, "floor_cap": 2, "floor_violations": 0,
}

RESERVATIONS = {
    "version": 1,
    "reservations": [{
        "id": "res-1", "owner": "agent-7", "type": "lease",
        "vram_mib": 2048, "ram_mib": 512,
        "until": "2026-12-07T18:00:00Z", "reason": "benchmark",
    }],
}


class TeamsControlsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # No real CLI or systemd calls: run() is recorded, registry rows are
        # empty, and teams.json is the fixture above.
        run_patch = patch.object(win.TeamsWindow, "run")
        self.run_mock = run_patch.start()
        self.addCleanup(run_patch.stop)
        rows_patch = patch.object(win.TeamsWindow, "registry_rows",
                                  return_value=([], set(), {}))
        rows_patch.start()
        self.addCleanup(rows_patch.stop)
        with patch.object(win, "load_json", side_effect=lambda path:
                          DOCUMENT if str(path) == str(win.TEAMS) else {}):
            self.window = win.TeamsWindow()
        self.addCleanup(self.window.close)
        self.run_mock.reset_mock()

    def button(self, text):
        found = [b for b in self.window.findChildren(QPushButton)
                 if b.text() == text]
        self.assertTrue(found, f"button {text!r} not found")
        return found[0]

    def test_window_buttons_exist(self):
        for text in ("Pause gate", "Resume gate", "Safe disable", "Preflight"):
            self.button(text)
        self.assertEqual(self.window.pause_button.objectName(), "pauseGateButton")
        self.assertEqual(self.window.disable_button.objectName(),
                         "safeDisableButton")

    def test_gate_strip_running_and_paused(self):
        self.window.gate = win.admission_fields(STATUS | {"paused": False})
        self.window.render_gate()
        text = self.window.gate_label.text()
        self.assertIn("2/3 active", text)
        self.assertIn("running", text)
        self.assertIn("floor cap 2", text)
        self.assertIn("violations 0", text)
        self.assertTrue(self.window.disable_button.isEnabled())

        self.window.gate = win.admission_fields(STATUS)
        self.window.render_gate()
        self.assertIn("paused", self.window.gate_label.text())
        self.assertFalse(self.window.disable_button.isEnabled())

    def test_reservations_render_and_none(self):
        self.window.reservations = win.reservation_rows(RESERVATIONS)
        self.window.render_gate()
        text = self.window.reservation_label.text()
        for fragment in ("res-1", "agent-7", "2048 MiB VRAM",
                         "512 MiB RAM", "2026-12-07T18:00:00Z", "benchmark"):
            self.assertIn(fragment, text)
        self.window.reservations = []
        self.window.render_gate()
        self.assertEqual(self.window.reservation_label.text(),
                         "Reservations: none")

    def test_pause_and_resume_use_cli(self):
        self.button("Pause gate").click()
        self.button("Resume gate").click()
        calls = [call.args[0] for call in self.run_mock.call_args_list]
        self.assertEqual(calls[0],
                         ["admission", "pause", "--reason",
                          "Paused from the Teams window", "--yes"])
        self.assertEqual(calls[1], ["admission", "resume", "--yes"])
        self.assertTrue(all(call.args[1] for call in self.run_mock.call_args_list))

    def test_safe_disable_asks_confirmation(self):
        with patch.object(win.QMessageBox, "question",
                          return_value=win.QMessageBox.StandardButton.Yes) as ask:
            self.button("Safe disable").click()
        self.assertTrue(ask.called)
        self.assertIn("Safe disable", ask.call_args.args[1])
        self.assertEqual(self.run_mock.call_args.args[0],
                         ["disable", "--safe", "--yes"])

    def test_safe_disable_cancel_does_nothing(self):
        self.run_mock.reset_mock()
        with patch.object(win.QMessageBox, "question",
                          return_value=win.QMessageBox.StandardButton.No):
            self.button("Safe disable").click()
        self.run_mock.assert_not_called()

    def test_preflight_button_passes_team_id(self):
        self.button("Preflight").click()
        args = self.run_mock.call_args.args
        self.assertEqual(args[0],
                         ["team", "preflight", "development-coresident",
                          "--json"])
        self.assertIn("Preflight", args[1])
        self.assertEqual(self.run_mock.call_args.kwargs["on_success"],
                         self.window.show_preflight)

    def test_preflight_dialog_is_read_only_summary(self):
        fields = win.preflight_fields(PREFLIGHT)
        self.assertEqual(fields["unload"], ["other-brain"])
        self.assertEqual(fields["load"], ["brain-core", "liquid"])
        self.assertEqual(fields["vram_estimate_mib"], 12800)
        self.assertEqual(fields["blockers"], [])
        dialog = win.PreflightDialog("Development co-resident", fields)
        labels = [label.text() for label in dialog.findChildren(QLabel)]
        self.assertTrue(any(text.startswith("Unload: other-brain")
                            for text in labels))
        self.assertTrue(any(text.startswith("Load: brain-core")
                            for text in labels))
        self.assertTrue(any("12800 MiB" in text for text in labels))
        self.assertTrue(any(text.startswith("Blockers: none") for text in labels))
        self.assertTrue(any(text.startswith("Warnings: pool shared")
                            for text in labels))

    def test_preflight_cli_result_opens_dialog(self):
        with patch.object(win.PreflightDialog, "exec", return_value=0):
            with patch.object(win, "PreflightDialog") as dialog:
                self.window.show_preflight("gate ok\n" + json.dumps(PREFLIGHT))
        self.assertTrue(dialog.called)
        self.assertEqual(dialog.call_args.args[0], "development-coresident")
        self.assertEqual(dialog.call_args.args[1]["unload"], ["other-brain"])

    def test_gate_reads_use_run_and_update_strip(self):
        def fake_run(args, description, on_success=None, quiet=False):
            if args[0] == "admission":
                on_success(json.dumps(STATUS))
            elif args[0] == "reserve":
                on_success(json.dumps(RESERVATIONS))

        self.run_mock.side_effect = fake_run
        self.window.fetch_gate()
        calls = [call.args[0] for call in self.run_mock.call_args_list]
        self.assertEqual(calls[0], ["admission", "status", "--json"])
        self.assertEqual(calls[1], ["reserve", "list", "--json"])
        self.assertTrue(all(call.kwargs["quiet"] for call in
                            self.run_mock.call_args_list))
        self.assertIn("paused", self.window.gate_label.text())
        self.assertIn("res-1", self.window.reservation_label.text())

    def test_timer_refreshes_cards_and_gate(self):
        self.assertGreater(self.window.refresh_timer.interval(), 0)
        with patch.object(self.window, "refresh") as cards, \
             patch.object(self.window, "fetch_gate") as gate:
            self.window.refresh_all()
        cards.assert_called_once_with()
        gate.assert_called_once_with()

    def test_close_guard_still_ignores_busy(self):
        self.window.busy = True
        event = QCloseEvent()
        with patch.object(win.QMessageBox, "information") as notice:
            self.window.closeEvent(event)
        self.assertFalse(event.isAccepted())
        self.assertTrue(notice.called)
        self.window.busy = False
        event = QCloseEvent()
        self.window.closeEvent(event)
        self.assertTrue(event.isAccepted())


class TrayGateHeaderTest(unittest.TestCase):
    def test_status_fields_win(self):
        fields = tray.gate_fields(
            STATUS, {"active": 9, "max_slots": 9, "queued": 8})
        self.assertEqual((fields["active"], fields["max"], fields["queued"]),
                         (2, 3, 1))
        self.assertTrue(fields["paused"])

    def test_fallback_when_status_missing_or_unreachable(self):
        fallback = {"active": 4, "max_slots": 5, "queued": 2}
        fields = tray.gate_fields(None, fallback)
        self.assertEqual((fields["active"], fields["max"], fields["queued"]),
                         (4, 5, 2))
        fields = tray.gate_fields({"reachable": False}, fallback)
        self.assertEqual(fields["active"], 4)

    def test_missing_keys_never_crash(self):
        fields = tray.gate_fields({}, {})
        self.assertEqual(fields, {"active": 0, "max": 1, "queued": 0,
                                  "paused": False, "disabled": False})
        text = tray.append_gate_header("Engine: x", {"active_slots": "oops"})
        self.assertIn("0/1 active", text)

    def test_header_appends_paused_disabled_and_counters(self):
        text = tray.append_gate_header(
            "Engine: x", STATUS, {"active": 9, "max_slots": 9, "queued": 9})
        self.assertIn("2/3 active", text)
        self.assertIn("1 queued", text)
        self.assertIn("paused", text)
        disabled = dict(STATUS, paused=False, disabled=True)
        self.assertIn("disabled", tray.append_gate_header("Engine: x", disabled))


if __name__ == "__main__":
    unittest.main()

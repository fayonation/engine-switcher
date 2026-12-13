"""Fixture-only tests for the opt-in Hex lifecycle integration.

No real config, state, app, service, command or home path is touched: every
config and state file is under /tmp/opencode, and Hex is a fake adapter.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_lifecycle as life
import lifecycle_control as control

GOOD = {"running": True, "busy": False, "sessions": 0, "unknown": False}


class FakeHex:
    def __init__(self):
        self.probe_result = dict(GOOD)
        self.prepare_token = "hex-token"
        self.confirm_result = True
        self.restore_result = True
        self.strand_on_confirm = False
        self.calls = []

    def probe(self):
        self.calls.append(("probe",))
        return dict(self.probe_result)

    def prepare_release(self, app_id):
        self.calls.append(("prepare_release", app_id))
        return self.prepare_token

    def confirm_release(self, app_id, token):
        self.calls.append(("confirm_release", app_id, token))
        if self.strand_on_confirm:
            self.probe_result["running"] = False
        return self.confirm_result

    def restore(self, app_id):
        self.calls.append(("restore", app_id))
        return self.restore_result

    def count(self, name):
        return sum(1 for call in self.calls if call[0] == name)


class FakeMeasure:
    def __init__(self, *values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return value


class ControlTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = self.root / "config/lifecycle.json"
        self.state = self.root / "state/app-lifecycle.json"
        self.fake = FakeHex()
        self.adapters = {"hex": self.fake}

    def enable(self, payload=None, mode=0o600):
        self.config.parent.mkdir(parents=True, exist_ok=True)
        self.config.write_text(json.dumps(
            payload if payload is not None else {"enabled": True, "allow": ["hex"]}))
        os.chmod(self.config, mode)

    def release(self, now=1000.0, required=512, active=(), before=1000,
                after=1600, **kwargs):
        return control.guarded_release(
            required, active_models=active, config_path=self.config,
            state_path=self.state, adapters=self.adapters,
            measure_free_mib=FakeMeasure(before, after), now=now, **kwargs)

    def restore(self, active=(), now=1100.0, **kwargs):
        return control.restore_after_transition(
            active_models=active, config_path=self.config,
            state_path=self.state, adapters=self.adapters,
            measure_free_mib=FakeMeasure(1700), now=now, **kwargs)


class OptIn(ControlTest):
    def test_missing_disabled_and_malformed_opt_in_do_nothing(self):
        result = self.release()
        self.assertFalse(result["ok"])
        self.assertEqual(self.fake.calls, [])
        self.enable({"enabled": False})
        self.assertFalse(self.release()["ok"])
        self.assertEqual(self.fake.calls, [])
        self.config.write_text("{broken")
        self.assertFalse(self.release()["ok"])
        self.assertEqual(self.fake.calls, [])

    def test_group_writable_opt_in_is_refused(self):
        self.enable(mode=0o666)
        result = self.release()
        self.assertFalse(result["ok"])
        self.assertIn("group or others", " ".join(result["reasons"]))
        self.assertEqual(self.fake.calls, [])

    def test_only_hex_is_accepted(self):
        for payload in ({"enabled": True, "allow": ["hex", "sunshine"]},
                        {"enabled": True, "allow": ["sunshine"]}):
            with self.subTest(payload=payload):
                self.enable(payload)
                result = self.release()
                self.assertFalse(result["ok"])
                self.assertIn("only hex", " ".join(result["reasons"]))
                self.assertEqual(self.fake.calls, [])

    def test_status_reports_the_narrow_allowlist(self):
        self.enable()
        status = control.opt_in_status(self.config)
        self.assertEqual(status, {"enabled": True, "allowlist": ["hex"],
                                  "reason": "enabled for hex"})


class GuardedRelease(ControlTest):
    def test_requires_a_shortage_and_no_active_model(self):
        self.enable()
        self.assertFalse(self.release(required=0)["ok"])
        self.assertFalse(self.release(active=("qwen",))["ok"])
        self.assertFalse(self.release(active=None)["ok"])
        self.assertEqual(self.fake.calls, [])

    def test_busy_sessionful_unknown_or_manual_hex_is_refused(self):
        self.enable()
        for probe, word in ((dict(GOOD, busy=True), "busy"),
                            (dict(GOOD, sessions=1), "session"),
                            (dict(GOOD, unknown=True), "unverified")):
            with self.subTest(probe=probe):
                self.fake.probe_result = probe
                result = self.release()
                self.assertFalse(result["ok"])
                self.assertIn(word, json.dumps(result))
        self.fake.probe_result = dict(GOOD)
        control.note_manual_change(state_path=self.state, now=1001.0)
        self.assertFalse(self.release(now=1002.0)["ok"])
        self.assertEqual(self.fake.count("prepare_release"), 0)

    def test_release_records_the_group_and_measured_reclaim(self):
        self.enable()
        result = self.release(required=500, before=1000, after=1600)
        self.assertTrue(result["ok"])
        self.assertEqual(result["released"], ["hex"])
        self.assertEqual(result["reclaimed_mib"], 600)
        self.assertFalse(result["shortfall"])
        self.assertEqual(self.fake.count("prepare_release"), 1)
        self.assertEqual(self.fake.count("confirm_release"), 1)
        saved = life.load(self.state)
        self.assertEqual(saved["apps"]["hex"]["status"], "released")
        self.assertEqual(saved["groups"][result["group"]]["apps"], ["hex"])
        self.assertEqual(os.stat(self.state).st_mode & 0o777, 0o600)

    def test_release_failure_does_not_strand_hex(self):
        self.enable()
        self.fake.confirm_result = False
        self.fake.strand_on_confirm = True
        result = self.release()
        self.assertFalse(result["ok"])
        self.assertTrue(result["stranded_restored"])
        self.assertEqual(self.fake.count("restore"), 1)
        self.assertEqual(life.load(self.state)["groups"], {})


class Restoration(ControlTest):
    def test_fake_end_to_end_waits_for_target_departure_then_restores(self):
        self.enable()
        released = self.release()
        self.assertTrue(released["ok"])
        active = self.restore(active=("qwen",), now=1100.0)
        self.assertEqual(active["status"], "deferred")
        self.assertEqual(self.fake.count("restore"), 0)
        departed = self.restore(active=(), now=1200.0)
        self.assertEqual(departed["status"], "restored")
        self.assertEqual(self.fake.count("restore"), 1)
        again = self.restore(active=(), now=1300.0)
        self.assertEqual(again["status"], "idle")
        self.assertEqual(self.fake.count("restore"), 1)
        self.assertEqual(life.load(self.state)["apps"]["hex"]["status"], "restored")

    def test_gate_holder_and_unknown_model_state_defer(self):
        self.enable()
        self.release()
        blocked = self.restore(active=(), now=1100.0,
                               context={"gpu_holder": {"purpose": "render:1"}})
        self.assertEqual(blocked["status"], "deferred")
        self.assertEqual(self.fake.count("restore"), 0)
        unknown = self.restore(active=None, now=1200.0)
        self.assertEqual(unknown["status"], "deferred")
        self.assertEqual(self.fake.count("restore"), 0)
        ok = self.restore(active=(), now=1300.0)
        self.assertEqual(ok["status"], "restored")
        self.assertEqual(self.fake.count("restore"), 1)

    def test_failed_transition_defers_with_active_model_and_restores_after(self):
        self.enable()
        group = self.release()["group"]
        held = self.restore(active=("previous",), failed=True, group=group,
                            now=1300.0)
        self.assertEqual(held["status"], "deferred")
        self.assertIn("failed", life.load(self.state)["groups"][group]["cause"])
        self.assertEqual(self.fake.count("restore"), 0)
        ok = self.restore(active=(), failed=True, group=group, now=1400.0)
        self.assertEqual(ok["status"], "restored")
        self.assertEqual(self.fake.count("restore"), 1)

    def test_manual_change_is_preserved_across_repeated_ticks(self):
        self.enable()
        self.release()
        control.note_manual_change(state_path=self.state, now=1100.0,
                                   action="reopened")
        manual = self.restore(active=(), now=1200.0)
        self.assertEqual(manual["status"], "manual")
        self.assertEqual(self.fake.count("restore"), 0)
        for tick in range(1300, 1600, 100):
            self.assertEqual(self.restore(active=(), now=float(tick))["status"],
                             "idle")
        self.assertEqual(self.fake.count("restore"), 0)
        self.assertFalse(self.release(now=1700.0)["ok"])
        self.assertEqual(self.fake.count("prepare_release"), 1)
        control.clear_manual(state_path=self.state, now=1800.0)
        self.assertTrue(self.release(now=1800.0)["ok"])
        self.assertEqual(self.fake.count("prepare_release"), 2)

    def test_restore_backoff_and_quarantine_stop_after_three_attempts(self):
        self.enable()
        self.release()
        self.fake.restore_result = False
        first = self.restore(now=1100.0)
        self.assertEqual(first["status"], "failed")
        self.assertEqual(self.fake.count("restore"), 1)
        held = self.restore(now=1110.0)
        self.assertEqual(held["status"], "deferred")
        self.assertEqual(self.fake.count("restore"), 1)
        self.restore(now=1131.0)
        self.assertEqual(self.fake.count("restore"), 2)
        self.restore(now=1252.0)
        self.assertEqual(self.fake.count("restore"), 3)
        stopped = self.restore(now=9999.0)
        self.assertEqual(stopped["status"], "quarantined")
        self.assertEqual(self.fake.count("restore"), 3)
        self.assertEqual(life.load(self.state)["apps"]["hex"]["status"],
                         "quarantined")

    def test_disabling_opt_in_after_release_still_restores_hex(self):
        self.enable()
        self.release()
        self.enable({"enabled": False})
        result = self.restore(active=(), now=1200.0)
        self.assertEqual(result["status"], "restored")
        self.assertEqual(self.fake.count("restore"), 1)
        self.assertIn("previously released", " ".join(result["reasons"]))

    def test_existing_sunshine_group_is_never_restored_or_cancelled(self):
        self.enable()
        state = life.new_state()
        state["apps"]["sunshine"] = {
            "status": "released", "released_at": 1000.0, "restored_at": None,
            "group": "sun", "attempts": 0, "next_restore_at": None,
            "manual_at": None, "last_error": ""}
        state["groups"]["sun"] = {
            "apps": ["sunshine"], "status": "released",
            "max_restore_attempts": 3}
        life.save(state, self.state)
        sunshine = FakeHex()
        adapters = {"hex": self.fake, "sunshine": sunshine}
        result = control.restore_after_transition(
            active_models=(), config_path=self.config, state_path=self.state,
            adapters=adapters, now=1200.0)
        self.assertEqual(result["status"], "idle")
        self.assertEqual(sunshine.calls, [])
        cancelled = control.cancel(group="sun", state_path=self.state,
                                   adapters=adapters, now=1300.0)
        self.assertEqual(cancelled["groups"], [])
        self.assertEqual(sunshine.calls, [])
        self.assertEqual(life.load(self.state)["apps"]["sunshine"]["status"],
                         "released")

    def test_cooldown_prevents_immediate_release_after_restore(self):
        self.enable()
        self.release(now=1000.0)
        self.restore(active=(), now=1100.0)
        blocked = self.release(now=1150.0)
        self.assertFalse(blocked["ok"])
        self.assertIn("cooling", json.dumps(blocked))
        allowed = self.release(now=1300.0)
        self.assertTrue(allowed["ok"])
        self.assertEqual(self.fake.count("prepare_release"), 2)

    def test_cancel_restores_now_and_preserves_manual_changes(self):
        self.enable()
        self.release()
        cancelled = control.cancel(state_path=self.state, adapters=self.adapters,
                                   measure_free_mib=FakeMeasure(1700),
                                   now=1200.0)
        self.assertEqual(cancelled["status"], "restored")
        self.assertEqual(self.fake.count("restore"), 1)
        self.assertEqual(life.load(self.state)["apps"]["hex"]["status"], "restored")
        self.release(now=1500.0)
        control.note_manual_change(state_path=self.state, now=1600.0)
        again = control.cancel(state_path=self.state, adapters=self.adapters,
                               now=1700.0)
        self.assertEqual(again["restored"], [])
        self.assertEqual(self.fake.count("restore"), 1)


class Display(ControlTest):
    def test_status_lines_are_bounded_and_empty_without_state(self):
        self.enable()
        self.assertEqual(control.status_lines(self.state), [])
        self.release()
        lines = control.status_lines(self.state, now=1200.0)
        self.assertEqual(len(lines), 1)
        self.assertIn("Hex", lines[0])
        self.assertIn("released", lines[0])
        self.assertEqual(len(control.status_lines(self.state, now=1200.0,
                                                  limit=1)), 1)


if __name__ == "__main__":
    unittest.main()

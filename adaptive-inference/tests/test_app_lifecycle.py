"""Fixture-only tests for the opt-in idle app lifecycle adapter.

No subprocess, no signal, no real home state: adapters and memory measurements
are in-memory fakes, and every state file lives under /tmp/opencode.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_lifecycle as life

GOOD = {"running": True, "busy": False, "sessions": 0, "unsaved": False,
        "pinned": False, "requesting": False, "capture": False,
        "managed": False, "unknown": False}


class FakeAdapter:
    def __init__(self, probe=None, token="token-1", confirm=True, restore=True):
        self.probe_result = dict(GOOD if probe is None else probe)
        self.token = token
        self.confirm_result = confirm
        self.restore_result = restore
        self.calls = []

    def probe(self):
        self.calls.append(("probe",))
        return dict(self.probe_result)

    def prepare_release(self, app_id):
        self.calls.append(("prepare_release", app_id))
        return self.token

    def confirm_release(self, app_id, token):
        self.calls.append(("confirm_release", app_id, token))
        return self.confirm_result

    def restore(self, app_id):
        self.calls.append(("restore", app_id))
        return self.restore_result


class PartialAdapter:
    """Reports state and restores, but cannot perform a two-phase release."""

    def __init__(self):
        self.calls = []

    def probe(self):
        self.calls.append(("probe",))
        return dict(GOOD)

    def restore(self, app_id):
        self.calls.append(("restore", app_id))
        return True


class RaisingAdapter(FakeAdapter):
    def probe(self):
        self.calls.append(("probe",))
        raise OSError("probe failed")


class FakeMeasure:
    def __init__(self, *values):
        self.values = list(values)
        self.calls = 0

    def __call__(self):
        value = self.values[min(self.calls, len(self.values) - 1)]
        self.calls += 1
        return value


class LifecycleTest(unittest.TestCase):
    def setUp(self):
        self.state = life.new_state()
        self.policy = life.Policy(enabled=True, allowlist=frozenset({"hex"}))
        self.adapter = FakeAdapter()
        self.adapters = {"hex": self.adapter}

    def plan(self, now=1000.0, probes=None, adapters=None, policy=None, **kwargs):
        probes = {"hex": dict(GOOD)} if probes is None else probes
        return life.plan_release(self.state, policy or self.policy, probes,
                                 adapters if adapters is not None else self.adapters,
                                 now=now, **kwargs)

    def do_release(self, now=1000.0, required=0, before=1000, after=1600, **kwargs):
        plan = self.plan(now=now, required_mib=required)
        self.assertTrue(plan["allowed"], plan)
        measure = kwargs.pop("measure_free_mib", FakeMeasure(before, after))
        result = life.release(self.state, self.policy, plan, self.adapters,
                              measure_free_mib=measure, now=now, **kwargs)
        self.assertTrue(result["ok"], result)
        return result

    def release_calls(self):
        return [call for call in self.adapter.calls if call[0] == "restore"]


class DisabledAndAllowlist(LifecycleTest):
    def test_disabled_by_default_and_no_probe(self):
        plan = life.plan_release(self.state, life.Policy(),
                                 {"hex": dict(GOOD)}, self.adapters)
        self.assertFalse(plan["allowed"])
        self.assertIn("disabled", " ".join(plan["reasons"]))
        self.assertEqual(self.adapter.calls, [])

    def test_app_outside_module_allowlist_is_never_considered(self):
        policy = life.Policy(enabled=True, allowlist=frozenset({"firefox"}))
        plan = self.plan(policy=policy, probes={}, adapters={})
        self.assertFalse(plan["allowed"])
        self.assertEqual(plan["skipped"][0]["app"], "firefox")
        self.assertIn("not an allowlisted app", plan["skipped"][0]["reasons"])

    def test_empty_allowlist_is_not_consent(self):
        plan = self.plan(policy=life.Policy(enabled=True), probes={}, adapters={})
        self.assertFalse(plan["allowed"])
        self.assertIn("no allowlisted apps", " ".join(plan["reasons"]))


class ProbeSafety(LifecycleTest):
    def test_busy_session_and_unsafe_states_block_release(self):
        cases = [
            ({"busy": True}, "busy"),
            ({"sessions": 1}, "session"),
            ({"sessions": ["meeting"]}, "session"),
            ({"unsaved": True}, "unsaved"),
            ({"pinned": True}, "pinned"),
            ({"requesting": True}, "requesting"),
            ({"capture": True}, "capture"),
            ({"managed": True}, "managed"),
            ({"unknown": True}, "unverified"),
            ({"running": False}, "not running"),
        ]
        for overrides, word in cases:
            with self.subTest(overrides=overrides):
                self.state = life.new_state()
                probe = dict(GOOD, **overrides)
                plan = self.plan(probes={"hex": probe})
                self.assertFalse(plan["allowed"])
                self.assertIn(word, " ".join(plan["skipped"][0]["reasons"]))
                self.assertEqual(self.adapter.calls, [])

    def test_missing_probe_fields_are_incomplete_not_consent(self):
        probe = dict(GOOD)
        del probe["sessions"]
        plan = self.plan(probes={"hex": probe})
        self.assertFalse(plan["allowed"])
        self.assertIn("state incomplete (sessions)",
                      " ".join(plan["skipped"][0]["reasons"]))

    def test_unreadable_probe_blocks_release(self):
        plan = self.plan(probes={"hex": None})
        self.assertFalse(plan["allowed"])
        self.assertIn("unreadable", " ".join(plan["skipped"][0]["reasons"]))

    def test_probe_exception_collects_as_unreadable(self):
        probes = life.collect_probes(self.policy, {"hex": RaisingAdapter()})
        self.assertEqual(probes, {"hex": None})
        plan = self.plan(probes=probes)
        self.assertFalse(plan["allowed"])

    def test_busy_gate_or_capture_blocks_even_an_idle_app(self):
        for context in ({"gpu_holder": {"purpose": "render:job-7"}},
                        {"admission_busy": True},
                        {"capture_active": True}):
            with self.subTest(context=context):
                plan = self.plan(context=context)
                self.assertFalse(plan["allowed"])
                self.assertTrue(plan["reasons"])


class ReleaseSafety(LifecycleTest):
    def test_two_phase_release_records_measured_group(self):
        result = self.do_release(required=500, before=1000, after=1600)
        self.assertEqual(result["group"], self.state["apps"]["hex"]["group"])
        self.assertEqual(result["reclaimed_mib"], 600)
        self.assertFalse(result["shortfall"])
        self.assertEqual(
            ("confirm_release", "hex", "token-1") in self.adapter.calls, True)
        group = self.state["groups"][result["group"]]
        self.assertEqual(group["apps"], ["hex"])
        self.assertEqual(group["status"], "released")
        self.assertFalse(group["shortfall"])

    def test_missing_token_releases_nothing(self):
        self.adapter.token = ""
        plan = self.plan()
        result = life.release(self.state, self.policy, plan, self.adapters,
                              measure_free_mib=FakeMeasure(1000, 1000), now=1000.0)
        self.assertFalse(result["ok"])
        self.assertEqual(self.state["groups"], {})
        self.assertEqual(self.state["apps"], {})
        self.assertNotIn("confirm_release", [call[0] for call in self.adapter.calls])
        self.assertIn("token", " ".join(result["skipped"][0]["reasons"]))

    def test_app_that_became_busy_after_planning_is_rechecked(self):
        plan = self.plan()
        self.adapter.probe_result["busy"] = True
        result = life.release(self.state, self.policy, plan, self.adapters, now=1000.0)
        self.assertFalse(result["ok"])
        self.assertIn("busy", " ".join(result["skipped"][0]["reasons"]))
        self.assertNotIn("prepare_release", [call[0] for call in self.adapter.calls])
        self.assertEqual(self.state["groups"], {})

    def test_unconfirmed_release_is_not_recorded(self):
        self.adapter.confirm_result = False
        plan = self.plan()
        result = life.release(self.state, self.policy, plan, self.adapters, now=1000.0)
        self.assertFalse(result["ok"])
        self.assertEqual(self.state["groups"], {})
        self.assertIn("not confirmed", " ".join(result["skipped"][0]["reasons"]))

    def test_incomplete_adapter_never_plans(self):
        adapter = PartialAdapter()
        plan = self.plan(adapters={"hex": adapter})
        self.assertFalse(plan["allowed"])
        self.assertIn("adapter lacks prepare_release, confirm_release",
                      " ".join(plan["skipped"][0]["reasons"]))
        self.assertEqual(adapter.calls, [])

    def test_release_refuses_plan_missing_its_allowlist(self):
        plan = {"allowed": True, "apps": ["sunshine"], "required_mib": 0}
        result = life.release(self.state, self.policy, plan, {}, now=1000.0)
        self.assertFalse(result["ok"])
        self.assertIn("no allowlisted apps", " ".join(result["reasons"]))

    def test_released_app_cannot_be_released_twice(self):
        self.do_release()
        plan = self.plan(now=1001.0)
        self.assertFalse(plan["allowed"])
        self.assertIn("already released", " ".join(plan["skipped"][0]["reasons"]))

    def test_duplicate_group_id_is_refused(self):
        plan = self.plan()
        first = life.release(self.state, self.policy, plan, self.adapters,
                             group_id="same-group", now=1000.0)
        self.assertTrue(first["ok"])
        self.state["apps"]["hex"]["status"] = "idle"
        again = life.release(self.state, self.policy, plan, self.adapters,
                             group_id="same-group", now=1001.0)
        self.assertFalse(again["ok"])
        self.assertIn("already exists", again["reasons"][0])

    def test_shortfall_is_measured_not_credited(self):
        result = self.do_release(required=500, before=1000, after=1100)
        self.assertEqual(result["reclaimed_mib"], 100)
        self.assertTrue(result["shortfall"])
        self.assertTrue(self.state["groups"][result["group"]]["shortfall"])

    def test_unmeasured_reclaim_is_a_trial_not_a_guarantee(self):
        plan = self.plan(required_mib=500)
        self.assertTrue(plan["allowed"])
        self.assertTrue(plan["trial"])
        self.assertIn("unmeasured", " ".join(plan["notes"]))


class RestoreSafety(LifecycleTest):
    def test_cooldown_blocks_another_release_until_it_elapses(self):
        result = self.do_release()
        restored = life.restore(self.state, result["group"], self.adapters, now=1100.0)
        self.assertEqual(restored["status"], "restored")
        blocked = self.plan(now=1150.0)
        self.assertFalse(blocked["allowed"])
        self.assertIn("cooling down", " ".join(blocked["skipped"][0]["reasons"]))
        self.assertTrue(self.plan(now=1300.0)["allowed"])

    def test_failed_restores_back_off_then_quarantine(self):
        result = self.do_release()
        self.adapter.restore_result = False
        calls_before = len(self.release_calls())

        first = life.restore(self.state, result["group"], self.adapters, now=1100.0)
        self.assertEqual(first["status"], "failed_restore")
        self.assertEqual(self.state["apps"]["hex"]["attempts"], 1)
        self.assertEqual(self.state["apps"]["hex"]["next_restore_at"], 1130.0)

        held = life.restore(self.state, result["group"], self.adapters, now=1120.0)
        self.assertEqual(held["status"], "deferred")
        self.assertEqual(len(self.release_calls()), calls_before + 1)

        life.restore(self.state, result["group"], self.adapters, now=1131.0)
        self.assertEqual(self.state["apps"]["hex"]["attempts"], 2)
        last = life.restore(self.state, result["group"], self.adapters, now=1252.0)
        self.assertEqual(last["status"], "failed_restore")
        self.assertEqual(self.state["apps"]["hex"]["status"], "quarantined")
        self.assertEqual(len(self.release_calls()), calls_before + 3)

        # No automatic fourth attempt, even long after the backoff.
        stopped = life.restore(self.state, result["group"], self.adapters, now=9999.0)
        self.assertEqual(stopped["status"], "restored")
        self.assertEqual(len(self.release_calls()), calls_before + 3)
        self.assertFalse(self.plan(now=10000.0)["allowed"])
        self.assertTrue(self.plan(now=10000.0)["skipped"])
        life.clear_quarantine(self.state, "hex")
        self.assertTrue(self.plan(now=10000.0)["allowed"])

    def test_manual_reopen_is_never_restored(self):
        result = self.do_release()
        life.note_manual_change(self.state, "hex", now=1200.0, action="reopened")
        restored = life.restore(self.state, result["group"], self.adapters, now=1300.0)
        self.assertEqual(restored["status"], "manual")
        self.assertEqual(self.release_calls(), [])
        self.assertEqual(self.state["apps"]["hex"]["status"], "manual")
        self.assertFalse(self.plan(now=1400.0)["allowed"])
        life.clear_manual(self.state, "hex")
        self.assertTrue(self.plan(now=1400.0)["allowed"])

    def test_restore_defers_while_target_uses_the_memory(self):
        result = self.do_release()
        deferred = life.restore(self.state, result["group"], self.adapters,
                                context={"target_active": True}, now=1100.0)
        self.assertEqual(deferred["status"], "deferred")
        self.assertEqual(self.release_calls(), [])
        after = life.restore(self.state, result["group"], self.adapters,
                             context={}, now=1200.0)
        self.assertEqual(after["status"], "restored")
        self.assertEqual(len(self.release_calls()), 1)

    def test_failed_load_gives_closed_apps_back_immediately(self):
        result = self.do_release()
        life.restore(self.state, result["group"], self.adapters,
                     context={"target_active": True}, now=1100.0)
        measure = FakeMeasure(1700)
        restored = life.handle_load_failed(self.state, result["group"],
                                           self.adapters, now=1200.0,
                                           measure_free_mib=measure)
        self.assertEqual(restored["status"], "restored")
        self.assertEqual(restored["restored"], ["hex"])
        self.assertEqual(len(self.release_calls()), 1)
        self.assertIn("load failed", self.state["groups"][result["group"]]["cause"])
        self.assertEqual(self.state["groups"][result["group"]]["restored_free_mib"], 1700)

    def test_cancel_restores_and_records_the_cancel(self):
        result = self.do_release()
        cancelled = life.cancel(self.state, result["group"], self.adapters, now=1400.0)
        self.assertTrue(cancelled["cancelled"])
        self.assertEqual(cancelled["status"], "restored")
        group = self.state["groups"][result["group"]]
        self.assertEqual(group["cancelled_at"], 1400.0)
        self.assertIn("cancelled", group["cause"])
        self.assertEqual(self.state["apps"]["hex"]["status"], "restored")

    def test_restore_touches_only_its_own_released_group(self):
        result = self.do_release()
        self.state["apps"]["sunshine"] = {
            "status": "released", "released_at": 900.0, "restored_at": None,
            "group": "other-group", "attempts": 0, "next_restore_at": None,
            "manual_at": None, "last_error": ""}
        self.state["groups"]["other-group"] = {
            "apps": ["sunshine"], "status": "released",
            "max_restore_attempts": 3}
        sunshine = FakeAdapter()
        restored = life.restore(self.state, result["group"],
                                {"hex": self.adapter, "sunshine": sunshine},
                                now=1500.0)
        self.assertEqual(restored["restored"], ["hex"])
        self.assertEqual(self.state["apps"]["sunshine"]["status"], "released")
        self.assertEqual(sunshine.calls, [])

    def test_missing_adapter_is_a_recorded_failure_not_a_retry_loop(self):
        result = self.do_release()
        failed = life.restore(self.state, result["group"], {}, now=1100.0)
        self.assertEqual(failed["status"], "failed_restore")
        self.assertIn("no adapter registered", failed["failed"][0]["error"])
        self.assertEqual(self.state["apps"]["hex"]["attempts"], 1)

    def test_restore_is_idempotent(self):
        result = self.do_release()
        life.restore(self.state, result["group"], self.adapters, now=1100.0)
        again = life.restore(self.state, result["group"], self.adapters, now=1200.0)
        self.assertEqual(again["status"], "restored")
        self.assertEqual(again["restored"], [])
        self.assertEqual(len(self.release_calls()), 1)


class StateAndDisplay(LifecycleTest):
    def test_persistence_round_trip_private_and_corrupt_safe(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            path = Path(directory) / "state.json"
            result = self.do_release(required=500)
            life.save(self.state, path)
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            loaded = life.load(path)
            self.assertEqual(loaded["apps"]["hex"]["status"], "released")
            self.assertEqual(loaded["groups"][result["group"]]["apps"], ["hex"])
            path.write_text("{not json")
            self.assertEqual(life.load(path), life.new_state())
            path.write_text(json.dumps({"schema": 99, "apps": {"hex": {}}}))
            self.assertEqual(life.load(path), life.new_state())

    def test_status_lines_are_bounded_and_truthful(self):
        self.do_release(required=500, before=1000, after=1100)
        self.state["apps"]["sunshine"] = {
            "status": "manual", "released_at": None, "restored_at": None,
            "group": None, "attempts": 0, "next_restore_at": None,
            "manual_at": 1100.0, "last_error": ""}
        lines = life.status_lines(self.state, now=1200.0, limit=5)
        self.assertEqual(len(lines), 2)
        self.assertTrue(any("released" in line and "less than needed" in line
                            for line in lines))
        self.assertTrue(any("manual change" in line for line in lines))
        self.assertEqual(len(life.status_lines(self.state, now=1200.0, limit=1)), 1)

    def test_module_has_no_command_or_signal_path(self):
        source = Path(life.__file__).read_text()
        for token in ("subprocess", "os.system", "os.kill", "os.exec",
                      "Popen(", "signal."):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Deterministic T13 acceptance-harness tests (no display, no GPU, no live calls).

The harness mirrors the procedure in
``assets/reports/adaptive-inference-20261206/T13-ACCEPTANCE-SCRIPT.md``.
Every subprocess call goes through an injectable runner and is patched in the
tests; nothing is loaded, stopped, paused or restarted on the host. Passing
these tests is *not* evidence for the live acceptance table.

Run through the isolated runner::

    scripts/test-isolated.py test_t13_acceptance
"""
from __future__ import annotations

import subprocess
import unittest
from unittest.mock import patch

LM = "local-model"
ADMIT = "local-admit-client"
CONTROL = "127.0.0.1:18091"
GATE = "127.0.0.1:18081"

POOL = "liquid-fusion-2b-pool3"
SLOW_BRAIN = "qwen4-35b-a3b-abliterated-core"
OVER_BUDGET_BRAIN = "qwen4-35b-a3b-compact"

SIDECAR_PROBES = {
    "status": ["curl", "-fsS", "http://%s/status" % CONTROL],
    "pause": ["curl", "-fsS", "-X", "POST", "http://%s/pause" % CONTROL],
    "resume": ["curl", "-fsS", "-X", "POST", "http://%s/resume" % CONTROL],
    "metrics": ["curl", "-fsS", "http://%s/metrics" % GATE],
}

# Step number -> exact argv list issued by that acceptance step.
STEP_COMMANDS = {
    1: [[LM, "team", "up", "development-coresident", "--yes"]],
    2: [
        [LM, "stop", POOL, "--yes"],
        [LM, "capacity", "--json"],
        [LM, "team", "status"],
    ],
    3: [[LM, "stop", SLOW_BRAIN, "--yes"]],
    4: [[LM, "team", "up", "development-fast-coresident", "--yes"]],
    5: [[LM, "add", OVER_BUDGET_BRAIN, "--yes"]],
    6: [[ADMIT, "status"], SIDECAR_PROBES["metrics"]],
    7: [
        [LM, "external", "list", "--json"],
        [LM, "team", "preflight", "development-coresident", "--json"],
        [LM, "admission", "pause", "--yes"],
        [LM, "admission", "status", "--json"],
        [LM, "admission", "resume", "--yes"],
        [LM, "admission", "status", "--json"],
        [LM, "disable", "--safe", "--yes"],
        SIDECAR_PROBES["status"],
        SIDECAR_PROBES["pause"],
        SIDECAR_PROBES["resume"],
    ],
}

# "ready" is a team configuration state, never a card load status.
READY = "ready"
CARD_STATUSES = ("loaded", "partial", "stopped", "failed")


def _proc(code, out="", err=""):
    return subprocess.CompletedProcess(args=[], returncode=code,
                                       stdout=out, stderr=err)


def commands_for(step):
    """Exact commands an acceptance step is allowed to issue."""
    return STEP_COMMANDS[step]


def run_cli(argv, runner=None):
    """Run one command through an injectable runner; capture the result.

    ``runner`` defaults to ``subprocess.run`` resolved at call time so tests can
    patch it. No command is executed unless a runner actually invokes it.
    """
    runner = runner or subprocess.run
    try:
        proc = runner(argv, capture_output=True, text=True, check=False)
        return {
            "argv": list(argv),
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except OSError as exc:  # command missing -> deterministic failure row
        return {"argv": list(argv), "returncode": 127, "stdout": "",
                "stderr": str(exc)}


def run_step(step, runner=None):
    """Run every command for a step in order and return their result rows."""
    return [run_cli(argv, runner) for argv in commands_for(step)]


def load_status(loaded, total, ok=True):
    """Card status from counts; invalid or failed input can never be 'ready'."""
    if not ok or total <= 0 or loaded < 0 or loaded > total:
        return "failed"
    if loaded == total:
        return "loaded"
    if loaded == 0:
        return "stopped"
    return "partial"


def card_label(loaded, total, ok=True):
    status = load_status(loaded, total, ok)
    if status == "loaded":
        return "loaded (%d/%d)" % (loaded, total)
    if status == "partial":
        return "partial (%d/%d)" % (loaded, total)
    if status == "stopped":
        return "stopped (0/%d)" % total
    return "failed (load incomplete)"


def claim_ready(loaded, total, ok=True):
    """True only for a fully loaded card; never for partial/failed/stopped."""
    return load_status(loaded, total, ok) == "loaded"


def render_card(loaded, total, ok=True):
    return {
        "status": load_status(loaded, total, ok),
        "label": card_label(loaded, total, ok),
        "ready": claim_ready(loaded, total, ok),
    }


def statuses_agree(capacity_ids, team_status_ids):
    """Capacity JSON and team status must report the same resident set."""
    return set(capacity_ids) == set(team_status_ids)


def shared_pool_guard(team_id, pool, teams):
    """Return the active owner of a shared pool, or None if it is free.

    ``teams`` maps team id -> {"pool": id, "active": bool}.
    """
    for other, info in teams.items():
        if other != team_id and info.get("active") and info.get("pool") == pool:
            return other
    return None


class T13AcceptanceHarnessTest(unittest.TestCase):
    def test_step1_load_command(self):
        self.assertEqual(commands_for(1),
                         [[LM, "team", "up", "development-coresident", "--yes"]])
        with patch("subprocess.run") as runner:
            runner.return_value = _proc(0)
            row = run_step(1)[0]
        runner.assert_called_once_with(
            [LM, "team", "up", "development-coresident", "--yes"],
            capture_output=True, text=True, check=False)
        self.assertEqual(row["returncode"], 0)

    def test_step2_pool_stop_and_agreement_commands(self):
        self.assertEqual(commands_for(2), [
            [LM, "stop", POOL, "--yes"],
            [LM, "capacity", "--json"],
            [LM, "team", "status"],
        ])
        with patch("subprocess.run") as runner:
            runner.side_effect = [
                _proc(0, "stopped"),
                _proc(0, '{"residents":[{"id":"brain"}]}'),
                _proc(0, "brain"),
            ]
            rows = run_step(2)
        self.assertEqual([r["argv"] for r in rows], commands_for(2))
        self.assertEqual([r["returncode"] for r in rows], [0, 0, 0])

    def test_step2_capacity_and_team_status_agree(self):
        self.assertTrue(statuses_agree(["brain"], ["brain"]))
        self.assertFalse(statuses_agree(["brain"], ["brain", POOL]))
        self.assertFalse(statuses_agree([], ["brain"]))

    def test_step3_brain_stop_command(self):
        self.assertEqual(commands_for(3),
                         [[LM, "stop", SLOW_BRAIN, "--yes"]])
        with patch("subprocess.run") as runner:
            runner.return_value = _proc(0)
            rows = run_step(3)
        runner.assert_called_once()
        self.assertEqual(rows[0]["argv"], [LM, "stop", SLOW_BRAIN, "--yes"])
        self.assertEqual(render_card(0, 2)["label"], "stopped (0/2)")

    def test_step4_fast_team_and_shared_pool_guard(self):
        self.assertEqual(commands_for(4),
                         [[LM, "team", "up", "development-fast-coresident", "--yes"]])
        teams = {
            "development-coresident": {"pool": POOL, "active": True},
            "development-fast-coresident": {"pool": POOL, "active": True},
        }
        self.assertEqual(
            shared_pool_guard("development-coresident", POOL, teams),
            "development-fast-coresident")
        self.assertIsNone(shared_pool_guard(
            "development-coresident", POOL,
            {"development-coresident": {"pool": POOL, "active": False}}))

    def test_step5_impossible_fit_never_ready(self):
        self.assertEqual(commands_for(5),
                         [[LM, "add", OVER_BUDGET_BRAIN, "--yes"]])
        for loaded, total, ok in ((1, 2, True), (2, 2, False), (0, 2, False)):
            card = render_card(loaded, total, ok)
            self.assertFalse(card["ready"])
            self.assertNotEqual(card["status"], READY)
            self.assertNotIn(READY, card["label"])

    def test_step6_header_comparison_commands(self):
        self.assertEqual(commands_for(6),
                         [[ADMIT, "status"], SIDECAR_PROBES["metrics"]])
        self.assertEqual(SIDECAR_PROBES["metrics"],
                         ["curl", "-fsS", "http://127.0.0.1:18081/metrics"])

    def test_step7_reservation_pause_resume_disable_commands(self):
        cmds = commands_for(7)
        self.assertIn([LM, "external", "list", "--json"], cmds)
        self.assertIn([LM, "team", "preflight", "development-coresident", "--json"], cmds)
        self.assertIn([LM, "admission", "pause", "--yes"], cmds)
        self.assertIn([LM, "admission", "status", "--json"], cmds)
        self.assertIn([LM, "admission", "resume", "--yes"], cmds)
        self.assertIn([LM, "disable", "--safe", "--yes"], cmds)
        self.assertIn(SIDECAR_PROBES["status"], cmds)
        self.assertIn(SIDECAR_PROBES["pause"], cmds)
        self.assertIn(SIDECAR_PROBES["resume"], cmds)

    def test_run_step_captures_failure_without_live_call(self):
        with patch("subprocess.run") as runner:
            runner.side_effect = OSError("not found")
            rows = run_step(5)
        self.assertEqual(runner.call_count, 1)
        self.assertEqual(rows[0]["returncode"], 127)
        self.assertEqual(rows[0]["argv"], commands_for(5)[0])

    def test_card_status_transitions(self):
        self.assertEqual(render_card(2, 2), {
            "status": "loaded", "label": "loaded (2/2)", "ready": True})
        self.assertEqual(render_card(1, 2), {
            "status": "partial", "label": "partial (1/2)", "ready": False})
        self.assertEqual(render_card(0, 2), {
            "status": "stopped", "label": "stopped (0/2)", "ready": False})
        self.assertEqual(render_card(2, 2, ok=False), {
            "status": "failed", "label": "failed (load incomplete)", "ready": False})
        self.assertNotIn(READY, CARD_STATUSES)


if __name__ == "__main__":
    unittest.main()

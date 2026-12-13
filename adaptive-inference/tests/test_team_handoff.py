"""Team-handoff tests: bounded deferral waits, capacity, partial state.

Every outside boundary is patched: ``subprocess``, the clock and the event log.
No ``local-model`` call, GPU, network, service or agent is touched, and the
tests run inside the standard ``/tmp/opencode`` sandbox via ``_isolation``.

The behaviour under test (ES4 team section):

* a not-started deferral ("Load deferred:", "GPU busy:", ...) is waited out,
  bounded by ``LOAD_WAIT_S``, with one ``load_deferred`` event per wait;
* anything else is final on the first non-zero result (no blind retries);
* the RAM precheck uses ``local-model capacity --json``, so it honors active
  reservations, and only falls back to raw meminfo when capacity is unavailable;
* a hard load failure names the residents that existed before the attempt.
"""
from __future__ import annotations

import json
import subprocess as real_subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _isolation import ensure_isolated

TEAMFLOW = ensure_isolated().adaptive / "teamflow"
sys.path.insert(0, str(TEAMFLOW))
import runner  # noqa: E402

LOG = Path("/tmp/opencode/team-handoff-events.jsonl")
CAPACITY_OK = 40000


class Clock:
    """Deterministic clock: sleeping advances time instead of blocking."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def completed(returncode: int, stdout: str = "", stderr: str = ""):
    return SimpleNamespace(returncode=returncode, stdout=stdout,
                           stderr=stderr)


def fake_subprocess(run):
    """Module stand-in: runner also reads its exception classes."""
    return SimpleNamespace(run=run,
                           SubprocessError=real_subprocess.SubprocessError,
                           TimeoutExpired=real_subprocess.TimeoutExpired)


class TeamHandoffCase(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.events: list[dict] = []
        self.calls: list[list[str]] = []
        self.original_pool = runner.POOL_MODEL
        patches = [
            mock.patch.object(runner, "time", self.clock),
            mock.patch.object(
                runner, "log_event",
                side_effect=lambda path, event: self.events.append(event)),
            mock.patch.object(runner, "opencode_mib", return_value=0),
            mock.patch.object(runner, "MIN_AVAILABLE_MB", 12000),
            mock.patch.object(runner, "LOAD_WAIT_S", 20),
            mock.patch.object(runner, "LOAD_POLL_S", 5),
            mock.patch.object(runner, "team_pool_model",
                              return_value="local-llama/test-pool"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(setattr, runner, "POOL_MODEL", self.original_pool)

    # -- fixtures ---------------------------------------------------------
    def capacity(self, effective: int | None = CAPACITY_OK,
                 residents: tuple[str, ...] = ("m1", "m2")) -> None:
        snapshot: dict = {"residents": [{"id": rid} for rid in residents]}
        if effective is not None:
            snapshot["effective_available_mib"] = effective
        patch = mock.patch.object(runner, "capacity_snapshot",
                                  return_value=snapshot)
        patch.start()
        self.addCleanup(patch.stop)

    def loads(self, outcomes: list) -> None:
        queue = list(outcomes)

        def fake(argv, **kwargs):
            self.calls.append(list(argv))
            return queue.pop(0) if len(queue) > 1 else queue[0]

        patch = mock.patch.object(runner, "subprocess",
                                  fake_subprocess(fake))
        patch.start()
        self.addCleanup(patch.stop)

    def deferred_events(self) -> list[dict]:
        return [e for e in self.events if e.get("event") == "load_deferred"]

    # -- deferral classification -----------------------------------------
    def test_every_not_started_marker_is_a_deferral(self):
        for marker in runner.DEFERRED_MARKERS:
            with self.subTest(marker=marker):
                self.assertTrue(runner.deferred_output(f"{marker} 30s"))
                self.assertFalse(runner.deferred_output(f"partial load failed: {marker} 30s"))
        self.assertTrue(runner.deferred_output("gpu busy: m1 is resident"))
        self.assertTrue(runner.deferred_output("LOAD DEFERRED: queue busy"))

    def test_real_errors_are_not_deferrals(self):
        for text in ("error: model m9 is not registered",
                     "Cannot load: not enough VRAM",
                     "traceback: KeyError",
                     "",
                     None):
            with self.subTest(text=text):
                self.assertFalse(runner.deferred_output(text))

    # -- bounded wait, never a blind retry -------------------------------
    def test_deferral_then_success_waits_and_logs_each_wait(self):
        self.capacity()
        self.loads([completed(1, stderr="Load deferred: another phase is loading"),
                    completed(1, stderr="GPU busy: brain is resident"),
                    completed(0, stdout="brain loaded")])
        event = runner.load_phase("brain", LOG)
        self.assertEqual(event["rc"], 0)
        self.assertEqual(event["lock_waits"], 2)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual([e["wait"] for e in self.deferred_events()], [1, 2])
        self.assertEqual(self.clock.sleeps, [5, 5])
        self.assertEqual(event["available_mib"], CAPACITY_OK)
        self.assertEqual(event["available_source"], "capacity")

    def test_persistent_deferral_raises_after_the_bounded_deadline(self):
        self.capacity()
        self.loads([completed(1, stderr="GPU busy: Switch deferred: m1")])
        with self.assertRaises(RuntimeError) as raised:
            runner.load_phase("brain", LOG)
        message = str(raised.exception)
        # 20 s window at 5 s per wait: four waits, then the fifth result is
        # past the deadline and is final. Finite, and never unbounded.
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.clock.sleeps, [5, 5, 5, 5])
        self.assertIn("phase load failed", message)
        self.assertIn("Team state is partial", message)

    def test_zero_wait_budget_single_attempts_a_deferral(self):
        self.capacity()
        runner.LOAD_WAIT_S = 0
        self.loads([completed(1, stderr="Load deferred: queue busy")])
        with self.assertRaises(RuntimeError):
            runner.load_phase("pool", LOG)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.clock.sleeps, [])

    def test_ordinary_failure_is_not_retried(self):
        self.capacity()
        self.loads([completed(1, stderr="error: model m9 is not registered")])
        with self.assertRaises(RuntimeError):
            runner.load_phase("brain", LOG)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.deferred_events(), [])

    def test_success_is_a_single_attempt(self):
        self.capacity()
        self.loads([completed(0, stdout="already loaded")])
        event = runner.load_phase("brain", LOG)
        self.assertEqual(self.clock.sleeps, [])
        self.assertEqual(event["lock_waits"], 0)
        self.assertEqual(len(self.calls), 1)

    def test_team_up_uses_the_same_bounded_deferral(self):
        self.capacity()
        self.loads([completed(1, stderr="Cannot reserve the switch window"),
                    completed(0, stdout="team up")])
        event = runner.load_team(LOG)
        self.assertEqual(event["event"], "load_team")
        self.assertEqual(event["lock_waits"], 1)
        self.assertEqual(self.calls[0][:3], [runner.LOCAL_MODEL, "team", "up"])
        self.assertEqual(runner.POOL_MODEL, "local-llama/test-pool")

    def test_team_up_failure_names_prior_residents(self):
        self.capacity(residents=("brain-a", "pool-b"))
        self.loads([completed(1, stderr="error: member would not start")])
        with self.assertRaises(RuntimeError) as raised:
            runner.load_team(LOG)
        message = str(raised.exception)
        self.assertIn("previous residents: brain-a, pool-b", message)
        self.assertIn("`local-model team status`", message)
        self.assertEqual(len(self.calls), 1)

    # -- reservation-aware capacity --------------------------------------
    def test_precheck_uses_reservation_aware_capacity_not_raw_meminfo(self):
        # Raw meminfo is plentiful; reserved-adjusted capacity is not.
        self.capacity(effective=9000)
        meminfo = mock.patch.object(runner, "memory_mib", return_value=64000)
        meminfo.start()
        self.addCleanup(meminfo.stop)
        self.loads([completed(0, stdout="should not run")])
        with self.assertRaises(RuntimeError) as raised:
            runner.load_phase("brain", LOG)
        message = str(raised.exception)
        self.assertIn("only 9000 MiB RAM available (capacity)", message)
        self.assertEqual(self.calls, [])

    def test_capacity_mib_prefers_effective_value(self):
        value, source = runner.capacity_mib(
            {"effective_available_mib": 21000,
             "ram": {"available_mib": 50000}})
        self.assertEqual((value, source), (21000, "capacity"))

    def test_capacity_mib_falls_back_to_meminfo(self):
        with mock.patch.object(runner, "memory_mib", return_value=24000):
            self.assertEqual(runner.capacity_mib({}),
                             (24000, "capacity-unavailable"))
        with mock.patch.object(runner, "memory_mib", return_value=0):
            self.assertEqual(runner.capacity_mib({}), (None, "unknown"))

    def test_capacity_mib_ignores_non_integer_effective_value(self):
        fallback = mock.patch.object(runner, "memory_mib", return_value=24000)
        fallback.start()
        self.addCleanup(fallback.stop)
        self.assertEqual(
            runner.capacity_mib({"effective_available_mib": None})[1],
            "capacity-unavailable")
        self.assertEqual(
            runner.capacity_mib({"effective_available_mib": True})[1],
            "capacity-unavailable")

    # -- capacity snapshot parsing ---------------------------------------
    def test_capacity_snapshot_parses_cli_json(self):
        payload = {"effective_available_mib": 1234,
                   "reservations": [{"id": "gaming"}]}
        with mock.patch.object(
                runner, "subprocess",
                fake_subprocess(lambda *a, **k: completed(
                    0, stdout=json.dumps(payload)))):
            self.assertEqual(runner.capacity_snapshot(), payload)

    def test_capacity_snapshot_is_empty_when_cli_is_unusable(self):
        cases = [
            fake_subprocess(lambda *a, **k: completed(0, stdout="not json")),
            fake_subprocess(lambda *a, **k: completed(1, stderr="boom")),
            fake_subprocess(lambda *a, **k: _raise(OSError("no cli"))),
        ]
        for fake in cases:
            with self.subTest(fake=fake):
                with mock.patch.object(runner, "subprocess", fake):
                    self.assertEqual(runner.capacity_snapshot(), {})

    def test_resident_ids_ignores_malformed_rows(self):
        self.assertEqual(
            runner.resident_ids({"residents": [{"id": "m1"}, {}, None,
                                               {"id": 7}, "junk"]}),
            ["m1", "7"])
        self.assertEqual(runner.resident_ids({}), [])
        self.assertEqual(runner.resident_ids({"residents": "nope"}), [])

    def test_partial_failure_message_without_residents(self):
        message = runner.partial_failure("team load failed: x", [])
        self.assertIn("previous residents: none", message)
        self.assertIn("Team state is partial", message)


def _raise(exc):
    raise exc


if __name__ == "__main__":
    unittest.main()

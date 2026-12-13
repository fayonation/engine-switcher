"""Fixture-only tests for `adaptive-inference/loki_relief.py`.

Nothing here touches the host: no systemd command runs, no HTTP request is
made, every clock is fake and every service property and idle reply is a
fixture. The point is to prove the fail-closed rules, not to exercise the live
voice backend (which has no idle API until the coordinated patch is applied).
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaptive-inference"))
import loki_relief as relief

GIB = 1024 ** 3
MIB = 1024 ** 2
EXEC = ("{ path=/bin/bash ; argv[]=/bin/bash "
        "/home/test/Projects/opencode-voice-console/scripts/loki-web.sh --audio ; "
        "ignore_errors=no ; start_time=[Sun 2026-12-13 10:53:44 +00] ; "
        "stop_time=[n/a] ; pid=4242 ; code=(null) ; status=0/0 }")


def idle_payload(**overrides):
    payload = {"version": 1, "audio": True, "clients": 0, "capturing": False,
               "in_flight": 0, "pending_turns": 0, "rendering": False,
               "mic_held": False, "frozen": False, "idle_seconds": 600.0}
    payload.update(overrides)
    return payload


class FakeClock:
    def __init__(self, now=10_000.0):
        self.now = now
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += max(0.0, seconds)


class FakeService:
    """A controllable stand-in for the unit, its memory and its HTTP host."""

    def __init__(self, clock, *, active="active", sub="running",
                 unit_file_state="enabled", exec_start=EXEC,
                 current=6 * GIB, peak=10 * GIB, pid=4242, uptime_s=3600.0,
                 health=True, stop_effective=True, start_effective=True,
                 stop_rc=0, start_rc=0, start_health=True):
        self.clock = clock
        self.active = active
        self.sub = sub
        self.unit_file_state = unit_file_state
        self.exec_start = exec_start
        self.current = current
        self.peak = peak
        self.pid = pid
        self.uptime_s = uptime_s
        self.health = health
        self.stop_effective = stop_effective
        self.start_effective = start_effective
        self.stop_rc = stop_rc
        self.start_rc = start_rc
        self.start_health = start_health
        self.idle = idle_payload()
        self.idle_error = None
        self.claim_error = None
        self.claim_refuse = False
        self.calls = []
        self.posts = []
        self.gets = []

    # -- systemd ---------------------------------------------------------
    def show_text(self):
        started_us = int((self.clock.now - self.uptime_s) * 1_000_000)
        lines = [
            f"ActiveState={self.active}",
            f"SubState={self.sub}",
            f"UnitFileState={self.unit_file_state}",
            f"MainPID={self.pid}",
            f"ExecStart={self.exec_start}",
            f"MemoryCurrent={self.current if self.current is not None else ''}",
            f"MemoryPeak={self.peak if self.peak is not None else ''}",
            f"ExecMainStartTimestampMonotonic={started_us}",
        ]
        return "\n".join(lines) + "\n"

    def runner(self, argv, timeout):
        call = tuple(argv)
        self.calls.append(call)
        action = call[2]
        if action == "show":
            return relief.CommandResult(0, self.show_text())
        if action == "stop":
            if self.stop_effective:
                self.active, self.sub, self.health = "inactive", "dead", False
            return relief.CommandResult(self.stop_rc)
        if action == "start":
            if self.start_effective:
                self.active, self.sub = "active", "running"
                self.health = self.start_health
            return relief.CommandResult(self.start_rc)
        return relief.CommandResult(3)

    # -- HTTP ------------------------------------------------------------
    def get(self, url, timeout):
        self.gets.append(url)
        if url.endswith(relief.IDLE_PATH):
            if self.idle_error is not None:
                raise relief.ReliefError(self.idle_error)
            return dict(self.idle)
        if url.endswith(relief.HEALTH_PATH):
            if not self.health:
                raise relief.ReliefError("URLError")
            return {"audio": True, "microphone": "browser opt-in only"}
        raise relief.ReliefError("HTTP 404")

    def post(self, url, payload, timeout):
        self.posts.append((url, dict(payload)))
        if url.endswith(relief.CLAIM_PATH):
            if self.claim_error is not None:
                raise relief.ReliefError(self.claim_error)
            if self.claim_refuse:
                return {"ok": False, "reason": "busy"}
            return {"ok": True, "claim": "claim-1", "expires_s": 120}
        if url.endswith(relief.RELEASE_PATH):
            return {"ok": True}
        raise relief.ReliefError("HTTP 404")

    # -- assertions ------------------------------------------------------
    def actions(self):
        return [call[2] for call in self.calls]


def preview(service, **kwargs):
    return relief.preview(runner=service.runner, http_get=service.get,
                          clock=service.clock, **kwargs)


def pause(service, **kwargs):
    return relief.pause(runner=service.runner, http_get=service.get,
                        http_post=service.post, clock=service.clock,
                        sleep=service.clock.sleep, now_wall=1_700_000_000.0,
                        **kwargs)


def restore(service, token, **kwargs):
    return relief.restore(token, runner=service.runner,
                          http_get=service.get, clock=service.clock,
                          sleep=service.clock.sleep, **kwargs)


def good_token(**overrides):
    token = {
        "version": relief.TOKEN_VERSION,
        "unit": relief.UNIT,
        "base_url": relief.BASE_URL,
        "paused_at": 1_700_000_000.0,
        "reclaim_mib": 6000,
        "restart_mib": relief.RESTART_MIB,
        "current_mib": 6144,
        "peak_mib": 10100,
        "exec_fingerprint": relief._fingerprint(EXEC),
        "unit_file_state": "enabled",
        "idle_api": relief.IDLE_API_VERSION,
        "claim": "claim-1",
    }
    token.update(overrides)
    return token


class Constants(unittest.TestCase):
    def test_only_the_loki_unit_and_loopback_port_are_eligible(self):
        self.assertEqual(relief.UNIT, "loki-web.service")
        self.assertEqual(relief.BASE_URL, "http://127.0.0.1:8791")
        self.assertGreaterEqual(relief.RESTART_MIB, 11264,
                                "11 GiB covers the measured 10.4 GiB peak")

    def test_a_foreign_unit_is_refused_without_reading_it(self):
        clock = FakeClock()
        service = FakeService(clock)
        result = relief.preview(unit="other.service", runner=service.runner,
                                http_get=service.get, clock=clock)
        self.assertFalse(result["eligible"])
        self.assertIn("only loki-web.service", result["reason"])
        self.assertEqual(service.calls, [])
        self.assertEqual(service.gets, [])

    def test_a_non_loopback_url_is_refused(self):
        clock = FakeClock()
        service = FakeService(clock)
        for url in ("http://10.0.0.5:8791", "https://127.0.0.1:8791",
                    "http://127.0.0.1:9999", "http://127.0.0.1:8791/api"):
            with self.subTest(url=url):
                result = relief.preview(base_url=url, runner=service.runner,
                                        http_get=service.get, clock=clock)
                self.assertFalse(result["eligible"])
                self.assertEqual(service.calls, [])


class IdleParsing(unittest.TestCase):
    def test_a_complete_payload_parses(self):
        idle = relief.parse_idle(idle_payload())
        self.assertEqual(idle["clients"], 0)
        self.assertFalse(idle["capturing"])
        self.assertEqual(relief.idle_blockers(idle), [])

    def test_extra_fields_are_ignored(self):
        idle = relief.parse_idle(idle_payload(future_field="ok"))
        self.assertIsNotNone(idle)

    def test_missing_wrong_or_version_mismatched_fields_are_unknown(self):
        cases = [
            None,
            [],
            idle_payload(version=2),
            idle_payload(version=True),
            idle_payload(version=1.0),
            {key: value for key, value in idle_payload().items()
             if key != "capturing"},
            idle_payload(audio="yes"),
            idle_payload(clients=-1),
            idle_payload(clients=True),
            idle_payload(in_flight=1.5),
            idle_payload(rendering=None),
            idle_payload(idle_seconds=-1),
            idle_payload(idle_seconds="600"),
            idle_payload(mic_held=1),
            idle_payload(frozen=None),
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                self.assertIsNone(relief.parse_idle(payload))

    def test_every_busy_signal_becomes_a_reason(self):
        cases = [
            ({"frozen": True}, "held"),
            ({"audio": False}, "audio backend"),
            ({"mic_held": True}, "microphone"),
            ({"capturing": True}, "capture"),
            ({"clients": 2}, "browser client"),
            ({"in_flight": 1}, "in flight"),
            ({"rendering": True}, "rendering"),
            ({"pending_turns": 3}, "pending turn"),
            ({"idle_seconds": 5.0}, "since last activity"),
        ]
        for overrides, phrase in cases:
            with self.subTest(overrides=overrides):
                reasons = relief.idle_blockers(
                    relief.parse_idle(idle_payload(**overrides)))
                self.assertTrue(any(phrase in reason for reason in reasons),
                                reasons)


class Preview(unittest.TestCase):
    def test_an_idle_backend_is_eligible_with_measured_memory(self):
        clock = FakeClock()
        service = FakeService(clock, current=6 * GIB, peak=10 * GIB)
        result = preview(service)
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["reason"], "idle")
        self.assertEqual(result["reclaim_mib"], 6144)
        self.assertEqual(result["restart_mib"], relief.RESTART_MIB)
        self.assertEqual(service.actions(), ["show"],
                         "preview must never stop or start anything")

    def test_preview_is_read_only(self):
        clock = FakeClock()
        service = FakeService(clock)
        preview(service)
        self.assertEqual(service.actions(), ["show"])
        self.assertEqual(service.posts, [])

    def test_a_missing_idle_api_fails_closed(self):
        clock = FakeClock()
        service = FakeService(clock)
        # The live unpatched host answers 400 for /api/idle.
        service.idle_error = "HTTP 400"
        result = preview(service)
        self.assertFalse(result["eligible"])
        self.assertIn("no trustworthy idle API", result["reason"])
        self.assertIn("patch", result["reason"])

    def test_an_unexpected_idle_reply_fails_closed(self):
        clock = FakeClock()
        service = FakeService(clock)
        service.idle = {"ok": True}
        result = preview(service)
        self.assertFalse(result["eligible"])
        self.assertIn("no trustworthy idle API", result["reason"])

    def test_each_busy_state_refuses(self):
        cases = [{"capturing": True}, {"clients": 1}, {"in_flight": 2},
                 {"rendering": True}, {"pending_turns": 1},
                 {"mic_held": True}, {"frozen": True},
                 {"idle_seconds": 10.0}]
        for overrides in cases:
            with self.subTest(overrides=overrides):
                clock = FakeClock()
                service = FakeService(clock)
                service.idle.update(overrides)
                result = preview(service)
                self.assertFalse(result["eligible"], result)
                self.assertNotEqual(result["reason"], "idle")

    def test_a_stopped_unit_is_not_eligible(self):
        clock = FakeClock()
        service = FakeService(clock, active="inactive", sub="dead")
        result = preview(service)
        self.assertFalse(result["eligible"])
        self.assertIn("not running", result["reason"])

    def test_a_recent_manual_restart_settles_first(self):
        clock = FakeClock()
        service = FakeService(clock, uptime_s=30)
        result = preview(service)
        self.assertFalse(result["eligible"])
        self.assertIn("settle", result["reason"])

    def test_a_repointed_start_command_is_a_manual_change(self):
        clock = FakeClock()
        service = FakeService(clock,
                              exec_start="{ path=/bin/bash ; argv[]=/bin/other ; }")
        result = preview(service)
        self.assertFalse(result["eligible"])
        self.assertIn("changed manually", result["reason"])

    def test_unknown_memory_or_start_time_fails_closed(self):
        clock = FakeClock()
        for kwargs in ({"current": None}, {"current": 0},
                       {"peak": "infinity"}):
            with self.subTest(kwargs=kwargs):
                service = FakeService(clock, **kwargs)
                result = preview(service)
                if kwargs.get("peak") == "infinity":
                    self.assertTrue(result["eligible"], result)
                    self.assertEqual(result["restart_mib"],
                                     relief.RESTART_MIB)
                else:
                    self.assertFalse(result["eligible"])
                    self.assertIn("memory", result["reason"])

    def test_an_unknown_unit_file_state_is_refused(self):
        clock = FakeClock()
        service = FakeService(clock, unit_file_state="masked")
        result = preview(service)
        self.assertFalse(result["eligible"])

    def test_a_higher_peak_raises_the_restart_budget(self):
        clock = FakeClock()
        service = FakeService(clock, current=12 * GIB,
                              peak=12 * GIB + 512 * MIB)
        result = preview(service)
        self.assertTrue(result["eligible"], result)
        self.assertGreater(result["restart_mib"], relief.RESTART_MIB)
        self.assertEqual(result["restart_mib"], 12 * 1024 + 512)


class Pause(unittest.TestCase):
    def test_pause_claims_then_uses_only_the_normal_stop_and_returns_json(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        self.assertIsNotNone(token)
        self.assertEqual(service.posts[0][0],
                         relief.BASE_URL + relief.CLAIM_PATH)
        self.assertEqual(service.actions(), ["show", "stop", "show"])
        for call in service.calls:
            joined = " ".join(call)
            self.assertNotIn("--force", joined)
            self.assertNotIn("--signal", joined)
            self.assertNotIn("kill", joined)
        json.dumps(token)  # the caller may persist this verbatim
        self.assertEqual(token["version"], relief.TOKEN_VERSION)
        self.assertEqual(token["unit"], relief.UNIT)
        self.assertGreaterEqual(token["restart_mib"], 11264)
        self.assertEqual(token["reclaim_mib"], 6144)
        self.assertEqual(token["exec_fingerprint"], relief._fingerprint(EXEC))

    def test_pause_refuses_a_busy_backend_without_claiming_or_stopping(self):
        clock = FakeClock()
        service = FakeService(clock)
        service.idle["capturing"] = True
        self.assertIsNone(pause(service))
        self.assertEqual(service.posts, [])
        self.assertEqual(service.actions(), ["show"])

    def test_pause_refuses_when_the_claim_races(self):
        clock = FakeClock()
        service = FakeService(clock)
        service.claim_refuse = True
        self.assertIsNone(pause(service))
        self.assertEqual(service.actions(), ["show"])
        self.assertEqual(len(service.posts), 1)

    def test_pause_refuses_when_the_claim_endpoint_is_missing(self):
        clock = FakeClock()
        service = FakeService(clock)
        service.claim_error = "HTTP 404"
        self.assertIsNone(pause(service))
        self.assertEqual(service.actions(), ["show"])

    def test_an_unconfirmed_stop_releases_the_claim_and_returns_none(self):
        clock = FakeClock()
        service = FakeService(clock, stop_effective=False, stop_rc=1)
        self.assertIsNone(pause(service))
        self.assertEqual(service.posts[-1][0],
                         relief.BASE_URL + relief.RELEASE_PATH)
        self.assertGreaterEqual(len(service.actions()), 3)

    def test_pause_never_accepts_a_claim_without_an_id(self):
        clock = FakeClock()
        service = FakeService(clock)

        def short_post(url, payload, timeout):
            service.posts.append((url, dict(payload)))
            return {"ok": True}

        self.assertIsNone(relief.pause(
            runner=service.runner, http_get=service.get,
            http_post=short_post, clock=clock, sleep=clock.sleep))
        self.assertEqual(service.actions(), ["show"])


class Restore(unittest.TestCase):
    def test_restore_starts_and_verifies_the_backend(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        self.assertTrue(restore(service, token))
        self.assertIn("start", service.actions())

    def test_restore_accepts_an_owner_started_backend_without_starting_twice(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        service.active, service.sub, service.health = "active", "running", True
        before = len([call for call in service.calls if call[2] == "start"])
        self.assertTrue(restore(service, token))
        after = len([call for call in service.calls if call[2] == "start"])
        self.assertEqual(before, after)

    def test_restore_times_out_when_the_audio_stack_never_loads(self):
        clock = FakeClock()
        service = FakeService(clock, health=False, start_health=False)
        token = pause(service)
        self.assertFalse(restore(service, token))
        self.assertTrue(clock.sleeps, "the wait is bounded and uses the clock")

    def test_restore_ignores_the_volatile_systemd_exec_start_tail(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        service.exec_start = EXEC.replace("pid=4242", "pid=9999").replace(
            "start_time=[Sun 2026-12-13 10:53:44 +00]",
            "start_time=[Sun 2026-12-13 11:01:00 +00]")
        self.assertTrue(restore(service, token))

    def test_restore_fails_fast_when_start_is_refused(self):
        clock = FakeClock()
        service = FakeService(clock, start_rc=1, start_effective=False)
        token = pause(service)
        self.assertFalse(restore(service, token))
        self.assertEqual(clock.sleeps, [], "no pointless readiness wait")

    def test_restore_refuses_a_changed_start_command(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        service.exec_start = "{ path=/bin/bash ; argv[]=/bin/other ; }"
        self.assertFalse(restore(service, token))
        self.assertNotIn("start", service.actions())

    def test_restore_refuses_a_changed_unit_file_state(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        service.unit_file_state = "disabled"
        self.assertFalse(restore(service, token))
        self.assertNotIn("start", service.actions())

    def test_restore_refuses_without_the_reserved_ram(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        self.assertFalse(restore(service, token,
                                 available_mib=token["restart_mib"] - 1))
        self.assertNotIn("start", service.actions())

    def test_restore_rejects_malformed_or_underbudgeted_tokens(self):
        clock = FakeClock()
        service = FakeService(clock)
        cases = [
            None,
            {},
            good_token(version=2),
            good_token(version=True),
            good_token(version=1.0),
            good_token(unit="other.service"),
            good_token(base_url="http://10.0.0.5:8791"),
            good_token(restart_mib=relief.RESTART_MIB - 1),
            good_token(restart_mib=None),
            good_token(exec_fingerprint="short"),
            good_token(exec_fingerprint="A" * 64),
            good_token(unit_file_state="weird"),
            good_token(unit_file_state=[]),
            good_token(idle_api=2),
            good_token(paused_at="yesterday"),
            good_token(reclaim_mib=-1),
        ]
        for token in cases:
            with self.subTest(token=token):
                self.assertFalse(restore(service, token))
        self.assertEqual(service.actions(), [])

    def test_restore_refuses_a_foreign_unit_argument(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = good_token()
        self.assertFalse(relief.restore(token, unit="other.service",
                                        runner=service.runner,
                                        http_get=service.get, clock=clock,
                                        sleep=clock.sleep))
        self.assertEqual(service.actions(), [])

    def test_a_paused_token_round_trips_through_json(self):
        clock = FakeClock()
        service = FakeService(clock)
        token = pause(service)
        persisted = json.loads(json.dumps(token))
        service.active, service.sub, service.health = "inactive", "dead", False
        self.assertTrue(restore(service, persisted))


if __name__ == "__main__":
    unittest.main()

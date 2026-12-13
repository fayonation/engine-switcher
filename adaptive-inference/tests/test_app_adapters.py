"""Fixture-only tests for the Hex and Sunshine adapters.

No command is executed: every runner is a fake, every clock is fake, and every
`/proc/net/tcp*` file is a temporary fixture. No real app, service, network or
home state is touched.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app_adapters as adapters
import app_lifecycle as life

HEX_BIN = "/home/test/.local/bin/hex"
HEX_SHOW = f"ExecStart={{ path={HEX_BIN} ; argv[]={HEX_BIN} service ; ignore_errors=no ; }}"
SUN_SHOW = ("ExecStart={ path=/usr/bin/sunshine ; argv[]=/usr/bin/sunshine ; "
            "ignore_errors=no ; }")
HEADER = ("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when "
          "retrnsmt   uid  timeout inode\n")


class FakeRunner:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, argv, timeout):
        key = tuple(argv)
        self.calls.append((key, timeout))
        value = self.responses.get(key)
        if value is None:
            return adapters.CommandResult(1)
        if isinstance(value, list):
            return value.pop(0) if len(value) > 1 else value[0]
        return value

    def args(self):
        return [part for call, _ in self.calls for part in call]

    def keys(self):
        return [call for call, _ in self.calls]


class FakeClock:
    def __init__(self):
        self.time = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.time

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.time += seconds


def hex_payload(capture=None, meeting=None, model=None, **top):
    payload = {
        "version": 6, "pid": 4242, "status": "status",
        "capture": {"state": "idle", "recording": None, "pending_jobs": 0},
        "meeting": {"id": None, "title": None, "elapsed_seconds": None},
        "model": {"installed": True, "preparing": None},
        "listener": {"running": True},
        "window": {"open": False},
    }
    payload["capture"].update(capture or {})
    payload["meeting"].update(meeting or {})
    payload["model"].update(model or {})
    payload.update(top)
    return payload


def hex_adapter(responses, clock=None):
    return adapters.HexAdapter(hex_bin=HEX_BIN, runner=FakeRunner(responses),
                               clock=(clock or FakeClock()).monotonic,
                               sleep=(clock or FakeClock()).sleep)


def sunshine_runner(active="active", show=SUN_SHOW, stop=0, start=0):
    return FakeRunner({
        ("/usr/bin/systemctl", "--user", "show", adapters.SUNSHINE_UNIT,
         "-p", "ExecStart"): adapters.CommandResult(0, show),
        ("/usr/bin/systemctl", "--user", "is-active", adapters.SUNSHINE_UNIT):
            adapters.CommandResult(0 if active == "active" else 3, active + "\n"),
        ("/usr/bin/systemctl", "--user", "stop", adapters.SUNSHINE_UNIT):
            adapters.CommandResult(stop),
        ("/usr/bin/systemctl", "--user", "start", adapters.SUNSHINE_UNIT):
            adapters.CommandResult(start),
    })


class ProcFixture:
    def __init__(self, root, tcp="", tcp6=""):
        self.root = Path(root)
        (self.root / "net").mkdir(parents=True, exist_ok=True)
        (self.root / "net" / "tcp").write_text(HEADER + tcp)
        (self.root / "net" / "tcp6").write_text(HEADER + tcp6)


def established(local_port, remote_ip="0A000002", remote_port="D431"):
    return (f"   1: 0100007F:{local_port:04X} {remote_ip}:{remote_port} 01 "
            "00000000:00000000 00:00000000 00000000 1000 0 1 1\n")


def listening(port):
    return (f"   2: 00000000:{port:04X} 00000000:0000 0A "
            "00000000:00000000 00:00000000 00000000 1000 0 1 1\n")


class HexParsing(unittest.TestCase):
    def test_idle_status_maps_to_an_idle_probe(self):
        probe = adapters.parse_hex_status(hex_payload())
        self.assertEqual(probe, {"running": True, "busy": False, "sessions": 0,
                                 "unknown": False, "pid": 4242})

    def test_capture_activity_is_busy(self):
        for capture in ({"state": "recording"}, {"recording": {}},
                        {"pending_jobs": 1}, {"state": "processing"}):
            with self.subTest(capture=capture):
                probe = adapters.parse_hex_status(hex_payload(capture=capture))
                self.assertTrue(probe["busy"])
                self.assertGreaterEqual(probe["sessions"], 1)

    def test_meeting_and_model_preparation_are_busy(self):
        for kwargs in ({"meeting": {"id": "m1"}},
                       {"meeting": {"title": "private"}},
                       {"meeting": {"elapsed_seconds": 3}},
                       {"model": {"preparing": "model-x"}}):
            with self.subTest(kwargs=kwargs):
                probe = adapters.parse_hex_status(hex_payload(**kwargs))
                self.assertTrue(probe["busy"])

    def test_invalid_or_incomplete_reply_is_unknown(self):
        broken_model = hex_payload()
        broken_model["model"] = None
        cases = [
            hex_payload(version=5),
            hex_payload(pid=0),
            hex_payload(pid=True),
            hex_payload(capture={"state": None}),
            hex_payload(capture={"pending_jobs": -1}),
            broken_model,
            {"version": 6},
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                self.assertIsNone(adapters.parse_hex_status(payload))

    def test_probe_never_returns_status_text(self):
        clock = FakeClock()
        runner = FakeRunner({
            (HEX_BIN, "status", "--json"): adapters.CommandResult(0, json.dumps(
                hex_payload(meeting={"id": "m1", "title": "SECRET BOARD MEETING",
                                     "elapsed_seconds": 12}))),
            ("/usr/bin/systemctl", "--user", "show", adapters.HEX_UNIT,
             "-p", "ExecStart"): adapters.CommandResult(0, HEX_SHOW),
        })
        probe = adapters.HexAdapter(hex_bin=HEX_BIN, runner=runner,
                                    clock=clock.monotonic, sleep=clock.sleep).probe()
        self.assertTrue(probe["busy"])
        self.assertNotIn("SECRET", json.dumps(probe))
        self.assertEqual(set(probe), {"running", "busy", "sessions", "unknown"})


class HexProbeAndRelease(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.show = ("/usr/bin/systemctl", "--user", "show", adapters.HEX_UNIT,
                     "-p", "ExecStart")
        self.status = (HEX_BIN, "status", "--json")
        self.quit = (HEX_BIN, "quit", "--json")
        self.start = ("/usr/bin/systemctl", "--user", "start", adapters.HEX_UNIT)
        self.active = ("/usr/bin/systemctl", "--user", "is-active",
                       adapters.HEX_UNIT)

    def adapter(self, responses):
        return adapters.HexAdapter(hex_bin=HEX_BIN, runner=FakeRunner(responses),
                                   clock=self.clock.monotonic,
                                   sleep=self.clock.sleep)

    def test_not_running_and_unreadable_are_distinct(self):
        not_running = self.adapter({self.status: adapters.CommandResult(3)})
        self.assertEqual(not_running.probe(), {"running": False, "busy": False,
                                               "sessions": 0, "unknown": False})
        broken = self.adapter({self.status: adapters.CommandResult(0, "not-json")})
        self.assertTrue(broken.probe()["unknown"])

    def test_unit_identity_mismatch_is_unknown(self):
        adapter = self.adapter({
            self.show: adapters.CommandResult(0, "ExecStart={ path=/other ; }"),
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
        })
        self.assertTrue(adapter.probe()["unknown"])

    def test_prepare_quits_only_an_idle_app(self):
        adapter = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
            self.quit: adapters.CommandResult(0),
        })
        self.assertEqual(adapter.prepare_release("hex"), "hex-quit:4242:6")
        self.assertIn(self.quit, adapter.runner.keys())
        self.assertNotIn("--force", adapter.runner.args())

    def test_prepare_refuses_busy_app_without_quitting(self):
        adapter = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.status: adapters.CommandResult(0, json.dumps(
                hex_payload(meeting={"id": "m1"}))),
        })
        self.assertEqual(adapter.prepare_release("hex"), "")
        self.assertNotIn(self.quit, adapter.runner.keys())

    def test_prepare_respects_hex_refusal_and_unit_mismatch(self):
        refused = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
            self.quit: adapters.CommandResult(1),
        })
        self.assertEqual(refused.prepare_release("hex"), "")
        mismatch = self.adapter({
            self.show: adapters.CommandResult(0, "path=/other"),
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
            self.quit: adapters.CommandResult(0),
        })
        self.assertEqual(mismatch.prepare_release("hex"), "")
        self.assertNotIn(self.quit, mismatch.runner.keys())

    def test_confirm_waits_for_exit_and_unit_stop(self):
        adapter = self.adapter({
            self.status: [adapters.CommandResult(0, json.dumps(hex_payload())),
                          adapters.CommandResult(3)],
            self.active: [adapters.CommandResult(0, "deactivating\n"),
                          adapters.CommandResult(3, "inactive\n")],
        })
        self.assertTrue(adapter.confirm_release("hex", "hex-quit:4242:6"))
        self.assertTrue(self.clock.sleeps)

    def test_confirm_rejects_bad_token_and_timeout(self):
        quiet = self.adapter({})
        self.assertFalse(quiet.confirm_release("hex", "wrong"))
        self.assertEqual(quiet.runner.calls, [])
        stuck = self.adapter({
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
            self.active: adapters.CommandResult(0, "active\n"),
        })
        self.assertFalse(stuck.confirm_release("hex", "hex-quit:4242:6"))

    def test_restore_uses_the_managed_unit_and_waits_for_answers(self):
        adapter = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.start: adapters.CommandResult(0),
            self.status: adapters.CommandResult(0, json.dumps(hex_payload())),
        })
        self.assertTrue(adapter.restore("hex"))
        self.assertIn(self.start, adapter.runner.keys())
        self.assertNotIn((HEX_BIN, "start"), adapter.runner.keys())

    def test_restore_fails_on_unit_start_failure_or_no_answer(self):
        failed = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.start: adapters.CommandResult(1),
        })
        self.assertFalse(failed.restore("hex"))
        silent = self.adapter({
            self.show: adapters.CommandResult(0, HEX_SHOW),
            self.start: adapters.CommandResult(0),
            self.status: adapters.CommandResult(3),
        })
        self.assertFalse(silent.restore("hex"))


class SunshineParsing(unittest.TestCase):
    def test_established_moonlight_clients_are_deduplicated(self):
        text = (HEADER
                + established(0xBB75)
                + established(0xBB70, remote_port="D432")
                + established(0xBB75, remote_ip="0A000003")
                + established(0x1F90)  # unrelated port
                + "   3: 0100007F:BB75 0A000004:D433 02 0 0 0 0 0 0 0\n")
        self.assertEqual(adapters.parse_established_sessions(text),
                         {"0A000002", "0A000003"})

    def test_listening_ports_only(self):
        text = HEADER + listening(47990) + listening(8080)
        self.assertEqual(adapters.parse_listening_ports(text), {47990, 8080})

    def test_missing_proc_is_unknown(self):
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = Path(directory) / "empty"
            root.mkdir()
            self.assertIsNone(adapters.count_sunshine_sessions(root))
            self.assertFalse(adapters.sunshine_listening(root))


class SunshineProbe(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.tmp.cleanup)

    def adapter(self, runner, tcp=""):
        proc = ProcFixture(Path(self.tmp.name) / "proc", tcp=tcp)
        return adapters.SunshineAdapter(runner=runner, proc_root=proc.root,
                                        clock=FakeClock().monotonic,
                                        sleep=FakeClock().sleep)

    def test_active_without_stream_is_idle(self):
        probe = self.adapter(sunshine_runner()).probe()
        self.assertEqual(probe, {"running": True, "busy": False,
                                 "sessions": 0, "unknown": False})

    def test_active_stream_is_busy(self):
        probe = self.adapter(sunshine_runner(), established(0xBB75)).probe()
        self.assertTrue(probe["busy"])
        self.assertEqual(probe["sessions"], 1)

    def test_inactive_is_not_running_and_unreadable_proc_is_unknown(self):
        self.assertFalse(self.adapter(sunshine_runner("inactive")).probe()["running"])
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = Path(directory) / "empty"
            root.mkdir()
            probe = adapters.SunshineAdapter(
                runner=sunshine_runner(), proc_root=root,
                clock=FakeClock().monotonic, sleep=FakeClock().sleep).probe()
        self.assertTrue(probe["unknown"])
        self.assertTrue(probe["busy"])

    def test_unknown_unit_state_fails_closed(self):
        runner = FakeRunner({
            ("/usr/bin/systemctl", "--user", "is-active",
             adapters.SUNSHINE_UNIT): adapters.CommandResult(0, "weird\n")})
        probe = self.adapter(runner).probe()
        self.assertTrue(probe["unknown"])
        self.assertTrue(probe["busy"])


class SunshineRelease(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(self.tmp.cleanup)
        self.clock = FakeClock()
        self.stop = ("/usr/bin/systemctl", "--user", "stop",
                     adapters.SUNSHINE_UNIT)
        self.start = ("/usr/bin/systemctl", "--user", "start",
                      adapters.SUNSHINE_UNIT)
        self.active = ("/usr/bin/systemctl", "--user", "is-active",
                       adapters.SUNSHINE_UNIT)
        self.show = ("/usr/bin/systemctl", "--user", "show",
                     adapters.SUNSHINE_UNIT, "-p", "ExecStart")

    def adapter(self, runner, tcp=""):
        proc = ProcFixture(Path(self.tmp.name) / "proc", tcp=tcp)
        return adapters.SunshineAdapter(runner=runner, proc_root=proc.root,
                                        clock=self.clock.monotonic,
                                        sleep=self.clock.sleep)

    def test_prepare_refuses_a_live_stream_without_stopping(self):
        runner = sunshine_runner()
        adapter = self.adapter(runner, established(0xBB75))
        self.assertEqual(adapter.prepare_release("sunshine"), "")
        self.assertNotIn(self.stop, runner.keys())

    def test_prepare_refuses_wrong_unit(self):
        runner = sunshine_runner(show="path=/other")
        adapter = self.adapter(runner)
        self.assertEqual(adapter.prepare_release("sunshine"), "")
        self.assertNotIn(self.stop, runner.keys())

    def test_prepare_allows_an_idle_app(self):
        runner = sunshine_runner()
        self.assertEqual(self.adapter(runner).prepare_release("sunshine"),
                         "sunshine-stop")

    def test_confirm_rechecks_sessions_right_before_stopping(self):
        runner = sunshine_runner()
        adapter = self.adapter(runner, established(0xBB75))
        self.assertFalse(adapter.confirm_release("sunshine", "sunshine-stop"))
        self.assertNotIn(self.stop, runner.keys())

    def test_confirm_stops_only_after_a_clean_recheck(self):
        runner = sunshine_runner()
        runner.responses[self.active] = [
            adapters.CommandResult(0, "active\n"),
            adapters.CommandResult(3, "inactive\n")]
        adapter = self.adapter(runner)
        self.assertTrue(adapter.confirm_release("sunshine", "sunshine-stop"))
        self.assertIn(self.stop, runner.keys())
        self.assertNotIn("--force", runner.args())
        self.assertNotIn("kill", runner.args())

    def test_confirm_fails_when_stop_fails_or_proc_unreadable(self):
        failed = sunshine_runner(stop=1)
        self.assertFalse(self.adapter(failed).confirm_release(
            "sunshine", "sunshine-stop"))
        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as directory:
            root = Path(directory) / "empty"
            root.mkdir()
            runner = sunshine_runner()
            adapter = adapters.SunshineAdapter(
                runner=runner, proc_root=root,
                clock=self.clock.monotonic, sleep=self.clock.sleep)
            self.assertFalse(adapter.confirm_release("sunshine", "sunshine-stop"))
            self.assertNotIn(self.stop, runner.keys())

    def test_restore_waits_for_the_unit_and_a_listening_port(self):
        runner = sunshine_runner()
        adapter = self.adapter(runner, listening(47990))
        self.assertTrue(adapter.restore("sunshine"))
        self.assertIn(self.start, runner.keys())

    def test_restore_fails_without_readiness_or_start(self):
        runner = sunshine_runner()
        self.assertFalse(self.adapter(runner).restore("sunshine"))
        failed = sunshine_runner(start=1)
        self.assertFalse(self.adapter(failed, listening(47990)).restore("sunshine"))


class ContractAndSafety(unittest.TestCase):
    def test_both_adapters_satisfy_the_lifecycle_contract(self):
        self.assertIsNone(life.adapter_problem(adapters.HexAdapter(
            hex_bin=HEX_BIN, runner=FakeRunner({}), clock=FakeClock().monotonic,
            sleep=FakeClock().sleep)))
        self.assertIsNone(life.adapter_problem(adapters.SunshineAdapter(
            runner=FakeRunner({}), clock=FakeClock().monotonic,
            sleep=FakeClock().sleep)))

    def test_source_has_no_force_shell_or_network_path(self):
        source = Path(adapters.__file__).read_text()
        for token in ("shell=True", "--force", "import socket", "import urllib",
                      "import requests", "from http"):
            self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()

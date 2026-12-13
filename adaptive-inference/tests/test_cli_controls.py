#!/usr/bin/env python3
"""Deterministic tests for the CLI gate controls (T12/T13/T04).

Loads the checkout CLI as a module and patches every outside boundary: no
systemd, nvidia-smi, HTTP server, GPU state or model is touched. Run through
the isolated runner:

    scripts/test-isolated.py test_cli_controls
"""
from __future__ import annotations

import contextlib
import importlib.machinery
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from _isolation import ensure_isolated

CLI = ensure_isolated().cli

_loader = importlib.machinery.SourceFileLoader("local_model_controls_under_test", str(CLI))
_spec = importlib.util.spec_from_loader(_loader.name, _loader)
cli = importlib.util.module_from_spec(_spec)
_loader.exec_module(cli)


def capture(fn, *args, **kwargs):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = fn(*args, **kwargs)
    return code, out.getvalue()


def model(model_id, vram=10000, ram=20000, enabled=True, qualified=True):
    row = {"id": model_id, "unit": f"local-model@{model_id}.service",
           "port": 18080, "engine": "llama.cpp", "vram_mib": vram,
           "ram_mib": ram, "enabled": enabled}
    if qualified:
        row["validation"] = {"status": "pass"}
    return row


def registry():
    rows = [model("brain-core", 10000, 20000),
            model("liquid", 2800, 21000),
            model("brain-solo", 13000, 24000),
            model("inkling", 14000, 25000)]
    return {row["id"]: row for row in rows}


def teams_document():
    return {
        "version": 1,
        "teams": {
            "development-coresident": {
                "mode": "co-resident", "brain": "brain-core", "pool": "liquid",
                "phases": ["brain", "pool"],
                "members": [{"role": "brain", "model": "brain-core"},
                            {"role": "pool", "model": "liquid"}],
                "state": "ready",
            },
            "development-fast-coresident": {
                "mode": "co-resident", "brain": "brain-solo", "pool": "liquid",
                "phases": ["brain", "pool"],
                "members": [{"role": "brain", "model": "brain-solo"},
                            {"role": "pool", "model": "liquid"}],
                "state": "ready",
            },
            "development": {
                "brain": "brain-solo", "pool": "inkling",
                "phases": ["brain", "pool", "brain"], "state": "ready",
            },
        },
        "pools": {
            "liquid": {"model": "liquid", "slots_target": 3, "slots_configured": 3},
            "inkling": {"model": "inkling", "slots_target": 3, "slots_configured": 3},
        },
    }


LIVE_STATUS = {"reachable": True, "paused": False, "reason": None,
               "active_slots": 1, "max_slots": 3, "effective_max_slots": 2,
               "floor_cap": 2, "floor_violations": 0, "queue": 0,
               "generation": 7}


class AdmitTransportTests(unittest.TestCase):
    def test_direct_call_sends_bearer_and_short_timeout(self):
        response = MagicMock()
        response.status = 200
        response.read.return_value = b'{"ok":true,"paused":false}'
        opener = MagicMock()
        opener.open.return_value.__enter__.return_value = response
        with patch.object(cli, "OPENER", opener), \
             patch.object(cli, "admit_token", return_value="secret-token"), \
             patch.object(cli, "ADMIT_CONTROL", "http://127.0.0.1:18091"):
            status, payload = cli.admit_control("GET", "/status")
        self.assertEqual((status, payload["ok"]), (200, True))
        request = opener.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:18091/status")
        self.assertEqual(request.get_header("Authorization"), "Bearer secret-token")
        self.assertEqual(opener.open.call_args.kwargs["timeout"], 3.0)

    def test_status_reachable_and_unknown_fields(self):
        payload = {"ok": True, "paused": True, "reason": "operator",
                   "active_slots": 2, "max_slots": 4, "effective_max_slots": 3,
                   "floor_cap": 2, "floor_violations": 1, "queue": 5,
                   "generation": 9}
        with patch.object(cli, "admit_control", return_value=(200, payload)):
            status = cli.admission_status()
        self.assertTrue(status["reachable"])
        self.assertTrue(status["paused"])
        self.assertEqual((status["active_slots"], status["queue"]), (2, 5))
        self.assertEqual(status["floor_violations"], 1)
        partial = dict(payload)
        del partial["queue"]
        del partial["paused"]
        with patch.object(cli, "admit_control", return_value=(200, partial)):
            status = cli.admission_status()
        self.assertTrue(status["reachable"])
        self.assertIsNone(status["queue"])
        self.assertIsNone(status["paused"])

    def test_status_unreachable_never_fabricates_zero(self):
        for answer in [(0, {"error": "control unreachable: refused"}),
                       (404, {"error": "not found"}), (200, {"ok": False})]:
            with patch.object(cli, "admit_control", return_value=answer):
                status = cli.admission_status()
            self.assertFalse(status["reachable"])
            for key in ("paused", "active_slots", "max_slots", "queue",
                        "floor_cap", "floor_violations"):
                self.assertIsNone(status[key], key)
            self.assertTrue(status["reason"])

    def test_pause_and_resume_post_bodies(self):
        calls = []

        def fake(method, path, body=None, timeout=None):
            calls.append((method, path, body))
            return 200, {"ok": True, "paused": path != "/resume"}

        with patch.object(cli, "admit_control", side_effect=fake):
            paused = cli.admission_pause("safe-disable")
            resumed = cli.admission_resume()
        self.assertEqual(calls[0], ("POST", "/pause", {"reason": "safe-disable"}))
        self.assertEqual(calls[1], ("POST", "/resume", {}))
        self.assertTrue(paused["ok"] and paused["paused"])
        self.assertTrue(resumed["ok"] and not resumed["paused"])

    def test_capacity_admission_is_live_and_unknown(self):
        with patch.object(cli, "admission_status", return_value=LIVE_STATUS):
            gate = cli.capacity_admission()
        self.assertEqual(gate, {"gate": "running", "max_slots": 3,
                                "active_slots": 1, "queued": 0, "floor_cap": 2,
                                "floor_violations": 0, "reason": None})
        with patch.object(cli, "admission_status",
                          return_value=dict(LIVE_STATUS, paused=True)):
            self.assertEqual(cli.capacity_admission()["gate"], "paused")
        dead = {"reachable": False, "reason": "control unreachable: refused"}
        with patch.object(cli, "admission_status", return_value=dead):
            self.assertEqual(cli.capacity_admission(),
                             {"gate": "unknown", "reason": "control unreachable"})

    def test_capacity_json_payload_stays_stable(self):
        regged = registry()
        values = {
            "gpu_memory": lambda: {"total_mib": 16303, "used_mib": 100,
                                   "free_mib": 16203, "source": "nvidia-smi"},
            "ram_memory": lambda: {"total_mib": 60000, "available_mib": 50000,
                                   "source": "/proc/meminfo"},
            "status_units": lambda r: {},
            "read_port_state": lambda mid: None,
            "foreign_gpu_holders": lambda r: [],
            "health_ok": lambda port: False,
            "port_open": lambda port: False,
            "admission_status": lambda: LIVE_STATUS,
        }
        with patch.multiple(cli, **values):
            code, text = capture(cli.cmd_capacity, regged, json_mode=True)
        data = json.loads(text)
        self.assertEqual(code, 0)
        self.assertEqual(data["schema"], 1)
        for key in ("gpu", "ram", "residents", "external_gpu", "reservations",
                    "gateway", "reasons", "team", "phase"):
            self.assertIn(key, data)
        self.assertEqual(data["admission"]["gate"], "running")


class AdmissionCommandTests(unittest.TestCase):
    def test_status_json_and_human_line(self):
        with patch.object(cli, "admission_status",
                          return_value=dict(LIVE_STATUS, paused=True, reason="held")):
            code, text = capture(cli.cmd_admission, ["status", "--json"], False, False)
            self.assertEqual(code, 0)
            self.assertTrue(json.loads(text)["paused"])
            code, text = capture(cli.cmd_admission, ["status"], False, False)
        self.assertEqual(code, 0)
        self.assertIn("admission: paused", text)
        self.assertIn("slots 1/2", text)
        self.assertIn("queue 0", text)

    def test_pause_requires_yes_and_dry_run_makes_no_call(self):
        with patch.object(cli, "admit_control",
                          side_effect=AssertionError("no control call")):
            code, text = capture(cli.cmd_admission, ["pause"], False, False)
            self.assertEqual(code, 1)
            self.assertIn("--yes", text)
            code, text = capture(cli.cmd_admission, ["pause", "--reason", "x"],
                                 False, True)
            self.assertEqual(code, 0)
        self.assertIn("would pause", text)
        self.assertIn("admission resume --yes", text)

    def test_pause_and_resume_with_yes(self):
        with patch.object(cli, "admission_pause",
                          return_value={"ok": True, "action": "pause"}) as pause:
            code, text = capture(cli.cmd_admission,
                                 ["pause", "--reason", "maintenance"], True, False)
        self.assertEqual(code, 0)
        self.assertEqual(pause.call_args.args, ("maintenance",))
        self.assertEqual(json.loads(text)["action"], "pause")
        with patch.object(cli, "admission_resume",
                          return_value={"ok": False, "action": "resume",
                                        "error": "refused"}) as resume:
            code, text = capture(cli.cmd_admission, ["resume"], True, False)
        self.assertEqual(code, 1)
        resume.assert_called_once_with()
        self.assertEqual(json.loads(text)["error"], "refused")


class ExternalDetectionTests(unittest.TestCase):
    def test_units_processes_and_measurement(self):
        units = {"hex": {"unit": "hex.service"},
                 "haru-voice": {"unit": "haru-voice.service"}}

        def unit_fields(name, unit):
            if name == "hex":
                return {"name": name, "unit": unit, "active": True, "pid": 100}
            return None

        with tempfile.TemporaryDirectory(dir="/tmp/opencode") as tmp:
            root = Path(tmp)
            for pid, cmdline in (
                    (4321, b"/opt/venvs/comfyui/bin/python\0main.py\0"),
                    (4322, b"find\0/opt/apps/com.usebottles.bottles\0"),
                    (4323, b"/usr/bin/maestro\0")):
                entry = root / str(pid)
                entry.mkdir()
                (entry / "comm").write_text("python" if pid == 4321 else "app")
                (entry / "cmdline").write_bytes(cmdline)
            with patch.object(cli, "EXTERNAL_UNITS", units), \
                 patch.object(cli, "external_unit_fields", side_effect=unit_fields), \
                 patch.object(cli, "external_vram_by_pid", return_value={100: 512, 4321: 260}), \
                 patch.object(cli, "freevram_guard", return_value="meeting-active"), \
                 patch.object(cli, "PROC_DIR", root):
                holders = cli.external_holders()
        by_name = {row["name"]: row for row in holders}
        self.assertEqual(set(by_name), {"hex", "comfyui", "maestro"})
        self.assertEqual(by_name["hex"]["pid"], 100)
        self.assertEqual(by_name["hex"]["vram_mib"], 512)
        self.assertTrue(by_name["hex"]["stoppable"])
        self.assertEqual(by_name["hex"]["guard"], "meeting-active")
        self.assertEqual(by_name["hex"]["source"], "systemd")
        self.assertEqual(by_name["comfyui"]["vram_mib"], 260)
        self.assertFalse(by_name["comfyui"]["stoppable"])
        self.assertEqual(by_name["maestro"]["vram_mib"], None)
        self.assertEqual(by_name["maestro"]["source"], "proc-cmdline")

    def test_external_list_json_shape_and_nonjson(self):
        rows = [{"name": "hex", "pid": 100, "vram_mib": None,
                 "unit": "hex.service", "stoppable": True, "guard": None,
                 "source": "systemd"}]
        with patch.object(cli, "external_holders", return_value=rows):
            code, text = capture(cli.cmd_external, ["list", "--json"])
            self.assertEqual(code, 0)
            data = json.loads(text)
            self.assertEqual(set(data), {"holders"})
            self.assertEqual(set(data["holders"][0]),
                             {"name", "pid", "vram_mib", "unit", "stoppable",
                              "guard", "source"})
            code, text = capture(cli.cmd_external, ["list"])
        self.assertEqual(code, 0)
        self.assertIn("hex", text)
        self.assertIn("unknown", text)


class PreflightTests(unittest.TestCase):
    def invoke(self, team_id="development-coresident", phase=None,
               state=None, resident=None, gate=None, regged=None):
        gate = gate if gate is not None else LIVE_STATUS
        with patch.object(cli, "load_teams", return_value=teams_document()), \
             patch.object(cli, "read_team_state", return_value=state or {}), \
             patch.object(cli, "active_resident_ids",
                          return_value=resident or []), \
             patch.object(cli, "admission_status", return_value=gate), \
             patch.object(cli, "status_units", side_effect=lambda r: {
                 m["unit"]: {"ActiveState": "inactive"} for m in r.values()}), \
             patch.object(cli, "unit_active", return_value=False), \
             patch.object(cli, "visual_block", return_value=None), \
             patch.object(cli, "vram_free_mib", return_value=20000), \
             patch.object(cli, "ram_available_mib", return_value=100000), \
             patch.object(cli, "observed_reclaimable_mib", return_value=0), \
             patch.object(cli, "observed_reclaimable_ram_mib", return_value=0):
            code, text = capture(cli.cmd_team_preflight,
                                 registry() if regged is None else regged,
                                 team_id, phase, True)
        return code, json.loads(text)

    def test_coresident_plan_estimates_and_unload(self):
        code, data = self.invoke(resident=["brain-solo"])
        self.assertEqual(code, 0)
        self.assertEqual(data["team"], "development-coresident")
        self.assertEqual(data["shape"], "co-resident")
        self.assertEqual(data["unload"], ["brain-solo"])
        self.assertEqual(data["load"], ["brain-core", "liquid"])
        self.assertEqual(data["vram_estimate_mib"], 12800)
        self.assertEqual(data["ram_estimate_mib"], 41000)
        self.assertEqual(data["time_estimate_s"],
                         30 + 60 + 100 + 60 + 28)
        self.assertEqual(data["queue_impact"],
                         {"active_slots": 1, "queue": 0, "paused": False})
        self.assertEqual(data["blockers"], [])

    def test_phase_default_brain_and_recorded_next_phase(self):
        code, data = self.invoke("development")
        self.assertEqual(code, 0)
        self.assertEqual(data["shape"], "phase")
        self.assertEqual(data["load"], ["brain-solo"])
        code, data = self.invoke("development", state={"team": "development",
                                                        "phase": "brain", "step": 0})
        self.assertEqual(data["load"], ["inkling"])
        code, data = self.invoke("development", phase="brain",
                                 state={"team": "development", "phase": "brain",
                                        "step": 0})
        self.assertEqual(data["load"], ["brain-solo"])

    def test_warnings_for_resident_and_shared_pool(self):
        code, data = self.invoke(resident=["liquid"],
                                 state={"team": "development-fast-coresident",
                                        "phase": "co-resident"})
        self.assertEqual(code, 0)
        self.assertTrue(any("already resident" in w for w in data["warnings"]))
        self.assertTrue(any("shared pool liquid in use by team "
                            "development-fast-coresident" in w
                            for w in data["warnings"]))

    def test_blockers_for_missing_model_paused_and_dead_gate(self):
        code, data = self.invoke(regged={})
        self.assertTrue(any("not registered" in b for b in data["blockers"]))
        code, data = self.invoke(gate=dict(LIVE_STATUS, paused=True, reason="held"))
        self.assertTrue(any("paused" in b for b in data["blockers"]))
        self.assertTrue(data["queue_impact"]["paused"])
        code, data = self.invoke(gate={"reachable": False, "reason": "dead"})
        self.assertTrue(any("unreachable" in b for b in data["blockers"]))
        self.assertIsNone(data["queue_impact"]["queue"])

    def test_team_dispatch_accepts_preflight_json(self):
        with patch.object(cli, "cmd_team_preflight", return_value=0) as preflight:
            code = cli.cmd_team({}, ["preflight", "development", "--json"],
                                False, False)
        self.assertEqual(code, 0)
        self.assertEqual(preflight.call_args.args[1:], ("development", None, True))


class DisableTests(unittest.TestCase):
    def invoke(self, confirmed=True, dry_run=False, pause=None):
        pause = pause if pause is not None else {"ok": True, "action": "pause"}
        rows = [{"id": "res-1", "vram_mib": 100, "ram_mib": 0, "active": True}]
        with patch.object(cli, "admission_pause", return_value=pause) as pause_mock, \
             patch.object(cli, "cmd_team_down", return_value=0) as down, \
             patch.object(cli, "read_reservations", return_value=(rows, None)), \
             patch.object(cli, "cmd_reserve", return_value=0) as reserve, \
             patch.object(cli, "load_teams", return_value=teams_document()), \
             patch.object(cli, "read_active_document",
                          return_value={"residents": ["brain-core", "liquid"]}), \
             patch.object(cli, "read_team_state", return_value={}), \
             patch.object(cli, "external_holders",
                          side_effect=AssertionError("external apps must be untouched")):
            code, text = capture(cli.cmd_disable, registry(), confirmed, dry_run)
        return code, text, pause_mock, down, reserve

    def test_requires_yes(self):
        with patch.object(cli, "admission_pause",
                          side_effect=AssertionError("no control call")):
            code, text = capture(cli.cmd_disable, registry(), False, False)
        self.assertEqual(code, 1)
        self.assertIn("--yes", text)

    def test_dry_run_plans_every_step_without_mutation(self):
        code, text, pause, down, reserve = self.invoke(confirmed=False, dry_run=True)
        self.assertEqual(code, 0)
        pause.assert_not_called()
        self.assertTrue(down.call_args.args[3])   # dry_run forwarded
        self.assertTrue(reserve.call_args.args[3])
        self.assertIn("admission resume --yes", text)

    def test_real_disable_pauses_unloads_and_releases(self):
        code, text, pause, down, reserve = self.invoke()
        self.assertEqual(code, 0)
        pause.assert_called_once_with("safe-disable")
        self.assertEqual(down.call_args.args[1], "development-coresident")
        self.assertEqual(reserve.call_args.args[1], ["remove", "res-1"])
        self.assertIn("local-model admission resume --yes", text)

    def test_pause_failure_aborts_before_unloading(self):
        code, text, _, down, reserve = self.invoke(
            pause={"ok": False, "error": "control unreachable"})
        self.assertEqual(code, 1)
        down.assert_not_called()
        reserve.assert_not_called()
        self.assertIn("nothing was unloaded or released", text)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for the `local-model team` model (T05).

No model is loaded, no systemd/GPU/network call is made: every test injects a
fixture registry, a fixture teams document, a temp team-state path and a switch
stub. Run through the isolated runner:

    scripts/test-isolated.py test_teams
"""
from __future__ import annotations

import atexit
import contextlib
import copy
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from _isolation import ensure_isolated

BOX = ensure_isolated()
CLI = BOX.cli
TEAMS_FIXTURE = BOX.teams_fixture

# Import the CLI under the sandbox fixture registry so module import never reads
# the live registry. The module's import-time reads are read-only, but tests
# must not depend on live model data.
_TMPDIR = Path(tempfile.mkdtemp(prefix="local-model-teams-tests-",
                                dir="/tmp/opencode"))
atexit.register(shutil.rmtree, _TMPDIR, ignore_errors=True)

from importlib.machinery import SourceFileLoader

_spec = importlib.util.spec_from_loader(
    "local_model_cli_teams", SourceFileLoader("local_model_cli_teams", str(CLI)))
cli = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cli
_spec.loader.exec_module(cli)
cli.LOG = _TMPDIR / "switch.log"

TeamError = cli.TeamError


def fixture_document() -> dict:
    return json.loads(TEAMS_FIXTURE.read_text())


def fixture_model(model_id: str, enabled: bool = True,
                  qualified: bool | None = True, **extra) -> dict:
    model = {
        "id": model_id,
        "label": model_id,
        "engine": "llama.cpp",
        "unit": f"local-model@{model_id}.service",
        "port": 18080,
        "alias": model_id,
        "vram_mib": 1000,
        "ram_mib": 1000,
        "enabled": enabled,
    }
    if qualified is True:
        model["validation"] = {"status": "pass"}
    elif qualified is False:
        model["validation"] = {"status": "fail"}
    model.update(extra)
    return model


def fixture_registry(*models: dict) -> dict:
    return {model["id"]: model for model in models}


def team_registry() -> dict:
    return fixture_registry(
        fixture_model("qwen4-35b-a3b-abliterated"),
        fixture_model("qwen4-35b-a3b-compact-abliterated"),
        fixture_model("gpt-oss-20b"),
        fixture_model("glm-4.7-flash"),
        fixture_model("inkling-2-mini-pool3", qualified=True),
        fixture_model("inkling-2-mini-unbound-v3-polystrata", qualified=None),
        fixture_model("nemotron-bolt-e4b"),
        fixture_model("liquid-fusion-vl-2b"),
    )


class CliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="team-case-",
                                         dir="/tmp/opencode"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.state = self.tmp / "state" / "team-state.json"

    def run_load(self, regged: dict, team_id: str, phase: str | None = None,
                 *, dry_run: bool = False, confirmed: bool = True,
                 document: dict | None = None,
                 switch=None, residents: list[str] | None = None):
        calls: list[tuple] = []

        def fake_switch(*args, **kwargs):
            calls.append((args, kwargs))
            return 0

        stub = switch if switch is not None else fake_switch
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = cli.cmd_team_load(
                regged, team_id, phase, confirmed, dry_run,
                teams_doc=document if document is not None else fixture_document(),
                state_path=self.state,
                switch=stub,
                residents=[] if residents is None else residents,
            )
        return rc, output.getvalue(), calls


class BuiltinTeamsTest(CliTest):
    def test_builtin_teams(self):
        data = cli.load_teams(TEAMS_FIXTURE)
        self.assertEqual(data["version"], 1)
        self.assertEqual(
            list(data["teams"]),
            ["development", "development-coresident", "development-fast",
             "development-fast-coresident", "independent-engineering",
             "high-speed-execution", "v41-flash-team", "general-live-chat"],
        )
        self.assertEqual(len(data["teams"]), 8)
        self.assertEqual(
            data["teams"]["development"]["brain"], "qwen4-35b-a3b-abliterated")
        self.assertEqual(
            data["teams"]["development-fast"]["brain"],
            "qwen4-35b-a3b-compact-abliterated")
        self.assertEqual(
            data["teams"]["development-coresident"]["brain"],
            "qwen4-35b-a3b-abliterated-core")
        self.assertEqual(
            data["teams"]["development-fast-coresident"]["brain"],
            "qwen4-35b-a3b-compact-abliterated-coresident")
        self.assertEqual(
            data["teams"]["independent-engineering"]["brain"], "glm-4.7-flash")
        self.assertEqual(
            data["teams"]["high-speed-execution"]["brain"], "gpt-oss-20b")
        for team_id, team in data["teams"].items():
            if team_id == "general-live-chat":
                self.assertEqual(team["mode"], "co-resident")
                self.assertEqual(team["phases"], ["brain"])
                self.assertEqual(team["companion_service"], "loki-plan-b-chat.service")
                self.assertEqual(team["members"], [{"role": "brain", "model": team["brain"]}])
            elif team_id == "v41-flash-team":
                self.assertEqual(team["mode"], "co-resident")
                self.assertEqual(team["phases"], ["brain", "pool"])
                self.assertEqual(team["members"][1]["model"], data["pools"][team["pool"]]["model"])
            elif team_id.endswith("-coresident"):
                self.assertEqual(team["mode"], "co-resident")
                self.assertEqual(team["pool"], "liquid-pool3")
                self.assertEqual(team["phases"], ["brain", "pool"])
                self.assertEqual(len(team["members"]), 2)
            else:
                self.assertEqual(team.get("mode", "phase"), "phase")
                self.assertEqual(team["pool"], "inkling")
                self.assertEqual(team["phases"], ["brain", "pool", "brain"])
        self.assertEqual(
            data["teams"]["independent-engineering"]["state"], "provisional")
        self.assertIn(
            "project",
            data["teams"]["independent-engineering"]["provisional_reason"])
        self.assertEqual(set(data["pools"]), {"inkling", "bolt", "liquid-pool3",
                                             "lfm3-voice", "dspark-v41-mtp-vision-1017-q2"})
        self.assertEqual(
            data["pools"]["inkling"]["model"],
            "inkling-2-mini-pool3")
        self.assertEqual(data["pools"]["inkling"]["slots_target"], 3)
        self.assertEqual(data["pools"]["inkling"]["slots_configured"], 3)
        self.assertEqual(
            data["pools"]["bolt"]["model"], "nemotron-bolt-e4b")
        self.assertEqual(data["pools"]["bolt"]["slots_target"], 2)
        self.assertEqual(
            data["pools"]["liquid-pool3"]["model"],
            "liquid-fusion-2b-pool3")
        self.assertEqual(data["pools"]["liquid-pool3"]["slots_target"], 3)

    def test_missing_builtin_is_rejected(self):
        data = fixture_document()
        del data["teams"]["high-speed-execution"]
        with self.assertRaises(TeamError) as caught:
            cli.validate_teams(data)
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("high-speed-execution", str(caught.exception))

    def test_pool_model_mapping(self):
        data = fixture_document()
        for team_id, team in data["teams"].items():
            if "pool" not in team["phases"]:
                self.assertIn("companion_service", team)
                with self.assertRaises(TeamError):
                    cli.team_target(data, team_id, "pool")
                continue
            target = cli.team_target(data, team_id, "pool")
            self.assertEqual(target["model"], data["pools"][team["pool"]]["model"])
            self.assertEqual(target["pool"], team["pool"])
            self.assertEqual(target["phase"], "pool")
            self.assertEqual(target["step"], 1)
        self.assertEqual(
            cli.team_target(data, "development", "pool")["model"],
            "inkling-2-mini-pool3")
        self.assertEqual(
            cli.team_target(data, "development", None)["model"],
            "qwen4-35b-a3b-abliterated")
        self.assertEqual(
            cli.team_target(data, "development-fast", None)["model"],
            "qwen4-35b-a3b-compact-abliterated")


class RequestValidationTest(CliTest):
    def test_unknown_team_and_phase(self):
        data = fixture_document()
        with self.assertRaises(TeamError) as caught:
            cli.team_target(data, "ghost", "brain")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("unknown team", str(caught.exception))

        with self.assertRaises(TeamError) as caught:
            cli.team_target(data, "development", "review")
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("unknown phase", str(caught.exception))

        with self.assertRaises(TeamError) as caught:
            cli.team_target(data, "development", "")
        self.assertEqual(caught.exception.code, 2)

        rc, output, calls = self.run_load(
            team_registry(), "ghost", dry_run=True)
        self.assertEqual(rc, 2)
        self.assertIn("unknown team", output)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())

    def test_phase_argument_parser(self):
        self.assertEqual(
            cli.parse_team_load_args(["development", "--phase", "pool"]),
            ("development", "pool"))
        self.assertEqual(
            cli.parse_team_load_args(["development", "--phase=brain"]),
            ("development", "brain"))
        self.assertEqual(
            cli.parse_team_load_args(["development"]), ("development", None))
        for bad in (["development", "--phase"], ["--phase", "brain"], []):
            with self.assertRaises(TeamError) as caught:
                cli.parse_team_load_args(bad)
            self.assertEqual(caught.exception.code, 2)


class ProvisionalTeamTest(CliTest):
    def test_glm_provisional_label_in_list(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = cli.cmd_team_list(team_registry())
        self.assertEqual(rc, 0)
        text = output.getvalue()
        self.assertIn("independent-engineering  [provisional]", text)
        self.assertIn("provisional:", text)
        self.assertIn("qualified yes", text)

    def test_glm_provisional_load_is_allowed(self):
        calls: list[tuple] = []

        def fake_switch(regged, model_id, confirmed, dry_run):
            calls.append((model_id, confirmed, dry_run))
            return 0

        rc, output, _ = self.run_load(
            team_registry(), "independent-engineering", "brain",
            switch=fake_switch)
        self.assertEqual(rc, 0)
        self.assertIn("note: team independent-engineering is provisional", output)
        self.assertEqual(calls, [("glm-4.7-flash", True, False)])
        stored = cli.read_team_state(self.state)
        self.assertEqual(stored["team"], "independent-engineering")
        self.assertEqual(stored["phase"], "brain")
        self.assertEqual(stored["model"], "glm-4.7-flash")

    def test_glm_provisional_dry_run_does_not_mutate(self):
        rc, output, calls = self.run_load(
            team_registry(), "independent-engineering", "brain",
            dry_run=True, switch=self.boom)
        self.assertEqual(rc, 0)
        self.assertIn("note: team independent-engineering is provisional", output)
        self.assertIn("would start local-model@glm-4.7-flash.service", output)
        self.assertIn("dry run: nothing changed", output)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())

    def test_glm_provisional_unregistered_still_fails(self):
        regged = team_registry()
        regged.pop("glm-4.7-flash")
        rc, output, _ = self.run_load(
            regged, "independent-engineering", "brain", switch=self.boom)
        self.assertEqual(rc, 1)
        self.assertIn("not registered", output)
        self.assertIn("registered no", output)
        self.assertFalse(self.state.exists())

    def boom(self, *args, **kwargs):
        raise AssertionError("switch must not run here")


class PendingGateTest(CliTest):
    def boom(self, *args, **kwargs):
        raise AssertionError("switch must not run for a pending team")

    def test_pending_state_still_refuses(self):
        data = fixture_document()
        data["teams"]["development"]["state"] = "pending"
        data["teams"]["development"]["pending_reason"] = "owner gate"
        rc, output, _ = self.run_load(
            team_registry(), "development", "brain",
            document=data, switch=self.boom)
        self.assertEqual(rc, 1)
        self.assertIn("pending: owner gate", output)
        self.assertFalse(self.state.exists())

    def test_pending_refuses_dry_run_too(self):
        data = fixture_document()
        data["teams"]["development"]["state"] = "pending"
        rc, output, calls = self.run_load(
            team_registry(), "development", "brain", dry_run=True,
            document=data, switch=self.boom)
        self.assertEqual(rc, 1)
        self.assertIn("pending", output)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())


class ReadinessGateTest(CliTest):
    def boom(self, *args, **kwargs):
        raise AssertionError("switch must not run for an unready model")

    def test_unregistered_model_fails_clearly(self):
        data = fixture_document()
        data["teams"]["development"]["brain"] = "ghost-model"
        rc, output, _ = self.run_load(
            team_registry(), "development", "brain",
            document=data, switch=self.boom)
        self.assertEqual(rc, 1)
        self.assertIn("not registered", output)
        self.assertIn("ghost-model", output)
        self.assertFalse(self.state.exists())

    def test_disabled_model_fails_clearly(self):
        data = fixture_document()
        data["teams"]["development"]["brain"] = "disabled-model"
        regged = team_registry()
        regged["disabled-model"] = fixture_model(
            "disabled-model", enabled=False, notes="owner disabled it")
        rc, output, _ = self.run_load(
            regged, "development", "brain",
            document=data, switch=self.boom)
        self.assertEqual(rc, 1)
        self.assertIn("disabled", output)
        self.assertIn("owner disabled it", output)
        self.assertFalse(self.state.exists())


class DryRunTest(CliTest):
    def test_dry_run_prints_plan_and_changes_nothing(self):
        calls: list[tuple] = []

        def fake_switch(*args, **kwargs):
            calls.append((args, kwargs))
            return 0

        rc, output, _ = self.run_load(
            team_registry(), "development", "brain", dry_run=True,
            confirmed=False, switch=fake_switch,
            residents=["liquid-fusion-vl-2b"])
        self.assertEqual(rc, 0)
        self.assertIn("would stop local-model@liquid-fusion-vl-2b.service", output)
        self.assertIn("would start local-model@qwen4-35b-a3b-abliterated.service",
                      output)
        self.assertIn("dry run: nothing changed", output)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())
        self.assertFalse(self.state.parent.exists())

    def test_dry_run_already_resident_does_not_stop_anything(self):
        rc, output, calls = self.run_load(
            team_registry(), "development", "brain", dry_run=True,
            residents=["qwen4-35b-a3b-abliterated"])
        self.assertEqual(rc, 0)
        self.assertIn("would keep qwen4-35b-a3b-abliterated resident", output)
        self.assertNotIn("would stop", output)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())


class TeamStateTest(CliTest):
    def test_state_recorded_only_after_successful_switch(self):
        calls: list[tuple] = []

        def fake_switch(regged, model_id, confirmed, dry_run):
            calls.append((model_id, confirmed, dry_run))
            return 0

        rc, output, _ = self.run_load(
            team_registry(), "development", "brain", switch=fake_switch)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [("qwen4-35b-a3b-abliterated", True, False)])
        self.assertIn("team development: brain loaded", output)
        stored = cli.read_team_state(self.state)
        self.assertEqual(stored["team"], "development")
        self.assertEqual(stored["phase"], "brain")
        self.assertEqual(stored["model"], "qwen4-35b-a3b-abliterated")
        self.assertEqual(stored["step"], 0)

    def test_failed_switch_does_not_record_state(self):
        def failing_switch(*args, **kwargs):
            return 1

        rc, output, _ = self.run_load(
            team_registry(), "development", "brain", switch=failing_switch)
        self.assertEqual(rc, 1)
        self.assertIn("team state unchanged", output)
        self.assertFalse(self.state.exists())

    def test_team_state_round_trip(self):
        self.assertEqual(cli.read_team_state(self.state), {})
        cli.write_team_state(
            "development", "pool", "inkling-2-mini-pool3", 1,
            self.state)
        stored = cli.read_team_state(self.state)
        self.assertEqual(stored["schema"], 1)
        self.assertEqual(stored["team"], "development")
        self.assertEqual(stored["phase"], "pool")
        self.assertEqual(stored["model"], "inkling-2-mini-pool3")
        self.assertEqual(stored["step"], 1)
        self.assertIn("ts", stored)
        self.assertNotIn("residents", stored)

        cli.write_team_state(
            "development", "brain", "qwen4-35b-a3b-compact-abliterated", 2, self.state)
        stored = cli.read_team_state(self.state)
        self.assertEqual(stored["phase"], "brain")
        self.assertEqual(stored["step"], 2)

    def test_phase_cycle_advances_and_completes(self):
        data = fixture_document()
        previous = {"team": "development", "phase": "pool", "step": 1}
        target = cli.team_target(data, "development", "brain", previous)
        self.assertEqual(target["step"], 2)
        self.assertIsNone(cli.next_team_phase(target))

        target = cli.team_target(data, "development", "pool", previous)
        self.assertEqual(target["step"], 1)
        self.assertEqual(cli.next_team_phase(target), "brain")

    def test_team_state_is_separate_from_active_json(self):
        # write_team_state writes only its target path; active.json is never a
        # parameter or a destination here.
        cli.write_team_state("development", "brain", "qwen4", 0, self.state)
        self.assertTrue(self.state.exists())
        self.assertNotIn("local-model/active.json", str(self.state))


if __name__ == "__main__":
    unittest.main(verbosity=2)


class CorentTeamBatchTest(CliTest):
    """The one-click co-resident batch: brain first, workers added, state kept."""

    def document(self):
        return {
            "version": 1,
            "teams": {
                "development-coresident": {
                    "name": "Development (co-resident)",
                    "mode": "co-resident",
                    "brain": "qwen4-35b-a3b-abliterated-core",
                    "pool": "liquid-pool3",
                    "phases": ["brain", "pool"],
                    "members": [
                        {"role": "brain", "model": "qwen4-35b-a3b-abliterated-core"},
                        {"role": "pool", "model": "liquid-fusion-2b-pool3"},
                    ],
                    "state": "ready",
                },
            },
            "pools": {
                "liquid-pool3": {
                    "model": "liquid-fusion-2b-pool3",
                    "slots_target": 3,
                    "slots_configured": 3,
                },
            },
        }

    def registry(self):
        return fixture_registry(
            fixture_model("qwen4-35b-a3b-abliterated-core"),
            fixture_model("liquid-fusion-2b-pool3"),
        )

    def run_up(self, residents=None, dry_run=False, document=None):
        calls = []

        def fake_switch(regged, model_id, confirmed, dry_run):
            calls.append(("switch", model_id))
            return 0

        def fake_add(regged, model_id, confirmed, dry_run):
            calls.append(("add", model_id))
            return 0

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = cli.cmd_team_up(
                self.registry(), "development-coresident", True, dry_run,
                teams_doc=document or self.document(),
                state_path=self.state,
                switch=fake_switch, add=fake_add,
                residents=[] if residents is None else residents,
            )
        return rc, output.getvalue(), calls

    def test_batch_is_brain_switch_then_pool_add(self):
        rc, output, calls = self.run_up()
        self.assertEqual(rc, 0, output)
        self.assertEqual(calls, [
            ("switch", "qwen4-35b-a3b-abliterated-core"),
            ("add", "liquid-fusion-2b-pool3"),
        ])
        stored = json.loads(self.state.read_text())
        self.assertEqual(stored["team"], "development-coresident")
        self.assertEqual(stored["phase"], "co-resident")
        self.assertEqual(stored["mode"], "co-resident")
        self.assertEqual([m["model"] for m in stored["members"]],
                         ["qwen4-35b-a3b-abliterated-core",
                          "liquid-fusion-2b-pool3"])

    def test_dry_run_changes_nothing(self):
        rc, output, calls = self.run_up(dry_run=True)
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [])
        self.assertFalse(self.state.exists())
        self.assertIn("would switch", output)
        self.assertIn("would add", output)

    def test_phase_team_is_refused_by_up(self):
        document = {
            "version": 1,
            "teams": {
                "development-coresident": {
                    "name": "Development",
                    "brain": "qwen4-35b-a3b-abliterated-core",
                    "pool": "liquid-pool3",
                    "phases": ["brain", "pool", "brain"],
                    "state": "ready",
                },
            },
            "pools": {
                "liquid-pool3": {"model": "liquid-fusion-2b-pool3",
                                 "slots_target": 3, "slots_configured": 3},
            },
        }
        rc, output, calls = self.run_up(document=document)
        self.assertEqual(rc, 2)
        self.assertIn("phase plan", output)
        self.assertEqual(calls, [])

    def test_down_stops_pool_before_brain(self):
        calls = []

        def fake_stop(regged, model_id, confirmed, dry_run):
            calls.append(model_id)
            return 0

        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            rc = cli.cmd_team_down(
                self.registry(), "development-coresident", True, False,
                teams_doc=self.document(), state_path=self.state,
                stop=fake_stop,
                residents=["qwen4-35b-a3b-abliterated-core",
                           "liquid-fusion-2b-pool3"],
            )
        self.assertEqual(rc, 0, output.getvalue())
        self.assertEqual(calls, ["liquid-fusion-2b-pool3",
                                 "qwen4-35b-a3b-abliterated-core"])
        stored = json.loads(self.state.read_text())
        self.assertEqual(stored["phase"], "down")

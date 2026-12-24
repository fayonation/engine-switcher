"""One-click Free & load: approved apps are parked, the model loads, apps reopen.

Mock-only: no real process is signaled, no systemd/HTTP call leaves the test,
and /proc is never scanned for real apps.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src/local-model.py"
_counter = itertools.count()


def load_controller():
    spec = importlib.util.spec_from_file_location(
        f"local_model_park_{next(_counter)}", SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def lm(monkeypatch):
    module = load_controller()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("unmocked host call in a park test")

    monkeypatch.setattr(module, "systemctl", forbidden)
    monkeypatch.setattr(module, "log", lambda _event: None)
    monkeypatch.setattr(module, "port_open", lambda _port: False)
    monkeypatch.setattr(module, "read_reservations", lambda: ([], None))
    monkeypatch.setattr(module, "release_idle_visual_servers", lambda: [])
    monkeypatch.setattr(module, "verified_media_urls", lambda: None)
    monkeypatch.setattr(module, "visual_block", lambda: None)
    monkeypatch.setattr(module, "foreign_gpu_usage", lambda _r: "")
    monkeypatch.setattr(module, "gpu_processes", lambda: None)
    monkeypatch.setattr(module._sys, "stdin",
                        types.SimpleNamespace(isatty=lambda: False))
    return module


def model(mid, *, vram=10000, ram=1000, port=18080):
    return {
        "id": mid, "label": mid, "enabled": True, "engine": "llama.cpp",
        "port": port, "unit": f"local-model@{mid}.service",
        "vram_mib": vram, "ram_mib": ram, "backend_auth": "bearer",
        "aliases": [],
    }


def holders_fixture():
    return [
        {"name": "python (comfyui)", "comm": "python (comfyui)", "mib": 900,
         "stoppable": False, "guard": None, "park": None, "media": "comfyui"},
        {"name": "hex", "comm": "hex", "mib": 20, "stoppable": True,
         "guard": None, "park": None, "media": None},
        {"name": "sunshine", "comm": "sunshine", "mib": 50, "stoppable": True,
         "guard": "moonlight-active", "park": None, "media": None},
        {"name": "cursor", "comm": "cursor", "mib": 120, "stoppable": False,
         "guard": None, "park": "cursor", "media": None},
        {"name": "brave", "comm": "brave", "mib": 60, "stoppable": False,
         "guard": None, "park": "brave", "media": None},
    ]


# --- identity and planning -------------------------------------------------

def test_park_identity_matches_only_approved_apps(lm):
    assert lm._park_app_identity("/opt/brave.com/brave/brave", "brave") == "brave"
    assert lm._park_app_identity("/usr/share/cursor/cursor", "cursor") == "cursor"
    assert lm._park_app_identity("/usr/share/cursor/grokbuild", "grokbuild") == "grokbuild"
    assert lm._park_app_identity("/opt/Superset/superset", "superset") == "paradev"
    assert lm._park_app_identity("/usr/bin/python3", "python") is None
    assert lm._park_app_identity("/bin/bash", "bash") is None
    assert lm._park_app_identity("/usr/lib/firefox/firefox", "firefox") is None


def test_park_options_orders_media_units_apps_and_respects_guards(lm, monkeypatch):
    monkeypatch.setattr(lm, "foreign_gpu_holders", lambda _r: holders_fixture())
    monkeypatch.setattr(lm, "parkable_session_processes", lambda: {})
    options = lm.park_options({})
    assert [(row["kind"], row["name"]) for row in options] == [
        ("media", "ComfyUI"), ("unit", "hex"), ("unit", "sunshine"),
        ("session", "Brave"), ("session", "Cursor")]
    assert options[2]["guard"] == "moonlight-active"
    assert options[0]["guard"] is None


def test_park_options_marks_busy_media_and_includes_graphics_apps(lm, monkeypatch):
    holders = [dict(h) for h in holders_fixture()
               if h["name"] not in {"brave", "cursor"}]
    monkeypatch.setattr(lm, "foreign_gpu_holders", lambda _r: holders)
    monkeypatch.setattr(lm, "parkable_session_processes", lambda: {
        "brave": {"app": "brave", "pids": {101}, "roots": [101]}})
    monkeypatch.setattr(lm, "visual_block", lambda: "GPU busy with render:image")
    options = lm.park_options({})
    assert options[0]["name"] == "ComfyUI"
    assert options[0]["guard"] == "visual-busy"
    brave = [row for row in options if row["app"] == "brave"][0]
    assert brave["mib"] == 0 and brave["guard"] is None
    assert brave["kind"] == "session" and brave["measured"] is False


def test_park_options_measures_graphics_apps_from_pmon(lm, monkeypatch):
    holders = [dict(h) for h in holders_fixture()
               if h["name"] not in {"brave", "cursor"}]
    monkeypatch.setattr(lm, "foreign_gpu_holders", lambda _r: holders)
    monkeypatch.setattr(lm, "parkable_session_processes", lambda: {
        "brave": {"app": "brave", "pids": {101, 102}, "roots": [101]}})
    monkeypatch.setattr(lm, "gpu_processes", lambda: [
        {"name": "brave", "pid": 101, "type": "G", "mib": 40},
        {"name": "brave", "pid": 102, "type": "G", "mib": 5}])
    options = lm.park_options({})
    brave = [row for row in options if row["app"] == "brave"][0]
    assert brave["mib"] == 45
    assert brave["measured"] is True
    assert brave["guard"] is None


# --- park_for_need ---------------------------------------------------------

def test_park_for_need_refuses_before_touching_when_sources_cannot_cover(
        lm, monkeypatch):
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 100)
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "session", "app": "cursor", "name": "Cursor",
         "mib": 30, "guard": None}])

    def touched(*_a, **_k):
        raise AssertionError("must not touch anything when it cannot cover")

    monkeypatch.setattr(lm, "_park_session_app", touched)
    session = lm.park_for_need({}, 50)
    assert not session.covered
    assert session.restored is False, "nothing was parked, so nothing to restore"


def test_park_for_need_parks_minimal_steps_and_restores(lm, monkeypatch):
    state = {"free": 14900, "events": []}

    def vram():
        return state["free"]

    monkeypatch.setattr(lm, "vram_free_mib", vram)

    def fake_systemctl(*args):
        state["events"].append(("systemctl",) + tuple(args))
        if args[0] == "stop":
            state["free"] += 20
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def fake_park(app, dry_run=False):
        state["events"].append(("park", app))
        state["free"] += 100
        return [{"app": app, "pid": 42, "argv": [app], "exe": "/bin/app",
                 "cwd": None, "env": None}]

    def fake_restore(records, dry_run=False):
        state["events"].append(("reopen", [r["app"] for r in records]))

    monkeypatch.setattr(lm, "systemctl", fake_systemctl)
    monkeypatch.setattr(lm, "_park_session_app", fake_park)
    monkeypatch.setattr(lm, "_restore_session_apps", fake_restore)
    options = [
        {"kind": "unit", "app": "hex", "name": "hex", "mib": 20, "guard": None},
        {"kind": "session", "app": "cursor", "name": "Cursor", "mib": 80,
         "measured": True, "guard": None},
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "measured": False, "guard": None},
    ]
    session = lm.park_for_need({}, 56, options=options)
    assert session.covered
    assert session.stopped_units == ["hex"]
    assert [r["app"] for r in session.session_records] == ["cursor"]
    assert ("park", "brave") not in state["events"], "stops as soon as it fits"
    session.restore()
    assert state["events"].count(("reopen", ["cursor"])) == 1
    assert ("systemctl", "start", "hex.service") in state["events"]
    session.restore()
    assert state["events"].count(("reopen", ["cursor"])) == 1, "restore is idempotent"
    assert state["events"].count(("systemctl", "start", "hex.service")) == 1


def test_park_for_need_restores_when_measured_memory_stays_short(lm, monkeypatch):
    state = {"free": 14900, "restored": []}
    monkeypatch.setattr(lm, "vram_free_mib", lambda: state["free"])

    def fake_park(app, dry_run=False):
        state["free"] += 10
        return [{"app": app, "pid": 7, "argv": [app], "exe": "/bin/app",
                 "cwd": None, "env": None}]

    monkeypatch.setattr(lm, "_park_session_app", fake_park)
    monkeypatch.setattr(lm, "_restore_session_apps",
                        lambda records, dry_run=False: state["restored"].append(
                            [r["app"] for r in records]))
    options = [{"kind": "session", "app": "cursor", "name": "Cursor",
                "mib": 200, "measured": True, "guard": None}]
    session = lm.park_for_need({}, 100, options=options)
    assert not session.covered
    assert state["restored"] == [["cursor"]], "a shortfall reopens what was parked"


def test_park_for_need_dry_run_never_closes_anything(lm, monkeypatch):
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 14900)

    def touched(*_a, **_k):
        raise AssertionError("dry run must not touch anything")

    monkeypatch.setattr(lm, "_park_session_app", touched)
    options = [{"kind": "session", "app": "brave", "name": "Brave",
                "mib": 0, "measured": False, "guard": None}]
    session = lm.park_for_need({}, 48, dry_run=True, options=options)
    assert session.covered
    assert session.session_records == []


def test_park_for_need_skips_measured_zero_apps(lm, monkeypatch):
    state = {"free": 100, "events": []}
    monkeypatch.setattr(lm, "vram_free_mib", lambda: state["free"])

    def fake_park(app, dry_run=False):
        state["events"].append(app)
        state["free"] += 100
        return [{"app": app, "pid": 7, "argv": [app], "exe": "/bin/app",
                 "cwd": None, "env": None}]

    monkeypatch.setattr(lm, "_park_session_app", fake_park)
    monkeypatch.setattr(lm, "_restore_session_apps",
                        lambda records, dry_run=False: None)
    options = [
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "measured": True, "guard": None},
        {"kind": "session", "app": "cursor", "name": "Cursor", "mib": 100,
         "measured": True, "guard": None},
    ]
    session = lm.park_for_need({}, 50, options=options)
    assert session.covered
    assert state["events"] == ["cursor"], "measured-zero Brave is never parked"


def test_park_for_need_refuses_when_only_measured_zero_app_exists(
        lm, monkeypatch):
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 100)

    def touched(*_a, **_k):
        raise AssertionError("measured-zero app cannot cover the gap")

    monkeypatch.setattr(lm, "_park_session_app", touched)
    options = [{"kind": "session", "app": "brave", "name": "Brave",
                "mib": 0, "measured": True, "guard": None}]
    session = lm.park_for_need({}, 50, options=options)
    assert not session.covered


# --- freevram check and switch integration --------------------------------

def test_freevram_check_reports_parkable_apps(lm, monkeypatch, capsys):
    regged = {"qwen": model("qwen", vram=14700, port=18080)}
    monkeypatch.setattr(lm, "unit_active_state", lambda _unit: "inactive")
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 14908)
    monkeypatch.setattr(lm, "ram_available_mib", lambda: 50000)
    monkeypatch.setattr(lm, "other_running", lambda _r, _m: [])
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "guard": None},
        {"kind": "unit", "app": "hex", "name": "hex", "mib": 20,
         "guard": None}])
    monkeypatch.setattr(lm, "budget_block", lambda *_a, **_k: None)
    assert lm.freevram_check(regged, "qwen", True) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["shortfall"] == 48
    assert payload["coverable"][0] == {
        "name": "Brave", "mib": 0, "guard": None, "kind": "session",
        "app": "brave", "measured": False}


def test_start_with_parking_parks_then_starts_then_reopens(lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=14700, port=18080, ram=2000)}
    target = 14700 + lm.VRAM_RESERVE_MIB
    state = {"free": 13000, "events": []}

    def memory_problem(_model, *_a, **_k):
        if state["free"] < target:
            return (f"needs about 14700 MiB VRAM (+{lm.VRAM_RESERVE_MIB} "
                    f"reserve) but only {state['free']} MiB would be free")
        return None

    monkeypatch.setattr(lm, "vram_free_mib", lambda: state["free"])
    monkeypatch.setattr(lm, "memory_problem", memory_problem)
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "measured": False, "guard": None}])

    def fake_park(app, dry_run=False):
        state["events"].append(("park", app))
        state["free"] = 15100
        return [{"app": app, "pid": 5, "argv": [app], "exe": "/bin/app",
                 "cwd": None, "env": None}]

    monkeypatch.setattr(lm, "_park_session_app", fake_park)
    monkeypatch.setattr(lm, "_restore_session_apps",
                        lambda records, dry_run=False: state["events"].append(
                            ("reopen", [r["app"] for r in records])))

    def fake_start(_regged, _mid, _dry, **_k):
        state["events"].append(("start", _mid))
        return 0

    monkeypatch.setattr(lm, "cmd_start", fake_start)
    assert lm.start_with_parking(regged, "qwen", False, confirmed=True) == 0
    assert state["events"] == [("park", "brave"), ("start", "qwen"),
                               ("reopen", ["brave"])]
    assert lm.start_with_parking(regged, "qwen", False, confirmed=True) == 0
    assert state["events"][-1] == ("start", "qwen"), "fits now: no second park"


def test_start_with_parking_reopens_even_when_load_fails(lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=14700, port=18080, ram=2000)}
    state = {"free": 13000, "events": []}
    target = 14700 + lm.VRAM_RESERVE_MIB
    monkeypatch.setattr(lm, "vram_free_mib", lambda: state["free"])
    monkeypatch.setattr(lm, "memory_problem", lambda *_a, **_k: (
        "needs about 14700 MiB VRAM (+256 reserve) but only 14908 MiB would be free"
        if state["free"] < target else None))
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "measured": False, "guard": None}])
    monkeypatch.setattr(lm, "_park_session_app", lambda app, dry_run=False: (
        state.update(free=15100) or
        [{"app": app, "pid": 5, "argv": [app], "exe": "/bin/app",
          "cwd": None, "env": None}]))
    monkeypatch.setattr(lm, "_restore_session_apps",
                        lambda records, dry_run=False: state["events"].append(
                            ("reopen", [r["app"] for r in records])))
    monkeypatch.setattr(lm, "cmd_start", lambda *_a, **_k: 1)
    assert lm.start_with_parking(regged, "qwen", False, confirmed=True) == 1
    assert state["events"] == [("reopen", ["brave"])]


def test_start_with_parking_refuses_when_allowed_apps_cannot_cover(
        lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=14700, port=18080, ram=2000)}
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 13000)
    monkeypatch.setattr(lm, "memory_problem", lambda *_a, **_k: (
        "needs about 14700 MiB VRAM (+256 reserve) but only 13000 MiB would be free"))
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "unit", "app": "hex", "name": "hex", "mib": 20,
         "guard": None}])

    def touched(*_a, **_k):
        raise AssertionError("nothing may be touched")

    monkeypatch.setattr(lm, "_park_session_app", touched)
    monkeypatch.setattr(lm, "cmd_start", touched)
    monkeypatch.setattr(lm, "systemctl", touched)
    assert lm.start_with_parking(regged, "qwen", False, confirmed=True) == 1


def test_switch_no_other_model_uses_parking_when_asked(lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=1470, port=18080, ram=2000)}
    monkeypatch.setattr(lm, "unit_active", lambda _unit: False)
    monkeypatch.setattr(lm, "unit_active_state", lambda _unit: "inactive")
    monkeypatch.setattr(lm, "other_running", lambda _r, _m: [])
    calls = []
    monkeypatch.setattr(lm, "start_with_parking",
                        lambda *a, **k: calls.append(("parked", a[1])) or 0)
    monkeypatch.setattr(lm, "cmd_start",
                        lambda *a, **k: calls.append(("plain", a[1])) or 0)
    assert lm.cmd_switch(regged, "qwen", True, False, free_vram=True) == 0
    assert calls == [("parked", "qwen")]
    calls.clear()
    assert lm.cmd_switch(regged, "qwen", True, False) == 0
    assert calls == [("plain", "qwen")]


def test_start_with_parking_skips_parking_within_tolerance(lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=14700, port=18080, ram=2000)}
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 14908)
    monkeypatch.setattr(lm, "memory_problem", lambda *_a, **_k: (
        "needs about 14700 MiB VRAM (+256 reserve) but only 14908 MiB would be free"))

    def touched(*_a, **_k):
        raise AssertionError("tolerance gap must not park apps")

    calls = []
    monkeypatch.setattr(lm, "park_options", touched)
    monkeypatch.setattr(lm, "_park_session_app", touched)
    monkeypatch.setattr(lm, "cmd_start",
                        lambda *a, **k: calls.append((a[1], k)) or 0)
    assert lm.start_with_parking(regged, "qwen", False, confirmed=True) == 0
    assert calls and calls[0][0] == "qwen"
    assert calls[0][1].get("preflight") is False


def test_start_with_parking_needs_confirmation_before_closing_apps(lm, monkeypatch):
    regged = {"qwen": model("qwen", vram=14700, port=18080, ram=2000)}
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 13000)
    monkeypatch.setattr(lm, "memory_problem", lambda *_a, **_k: (
        "needs about 14700 MiB VRAM (+256 reserve) but only 13000 MiB would be free"))

    def touched(*_a, **_k):
        raise AssertionError("unconfirmed free-vram must not touch anything")

    real_park = lm.park_for_need
    monkeypatch.setattr(lm, "park_for_need", touched)
    assert lm.start_with_parking(regged, "qwen", False) == 1
    monkeypatch.setattr(lm, "park_for_need", real_park)
    monkeypatch.setattr(lm, "park_options", lambda _r: [
        {"kind": "session", "app": "brave", "name": "Brave", "mib": 0,
         "measured": False, "guard": None}])
    assert lm.start_with_parking(regged, "qwen", True) == 0  # dry run is allowed


def test_restore_brave_adds_session_restore_only_to_browser_root(lm, monkeypatch):
    calls = []
    monkeypatch.setattr(lm, "_spawn_detached",
                        lambda argv, **k: calls.append(list(argv)))
    base = {"app": "brave", "pid": 1, "exe": "/opt/brave.com/brave/brave",
            "cwd": None, "env": None}
    lm._restore_session_apps([
        dict(base, argv=["/opt/brave.com/brave/brave"]),
        dict(base, argv=["/opt/brave.com/brave/brave", "--app-id=xyz"]),
        dict(base, argv=["/opt/brave.com/brave/brave", "--type=renderer"]),
    ])
    assert calls[0] == ["/opt/brave.com/brave/brave", "--restore-last-session"]
    assert calls[1] == ["/opt/brave.com/brave/brave", "--app-id=xyz"]
    assert calls[2] == ["/opt/brave.com/brave/brave", "--type=renderer"]


def test_spawn_detached_uses_transient_user_scope(lm, monkeypatch):
    calls = []

    def fake_popen(command, **kwargs):
        calls.append((command, kwargs))
        return types.SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(lm.subprocess, "Popen", fake_popen)
    env = {"XDG_RUNTIME_DIR": "/run/user/1000",
           "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus"}
    lm._spawn_detached(["/usr/share/cursor/cursor"], cwd="/home",
                       env=env)
    command, kwargs = calls[0]
    assert command[:2] == ["/usr/bin/systemd-run", "--user"]
    assert "--scope" in command and command[-2:] == ["--", "/usr/share/cursor/cursor"]
    assert kwargs["env"] is env and kwargs["cwd"] == "/home"


def test_spawn_detached_falls_back_to_plain_detached_process(lm, monkeypatch):
    calls = []

    def fake_popen(command, **kwargs):
        if command[0] == "/usr/bin/systemd-run":
            raise OSError("dbus unavailable")
        calls.append((command, kwargs))
        return object()

    monkeypatch.setattr(lm.subprocess, "Popen", fake_popen)
    lm._spawn_detached(["/opt/Superset/superset"], exe="/opt/Superset/superset",
                       cwd="/home", env={"XDG_RUNTIME_DIR": "/run/user/1000"})
    command, kwargs = calls[0]
    assert command == ["/opt/Superset/superset"]
    assert kwargs["executable"] == "/opt/Superset/superset"
    assert kwargs["start_new_session"] is True

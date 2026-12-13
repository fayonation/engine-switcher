"""Safety tests for src/local-model.py (ES1, mock-only).

Everything here is mocked: no systemd, no nvidia-smi, no HTTP, no model or
service action. The rules under test are the ES1 ones:

  * joint RAM+VRAM feasibility is decided before anything is released,
  * a missing sample is "unknown", never a fabricated zero,
  * `replace` / `run-alone` only ever stop the residents they name,
  * the old direct engine-port chat warm-up is gone (the gateway probe stays),
  * module defaults are derived from Path.home(), not a hardcoded account.
"""
from __future__ import annotations

import importlib.util
import json
import itertools
import os
import types
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src/local-model.py"
_counter = itertools.count()


def load_controller():
    """A fresh module instance (function globals are per instance)."""
    spec = importlib.util.spec_from_file_location(
        f"local_model_safety_{next(_counter)}", SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lm():
    return load_controller()


@pytest.fixture(autouse=True)
def no_host_side_effects(monkeypatch, lm, request):
    """Any unmocked host call is a test failure, not a live action."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("unmocked host call in a mock-only test")

    monkeypatch.setattr(lm, "systemctl", forbidden)
    monkeypatch.setattr(lm, "OPENER", types.SimpleNamespace(open=forbidden))
    monkeypatch.setattr(lm, "log", lambda _event: None)
    monkeypatch.setattr(lm, "port_open", lambda _port: False)
    monkeypatch.setattr(lm, "read_reservations", lambda: ([], None))
    # The visual controller is a real host binary; neutral stand-ins only.
    monkeypatch.setattr(lm, "release_idle_visual_servers", lambda: [])
    monkeypatch.setattr(lm, "verified_media_urls", lambda: None)
    monkeypatch.setattr(lm._sys, "stdin", types.SimpleNamespace(isatty=lambda: False))


def model(mid, *, vram=10000, ram=1000, port=None, engine="llama.cpp"):
    return {
        "id": mid, "label": mid, "enabled": True, "engine": engine,
        "port": port if port is not None else 18080,
        "unit": f"{mid}.service",
        "vram_mib": vram, "ram_mib": ram, "backend_auth": "bearer",
        "aliases": [],
    }


def registry(*models):
    return {entry["id"]: entry for entry in models}


def patch_samples(monkeypatch, lm, *, vram, ram, gpu_credit=0, ram_credit=0):
    monkeypatch.setattr(lm, "vram_free_mib", lambda: vram)
    monkeypatch.setattr(lm, "ram_available_mib", lambda: ram)
    monkeypatch.setattr(lm, "stable_samples", lambda *_a, **_k: (vram, ram))
    monkeypatch.setattr(lm, "observed_reclaimable_mib",
                        lambda _regged, _outgoing: gpu_credit)
    monkeypatch.setattr(lm, "observed_reclaimable_ram_mib",
                        lambda _regged, _outgoing: ram_credit)


def patch_incumbents(monkeypatch, lm, active):
    """Only `active` units are running; everything else is inactive."""
    monkeypatch.setattr(
        lm, "unit_active",
        lambda unit: str(unit).split(".")[0] in active)
    monkeypatch.setattr(
        lm, "unit_active_state",
        lambda unit: "active" if str(unit).split(".")[0] in active else "inactive")


def patch_switch_success(monkeypatch, lm, *, start_rc=0):
    """Stub the post-fit steps so only the stop/start decision is observed."""
    stopped = []
    started = []

    def fake_stop(model_id, _model, _dry_run, strict=False):
        stopped.append(model_id)
        return True

    def fake_start(_regged, model_id, _dry_run, **_kwargs):
        started.append(model_id)
        return start_rc

    monkeypatch.setattr(lm, "stop_and_wait", fake_stop)
    monkeypatch.setattr(lm, "cmd_start", fake_start)
    monkeypatch.setattr(lm, "switch_released", lambda _regged: True)
    monkeypatch.setattr(lm, "memory_problem", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(lm, "stable_samples", lambda *_a, **_k: (10_000, 10_000))
    monkeypatch.setattr(lm, "clear_port_state", lambda _mid: None)
    monkeypatch.setattr(lm, "record_active", lambda _mid: None)
    monkeypatch.setattr(lm, "record_active_multi", lambda *_a, **_k: None)
    monkeypatch.setattr(lm, "sync_gateway_multi",
                        lambda *_a, **_k: "synced")
    return stopped, started


# --- joint feasibility and unknown samples --------------------------------

def test_budget_block_names_the_ram_gap(lm):
    target = model("big", vram=10000, ram=10000)
    problem = lm.budget_block(target, 100, 100)
    assert problem and "system RAM" in problem and "Projected: 100" in problem


def test_memory_problem_reports_ram_and_vram_gaps(lm, monkeypatch):
    target = model("big", vram=10000, ram=10000)
    patch_samples(monkeypatch, lm, vram=100, ram=100)
    monkeypatch.setattr(lm, "read_reservations", lambda: ([], None))
    problem = lm.memory_problem(target)
    assert "system RAM" in problem, "RAM deficit must be named"
    assert "GPU is also short by" in problem, "the VRAM deficit is computed independently"
    assert lm.ram_short(problem)


def test_exact_fit_and_one_mib_short(lm, monkeypatch):
    target = model("exact", vram=10000, ram=1000)
    monkeypatch.setattr(lm, "read_reservations", lambda: ([], None))
    patch_samples(monkeypatch, lm, vram=10000 + lm.VRAM_RESERVE_MIB,
                  ram=1000 + lm.RAM_RESERVE_MIB)
    assert lm.memory_problem(target) is None
    patch_samples(monkeypatch, lm, vram=10000 + lm.VRAM_RESERVE_MIB - 1,
                  ram=1000 + lm.RAM_RESERVE_MIB)
    problem = lm.memory_problem(target)
    assert problem and "MiB VRAM" in problem and not lm.ram_short(problem)


def test_unknown_vram_sample_fails_closed(lm, monkeypatch):
    target = model("small")
    patch_samples(monkeypatch, lm, vram=None, ram=10_000_000)
    assert lm.memory_problem(target) == "cannot read free VRAM from nvidia-smi"


def test_unknown_ram_sample_is_not_zero(lm, monkeypatch):
    target = model("small", vram=1000, ram=1000)
    real_ram = lm.ram_available_mib
    patch_samples(monkeypatch, lm, vram=10_000_000, ram=None)
    problem = lm.memory_problem(target)
    assert problem and "unknown, not zero" in problem

    monkeypatch.setattr(lm, "ram_available_mib", real_ram)
    missing = types.SimpleNamespace(
        read_text=lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError()))
    monkeypatch.setattr(lm, "Path", lambda *_a, **_k: missing)
    assert real_ram() is None


def test_stable_samples_waits_for_agreement(lm, monkeypatch):
    pairs = [(100, 200), (120, 210), (120, 210)]
    state = {"i": 0, "ram": 0}

    def next_vram():
        state["vram"], state["ram"] = pairs[min(state["i"], len(pairs) - 1)]
        state["i"] += 1
        return state["vram"]

    monkeypatch.setattr(lm, "vram_free_mib", next_vram)
    monkeypatch.setattr(lm, "ram_available_mib", lambda: state["ram"])
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    assert lm.stable_samples(deadline_s=5) == (120, 210)
    assert state["i"] >= 3, "one differing read is not treated as stable"


def test_stable_samples_keeps_unknown_unknown(lm, monkeypatch):
    monkeypatch.setattr(lm, "vram_free_mib", lambda: None)
    monkeypatch.setattr(lm, "ram_available_mib", lambda: None)
    monkeypatch.setattr(lm.time, "sleep", lambda _s: None)
    assert lm.stable_samples(deadline_s=5) == (None, None)


# --- switch: feasibility before release -----------------------------------

def test_switch_refuses_when_outgoing_ram_is_unknown(lm, monkeypatch):
    regged = registry(model("inc", port=18080), model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"inc"})
    patch_samples(monkeypatch, lm, vram=100, ram=100,
                  gpu_credit=1000, ram_credit=None)
    stops = []
    monkeypatch.setattr(lm, "stop_and_wait",
                        lambda mid, *_a, **_k: stops.append(mid) or True)
    assert lm.cmd_switch(regged, "new", True, False) == 1
    assert stops == [], "nothing may be stopped on an unknown sample"


def test_switch_refuses_both_short_before_release(lm, monkeypatch):
    regged = registry(model("inc", port=18080), model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"inc"})
    patch_samples(monkeypatch, lm, vram=100, ram=100,
                  gpu_credit=1000, ram_credit=500)
    monkeypatch.setattr(lm, "read_reservations", lambda: ([], None))
    stops = []
    monkeypatch.setattr(lm, "stop_and_wait",
                        lambda mid, *_a, **_k: stops.append(mid) or True)
    monkeypatch.setattr(lm, "freevram_auto_stops",
                        lambda *_a, **_k: (_ for _ in ()).throw(
                            AssertionError("no VRAM-only recovery when RAM is short")))
    assert lm.cmd_switch(regged, "new", True, False, free_vram=True) == 1
    assert stops == []


def test_switch_rollback_after_release_on_unknown_ram(lm, monkeypatch):
    regged = registry(model("inc", port=18080), model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"inc"})
    patch_samples(monkeypatch, lm, vram=100, ram=100,
                  gpu_credit=20_000, ram_credit=20_000)
    monkeypatch.setattr(lm, "read_reservations", lambda: ([], None))
    stops = []

    def fake_stop(mid, *_a, **_k):
        stops.append(mid)
        return True

    monkeypatch.setattr(lm, "stop_and_wait", fake_stop)
    monkeypatch.setattr(lm, "switch_released", lambda _regged: True)
    # Pre-release fit passes; the post-release re-sample is unknown, so the
    # load must abort and restore instead of attempting it.
    answers = iter([None, "cannot read available system RAM from /proc/meminfo"])
    monkeypatch.setattr(lm, "memory_problem",
                        lambda *_a, **_k: next(answers, None))
    monkeypatch.setattr(lm, "cmd_start", lambda *_a, **_k: 0)
    monkeypatch.setattr(lm, "sync_gateway_multi", lambda *_a, **_k: "synced")
    monkeypatch.setattr(lm, "clear_port_state", lambda _mid: None)
    assert lm.cmd_switch(regged, "new", True, False) == 1
    assert stops == ["inc"], "the incumbent is stopped, then restored"


# --- replace / run-alone scope --------------------------------------------

def test_switch_with_replacing_stops_only_named_incumbent(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("b", port=18083),
                      model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "b"})
    patch_samples(monkeypatch, lm, vram=100, ram=100,
                  gpu_credit=20_000, ram_credit=20_000)
    stopped, started = patch_switch_success(monkeypatch, lm)
    rc = lm.cmd_switch(regged, "new", True, False, replacing=["a"])
    assert rc == 0
    assert stopped == ["a"], "an unselected resident must not be stopped"
    assert started == ["new"]


def test_replace_with_several_residents_needs_from(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("b", port=18083),
                      model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "b"})
    called = []
    monkeypatch.setattr(lm, "cmd_switch", lambda *_a, **_k: called.append(1) or 0)
    assert lm.cmd_replace(regged, "new", None, True, False) == 2
    assert called == []


def test_replace_forwards_the_selected_source(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("b", port=18083),
                      model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "b"})
    seen = {}

    def fake_switch(_regged, model_id, confirmed, dry_run, **kwargs):
        seen.update(model=model_id, confirmed=confirmed, **kwargs)
        return 0

    monkeypatch.setattr(lm, "cmd_switch", fake_switch)
    assert lm.cmd_replace(regged, "new", "b", True, False, fit=True) == 0
    assert seen["replacing"] == ["b"] and seen["fit"] is True


def test_replace_unknown_source_is_a_cli_error(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"a"})
    assert lm.cmd_replace(regged, "new", "nope", True, False) == 2


def test_run_alone_stops_every_other_resident(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("b", port=18083),
                      model("new", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "b"})
    patch_samples(monkeypatch, lm, vram=100, ram=100,
                  gpu_credit=20_000, ram_credit=20_000)
    stopped, started = patch_switch_success(monkeypatch, lm)
    assert lm.cmd_run_alone(regged, "new", True, False) == 0
    assert sorted(stopped) == ["a", "b"]
    assert started == ["new"]


def test_run_alone_with_resident_target_stops_only_the_others(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("keep", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "keep"})
    stopped = []
    monkeypatch.setattr(lm, "stop_and_wait",
                        lambda mid, *_a, **_k: stopped.append(mid) or True)
    monkeypatch.setattr(lm, "clear_port_state", lambda _mid: None)
    monkeypatch.setattr(lm, "record_active_multi", lambda *_a, **_k: None)
    monkeypatch.setattr(lm, "record_active", lambda _mid: None)
    monkeypatch.setattr(lm, "sync_gateway_multi", lambda *_a, **_k: "synced")
    assert lm.cmd_run_alone(regged, "keep", True, False) == 0
    assert stopped == ["a"]


def test_run_alone_needs_yes(lm, monkeypatch):
    regged = registry(model("a", port=18080), model("keep", port=18081))
    patch_incumbents(monkeypatch, lm, {"a", "keep"})
    stopped = []
    monkeypatch.setattr(lm, "stop_and_wait",
                        lambda mid, *_a, **_k: stopped.append(mid) or True)
    assert lm.cmd_run_alone(regged, "keep", False, False) == 1
    assert stopped == []


# --- no chat inside the paused transition window ---------------------------

def test_direct_engine_chat_warmup_is_gone(lm):
    assert not hasattr(lm, "warm_backend")
    assert not hasattr(lm, "gateway_settle"), \
        "a settle probe inside the pause window recreates the 30s/503 stall"


def test_start_never_chats_inside_the_paused_window(lm, monkeypatch):
    regged = registry(model("a", port=18080))
    monkeypatch.setattr(lm, "unit_active", lambda _model: False)
    monkeypatch.setattr(lm, "other_running", lambda _regged, _mid: [])
    monkeypatch.setattr(lm, "clear_port_state", lambda _mid: None)
    monkeypatch.setattr(lm, "foreign_listener", lambda _model: False)
    monkeypatch.setattr(lm, "memory_problem", lambda *_a, **_k: None)
    monkeypatch.setattr(lm, "wait_until_serving", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(lm, "record_active", lambda _mid: None)
    monkeypatch.setattr(lm, "sync_gateway_multi", lambda *_a, **_k: "synced")
    def fake_systemctl(*args, **_kwargs):
        # is-failed → 1 (not failed); start → 0.
        return types.SimpleNamespace(
            returncode=0 if args[:1] == ("start",) else 1,
            stdout="", stderr="")

    monkeypatch.setattr(lm, "systemctl", fake_systemctl)
    # The autouse fixture makes OPENER raise, so any chat/HTTP call fails here.
    assert lm.cmd_start(regged, "a", False) == 0


class FakeAdmission:
    """Minimal local-admit control: open -> paused -> resumed."""

    def __init__(self, order):
        self.order = order
        self.paused = False
        self.reason = None
        self.reachable = True

    def status(self):
        self.order.append("status")
        return {"paused": self.paused, "active_slots": 0, "queue": 0,
                "reachable": self.reachable, "reason": self.reason}

    def pause(self, reason):
        self.paused = True
        self.reason = reason
        self.order.append("pause")
        return {"ok": True, "reason": reason}

    def resume(self):
        self.paused = False
        self.reason = None
        self.order.append("resume")
        return {"ok": True}


class FakeGate:
    """In-process stand-in for the gpu_gate module."""

    class Busy(RuntimeError):
        pass

    def __init__(self, order, busy=False):
        self.order = order
        self.busy = busy

    def hold(self, purpose, wait_s=0.0):
        gate = self

        class _Hold:
            def __enter__(self):
                if gate.busy:
                    raise gate.Busy("GPU is busy with a render")
                gate.order.append(f"gate:{purpose}")
                return self

            def __exit__(self, *_exc):
                gate.order.append("gate-exit")
                return False

        return _Hold()


def forbidden(*_args, **_kwargs):
    raise AssertionError("must not be called here")


def patch_main_env(monkeypatch, lm, tmp_path, regged):
    (tmp_path / "models.json").write_text("{}")
    monkeypatch.setattr(lm, "STATE_DIR", tmp_path)
    monkeypatch.setattr(lm, "LOCK", tmp_path / "lock")
    monkeypatch.setattr(lm, "REGISTRY", tmp_path / "models.json")
    monkeypatch.setattr(lm, "manager_readable", lambda: True)
    monkeypatch.setattr(lm, "models", lambda: regged)
    monkeypatch.setattr(lm, "visual_block", lambda: None)


def patch_admission(monkeypatch, lm, admission):
    monkeypatch.setattr(lm, "admission_status", admission.status)
    monkeypatch.setattr(lm, "admission_pause", admission.pause)
    monkeypatch.setattr(lm, "admission_resume", admission.resume)


def test_guarded_transition_pauses_then_resumes_around_dispatch(lm, monkeypatch):
    order = []
    admission = FakeAdmission(order)
    gate = FakeGate(order)
    monkeypatch.setattr(lm, "gpu_gate", lambda: gate)
    patch_admission(monkeypatch, lm, admission)

    def dispatch():
        order.append("dispatch")
        assert admission.paused is True, "dispatch runs inside the pause window"
        return 0

    assert lm.guarded_transition(dispatch) == 0
    assert order == ["gate:model transition", "status", "pause", "status",
                     "dispatch", "status", "resume", "gate-exit"]


def test_guarded_transition_refuses_while_the_gate_is_held(lm, monkeypatch):
    order = []
    gate = FakeGate(order, busy=True)
    monkeypatch.setattr(lm, "gpu_gate", lambda: gate)
    monkeypatch.setattr(lm, "admission_status", forbidden)
    assert lm.guarded_transition(lambda: order.append("dispatch") or 0) == 1
    assert "dispatch" not in order


def test_main_resumes_admission_before_the_first_chat_probe(
        lm, monkeypatch, tmp_path):
    regged = registry(model("a", port=18080))
    order = []
    admission = FakeAdmission(order)
    patch_main_env(monkeypatch, lm, tmp_path, regged)
    monkeypatch.setattr(lm, "gpu_gate", lambda: FakeGate(order))
    patch_admission(monkeypatch, lm, admission)

    def fake_start(_regged, model_id, _dry_run, **_kwargs):
        order.append("dispatch")
        assert model_id == "a"
        assert admission.paused is True
        return 0

    monkeypatch.setattr(lm, "cmd_start", fake_start)
    probes = []

    def fake_probe(hint=""):
        order.append("probe")
        probes.append((hint, admission.paused))

    monkeypatch.setattr(lm, "report_gateway_readiness", fake_probe)
    assert lm.main(["start", "a"]) == 0
    assert order[-1] == "probe"
    assert order.index("resume") < order.index("probe")
    assert probes == [("a", False)], \
        "the single chat probe runs only after admission is resumed"


def test_boot_restore_takes_the_gpu_gate_without_admission(lm, monkeypatch, tmp_path):
    regged = registry(model("last", port=18080))
    order = []
    patch_main_env(monkeypatch, lm, tmp_path, regged)
    monkeypatch.setattr(lm, "gpu_gate", lambda: FakeGate(order))
    # Boot may run before local-admit exists: admission must not be touched.
    monkeypatch.setattr(lm, "admission_status", forbidden)
    monkeypatch.setattr(lm, "admission_pause", forbidden)
    monkeypatch.setattr(lm, "admission_resume", forbidden)
    monkeypatch.setattr(lm, "guarded_transition", forbidden)
    monkeypatch.setattr(lm, "report_gateway_readiness", forbidden)

    def fake_boot(_regged, _dry_run):
        order.append("dispatch")
        return 0

    monkeypatch.setattr(lm, "cmd_boot_restore", fake_boot)
    assert lm.main(["boot-restore"]) == 0
    assert order == ["gate:boot restore", "dispatch", "gate-exit"]


def test_queue_run_with_no_ticket_skips_gate_and_probe(lm, monkeypatch, tmp_path):
    regged = registry(model("a", port=18080))
    order = []
    patch_main_env(monkeypatch, lm, tmp_path, regged)
    monkeypatch.setattr(lm, "queue_has_pending", lambda: False)
    monkeypatch.setattr(lm, "gpu_gate", forbidden)
    monkeypatch.setattr(lm, "guarded_transition", forbidden)
    monkeypatch.setattr(lm, "report_gateway_readiness", forbidden)
    monkeypatch.setattr(lm, "admission_status", forbidden)
    monkeypatch.setattr(lm, "admission_pause", forbidden)
    monkeypatch.setattr(lm, "admission_resume", forbidden)
    monkeypatch.setattr(
        lm, "cmd_queue",
        lambda _regged, args, _confirmed, _dry: order.append(tuple(args)) or 0)
    assert lm.main(["queue", "run"]) == 0
    assert order == [("run",)]


def test_queue_run_with_a_ticket_is_gated_and_probed_after_resume(
        lm, monkeypatch, tmp_path):
    regged = registry(model("a", port=18080))
    order = []
    admission = FakeAdmission(order)
    patch_main_env(monkeypatch, lm, tmp_path, regged)
    monkeypatch.setattr(lm, "queue_has_pending", lambda: True)
    monkeypatch.setattr(lm, "gpu_gate", lambda: FakeGate(order))
    patch_admission(monkeypatch, lm, admission)
    monkeypatch.setattr(
        lm, "cmd_queue",
        lambda *_a, **_k: order.append("dispatch") or 0)
    probes = []
    monkeypatch.setattr(
        lm, "report_gateway_readiness",
        lambda hint="": order.append("probe") or probes.append(admission.paused))
    assert lm.main(["queue", "run"]) == 0
    assert "resume" in order and "probe" in order
    assert order.index("resume") < order.index("probe")
    assert probes == [False]


def test_queue_has_pending_is_read_only_and_fails_open(lm, monkeypatch):
    ticket = {"id": "t1", "status": "queued"}
    fake = types.SimpleNamespace(load=lambda: [ticket],
                                 next_ticket=lambda _rows: None)
    monkeypatch.setattr(lm, "queue_store", lambda: fake)
    assert lm.queue_has_pending() is False
    fake.next_ticket = lambda _rows: ticket
    assert lm.queue_has_pending() is True

    def broken():
        raise OSError("queue unreadable")

    monkeypatch.setattr(lm, "queue_store", broken)
    assert lm.queue_has_pending() is True, "unknown must use the normal gated path"


QUEUE_SRC = Path(__file__).resolve().parents[1] / "adaptive-inference/queued_jobs.py"


def load_checkout_queue():
    """The checkout's queue module, independent of the installed copy."""
    spec = importlib.util.spec_from_file_location(
        f"queued_jobs_checkout_{next(_counter)}", QUEUE_SRC)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def temp_queue_store(monkeypatch, lm, tmp_path):
    """Bind the controller's queue store to a throwaway queue file."""
    jobs = load_checkout_queue()
    path = tmp_path / "queue.json"
    store = types.SimpleNamespace(
        load=lambda: jobs.load(path),
        save=lambda rows: jobs.save(rows, path),
        expire=lambda rows, *a, **k: jobs.expire(rows, *a, **k),
        next_ticket=lambda rows, *a, **k: jobs.next_ticket(rows, *a, **k),
        add=lambda rows, *a, **k: jobs.add(rows, *a, **k),
        finish=lambda rows, *a, **k: jobs.finish(rows, *a, **k),
        mark_running=lambda rows, *a, **k: jobs.mark_running(rows, *a, **k),
        cancel=lambda rows, *a, **k: jobs.cancel(rows, *a, **k),
        summary=lambda rows, *a, **k: jobs.summary(rows, *a, **k),
    )
    monkeypatch.setattr(lm, "queue_store", lambda: store)
    return jobs, path


def test_queue_clear_cancels_queued_tickets_in_a_temp_queue(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path = temp_queue_store(monkeypatch, lm, tmp_path)
    rows, queued = jobs.add([], "m", "switch")
    rows, running_ticket = jobs.add(rows, "n", "add")
    rows = jobs.mark_running(rows, running_ticket["id"], os.getpid())
    jobs.save(rows, path)

    assert lm.cmd_queue({}, ["clear", queued["id"]], True, False) == 0
    after = {t["id"]: t for t in jobs.load(path)}
    assert after[queued["id"]]["status"] == "expired"
    assert after[queued["id"]]["detail"] == "cancelled by owner"
    assert after[running_ticket["id"]]["status"] == "running"
    assert "cancelled" in capsys.readouterr().out


def test_queue_clear_refuses_a_running_ticket_and_returns_nonzero(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path = temp_queue_store(monkeypatch, lm, tmp_path)
    rows, queued = jobs.add([], "m", "switch")
    rows, running_ticket = jobs.add(rows, "n", "add")
    rows = jobs.mark_running(rows, running_ticket["id"], os.getpid())
    jobs.save(rows, path)

    assert lm.cmd_queue({}, ["clear", running_ticket["id"]], True, False) == 1
    after = {t["id"]: t for t in jobs.load(path)}
    assert after[running_ticket["id"]]["status"] == "running"
    assert "mid-transition" in capsys.readouterr().out

    # --all still frees the queued one but reports the refused running one.
    assert lm.cmd_queue({}, ["clear", "--all"], True, False) == 1
    after = {t["id"]: t for t in jobs.load(path)}
    assert after[queued["id"]]["status"] == "expired"
    assert after[running_ticket["id"]]["status"] == "running"


def test_queue_clear_unknown_target_is_not_success(lm, monkeypatch, tmp_path):
    jobs, path = temp_queue_store(monkeypatch, lm, tmp_path)
    jobs.save([], path)
    assert lm.cmd_queue({}, ["clear", "nope"], True, False) == 1


def test_queue_clear_requires_yes(lm, monkeypatch, tmp_path):
    temp_queue_store(monkeypatch, lm, tmp_path)
    assert lm.cmd_queue({}, ["clear", "--all"], False, False) == 1


# --- queue run: no release on a guess -------------------------------------

class FakeClock:
    """Monotonic/clock stand-in so bounded waits never sleep for real."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        self.now += 1.0
        return self.now

    def sleep(self, _seconds):
        self.now += 1.0

    def time(self):
        return 1000.0 + self.now

    def strftime(self, *_a, **_k):
        return "test"


def queue_run_fixture(monkeypatch, lm, tmp_path, *, vram=1744, ram=1000):
    jobs, path = temp_queue_store(monkeypatch, lm, tmp_path)
    rows, ticket = jobs.add([], "target", "switch")
    jobs.save(rows, path)
    regged = registry(model("target", vram=vram, ram=ram))
    monkeypatch.setattr(lm, "visual_block", lambda: None)
    monkeypatch.setattr(lm, "time", FakeClock())
    monkeypatch.setattr(
        lm, "media_config",
        lambda: {"comfyui": "http://127.0.0.1:18188"})
    monkeypatch.setattr(lm, "other_running", lambda _regged, _mid: ["out"])
    monkeypatch.setattr(lm, "running", lambda _regged: ["out"])
    monkeypatch.setattr(lm, "observed_reclaimable_mib",
                        lambda _regged, _out: 0)
    monkeypatch.setattr(lm, "observed_reclaimable_ram_mib",
                        lambda _regged, _out: 0)
    admission = FakeAdmission([])
    patch_admission(monkeypatch, lm, admission)
    calls = {"unload": [], "switch": [], "idle": []}
    monkeypatch.setattr(
        lm, "unload_comfy",
        lambda url: calls["unload"].append(url) or ("freed", "models unloaded"))
    monkeypatch.setattr(lm, "release_idle_visual_servers",
                        lambda: calls["idle"].append("stop") or [])
    monkeypatch.setattr(
        lm, "cmd_switch",
        lambda _regged, mid, _c, _d: calls["switch"].append(mid) or 0)
    return jobs, path, ticket, regged, calls


def sample_sequence(monkeypatch, lm, values, *, ram=10_000_000):
    seq = iter(values)
    monkeypatch.setattr(lm, "vram_free_mib", lambda: next(seq, values[-1]))
    monkeypatch.setattr(lm, "ram_available_mib", lambda: ram)


def ticket_status(jobs, path, ticket_id):
    return {t["id"]: t for t in jobs.load(path)}[ticket_id]


def test_queue_run_waits_when_the_gpu_sample_is_unknown(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [None])
    assert lm.cmd_queue(regged, ["run"], True, False) == 4
    assert calls["unload"] == [] and calls["switch"] == []
    assert ticket_status(jobs, path, ticket["id"])["status"] == "queued"
    assert "unknown" in capsys.readouterr().out


def test_queue_run_waits_when_the_ram_sample_is_unknown(
        lm, monkeypatch, tmp_path):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    monkeypatch.setattr(lm, "vram_free_mib", lambda: 1000)
    monkeypatch.setattr(lm, "ram_available_mib", lambda: None)
    assert lm.cmd_queue(regged, ["run"], True, False) == 4
    assert calls["unload"] == [] and calls["switch"] == []
    assert ticket_status(jobs, path, ticket["id"])["status"] == "queued"


def test_queue_run_waits_when_outgoing_memory_is_unknown(
        lm, monkeypatch, tmp_path):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000])
    monkeypatch.setattr(lm, "observed_reclaimable_mib",
                        lambda _regged, _out: None)
    assert lm.cmd_queue(regged, ["run"], True, False) == 4
    assert calls["unload"] == [] and calls["switch"] == []
    assert ticket_status(jobs, path, ticket["id"])["status"] == "queued"


def test_queue_run_releases_nothing_when_the_switch_already_fits(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [10_000])
    assert lm.cmd_queue(regged, ["run"], True, False) == 0
    assert calls["unload"] == [], "no engine release when the switch fits"
    assert calls["switch"] == ["target"]
    assert ticket_status(jobs, path, ticket["id"])["status"] == "completed"
    assert "released" not in capsys.readouterr().out


def test_queue_run_does_not_release_for_a_ram_shortfall(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000], ram=100)
    monkeypatch.setattr(
        lm, "cmd_switch",
        lambda _regged, mid, _c, _d: calls["switch"].append(mid) or 1)
    assert lm.cmd_queue(regged, ["run"], True, False) == 1
    assert calls["unload"] == [], "freeing VRAM cannot repair a RAM deficit"
    out = capsys.readouterr().out
    assert "not releasing visual models" in out
    assert ticket_status(jobs, path, ticket["id"])["status"] == "failed"


def test_queue_run_does_not_release_for_a_gpu_reservation(
        lm, monkeypatch, tmp_path, capsys):
    queue_run_fixture(monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000])
    monkeypatch.setattr(
        lm, "read_reservations",
        lambda: ([{"active": True, "vram_mib": 5000, "ram_mib": 0}], None))
    regged = registry(model("target", vram=1744, ram=1000))
    monkeypatch.setattr(
        lm, "cmd_switch", lambda *_a, **_k: 1)
    assert lm.cmd_queue(regged, ["run"], True, False) == 1
    assert "not releasing visual models" in capsys.readouterr().out


def test_queue_run_skips_a_url_the_controller_does_not_verify(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000])
    monkeypatch.setattr(
        lm, "verified_media_urls",
        lambda: {"comfyui": "http://127.0.0.1:18199"})
    assert lm.cmd_queue(regged, ["run"], True, False) == 0
    assert calls["unload"] == [], "a mismatched URL is never released"
    out = capsys.readouterr().out
    assert "skipping comfyui" in out
    assert "not the controller-verified" in out


def test_queue_run_waits_when_controller_urls_are_unverified(
        lm, monkeypatch, tmp_path):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000])
    monkeypatch.setattr(lm, "verified_media_urls", lambda: None)
    assert lm.cmd_queue(regged, ["run"], True, False) == 4
    assert calls["unload"] == [] and calls["switch"] == []
    assert ticket_status(jobs, path, ticket["id"])["status"] == "queued"


def test_queue_run_only_claims_a_release_when_it_is_measured(
        lm, monkeypatch, tmp_path, capsys):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    # initial 1000, measured 3000 after the action, then stable 3000.
    sample_sequence(monkeypatch, lm, [1000, 3000, 3000, 3000])
    monkeypatch.setattr(
        lm, "verified_media_urls",
        lambda: {"comfyui": "http://127.0.0.1:18188"})
    assert lm.cmd_queue(regged, ["run"], True, False) == 0
    assert calls["unload"] == ["http://127.0.0.1:18188"]
    out = capsys.readouterr().out
    assert "released comfyui: models unloaded (+2000 MiB measured)" in out
    assert calls["idle"] == [], "the freed space was measured, no stop needed"


def test_queue_run_does_not_claim_an_unmeasured_release(
        lm, monkeypatch, tmp_path, capsys):
    queue_run_fixture(monkeypatch, lm, tmp_path)
    sample_sequence(monkeypatch, lm, [1000, 1000, 1000, 1000])
    monkeypatch.setattr(
        lm, "verified_media_urls",
        lambda: {"comfyui": "http://127.0.0.1:18188"})
    regged = registry(model("target", vram=1744, ram=1000))
    monkeypatch.setattr(lm, "cmd_switch", lambda *_a, **_k: 1)
    assert lm.cmd_queue(regged, ["run"], True, False) == 1
    out = capsys.readouterr().out
    assert "release not measured" in out
    assert "released comfyui" not in out


def test_queue_run_keeps_the_render_to_auto_load_wait(
        lm, monkeypatch, tmp_path):
    jobs, path, ticket, regged, calls = queue_run_fixture(
        monkeypatch, lm, tmp_path)
    monkeypatch.setattr(lm, "visual_block", lambda: "ComfyUI busy: wait for the render")
    sample_sequence(monkeypatch, lm, [10_000])
    assert lm.cmd_queue(regged, ["run"], True, False) == 4
    assert calls["unload"] == [] and calls["switch"] == []
    assert ticket_status(jobs, path, ticket["id"])["status"] == "queued"


# --- portable defaults and early CLI syntax -------------------------------

def test_defaults_follow_path_home(monkeypatch):
    monkeypatch.delenv("LOCAL_MODELS_JSON", raising=False)
    module = load_controller()
    home = Path.home()
    assert module.REGISTRY == home / ".config/local-models/models.json"
    assert module.BIFROST_CONFIG == home / ".local/share/bifrost-local/config.json"
    assert module.OPENCODE_CONFIG == home / ".config/opencode/opencode.json"
    assert module.OPENCODE_CONFIG_LINK == home / ".paradev/hooks/opencode/opencode.json"
    assert module.teams_config_path() == home / ".config/local-models/teams.json"
    assert "/home/fay" not in SRC.read_text(), "no hardcoded account path"


def test_env_registry_override_still_wins(monkeypatch, tmp_path):
    target = tmp_path / "models.json"
    monkeypatch.setenv("LOCAL_MODELS_JSON", str(target))
    module = load_controller()
    assert module.REGISTRY == target


def test_usage_lists_replace_and_run_alone(lm):
    text = lm.usage()
    assert "replace <id>" in text and "run-alone <id>" in text


def test_cli_reports_replace_syntax_early(capsys):
    module = load_controller()
    assert module.main(["replace", "target", "--from"]) == 2
    output = capsys.readouterr().out
    assert "usage:" in output and "--from needs a resident model id" in output


def test_cli_rejects_from_on_other_commands(capsys):
    module = load_controller()
    assert module.main(["switch", "target", "--from", "other"]) == 2
    assert "usage:" in capsys.readouterr().out


def test_cli_rejects_from_on_run_alone(capsys):
    module = load_controller()
    assert module.main(["run-alone", "target", "--from", "other"]) == 2
    assert "usage:" in capsys.readouterr().out

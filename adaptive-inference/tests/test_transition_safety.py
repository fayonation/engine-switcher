"""Reproduce the live switching failures without touching the user's services."""
import io
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from _isolation import ensure_isolated

BOX = ensure_isolated()
sys.path.insert(0, str(BOX.adaptive))
import visual_activity  # noqa: E402

cli = runpy.run_path(str(BOX.cli))
scope = cli["guarded_transition"].__globals__


class TransitionSafety(unittest.TestCase):
    def test_busy_race_reopens_own_pause(self):
        gate = dict(paused=False, active_slots=0, queue=0, reachable=True, reason=None)
        def pause(reason):
            gate.update(reason=reason, paused=True, active_slots=1)
            return {"ok": True, "reason": reason}
        resume = Mock(return_value={"ok": True})
        dispatch = Mock()
        with patch.dict(scope, admission_status=lambda: gate, admission_pause=pause,
                        admission_resume=resume), redirect_stdout(io.StringIO()):
            self.assertEqual(cli["guarded_transition"](dispatch), 1)
        dispatch.assert_not_called()
        resume.assert_called_once()

    def test_existing_pause_survives_failure(self):
        gate = dict(paused=True, active_slots=0, queue=0, reachable=True, reason="operator")
        resume = Mock()
        with patch.dict(scope, admission_status=lambda: gate, admission_resume=resume):
            with self.assertRaises(RuntimeError):
                cli["guarded_transition"](Mock(side_effect=RuntimeError))
        resume.assert_not_called()

    def test_inactive_alias_never_stops_primary(self):
        registry = {name: {"port": 18080, "unit": name} for name in ("primary", "other")}
        kill = Mock()
        with patch.dict(scope, unit_active_state=lambda _: "inactive", port_open=lambda _: True,
                        running=lambda _: ["primary"], read_port_state=lambda _: None,
                        force_free_model=kill), redirect_stdout(io.StringIO()):
            self.assertEqual(cli["cmd_stop"](registry, "other", True, False), 0)
        kill.assert_not_called()

    def test_busy_media_survives_unload_all(self):
        deep = Mock()
        with patch.dict(scope, running=lambda _: [], media_config=lambda: {"comfyui": "test"},
                        unload_comfy=lambda _: ("busy", "render"), log=Mock(),
                        last_active=lambda: None, deep_free_unknown=deep,
                        ram_available_mib=lambda: 100, vram_free_mib=lambda: 100,
                        read_active_document=lambda: {}), redirect_stdout(io.StringIO()):
            cli["cmd_stop_all"]({}, True, False)
        deep.assert_not_called()

    def test_busy_and_unavailable_visual_status(self):
        for state in ("busy", "unverified", "no active jobs"):
            info = {"comfy": {"label": "ComfyUI", "state": state}}
            with patch.object(visual_activity, "snapshot", return_value=info):
                self.assertEqual(bool(visual_activity.allocation_block()), state != "no active jobs")
        with patch.object(visual_activity, "snapshot", return_value=None):
            self.assertTrue(visual_activity.allocation_block())


if __name__ == "__main__":
    unittest.main()

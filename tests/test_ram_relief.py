import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaptive-inference"))
import ram_relief as relief


class Relief(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.addCleanup(tmp.cleanup)
        self.pending = Path(tmp.name) / "pending.json"
        self.loki = Mock()
        self.loki.preview.return_value = {"eligible": False, "reason": "busy"}
        self.loki.restore.return_value = True
        self.ctl = Mock(RAM_RESERVE_MIB=8192, VRAM_RESERVE_MIB=256, SWITCH_TOLERANCE_MIB=1024)
        self.ctl.unit_active.return_value = False
        self.ctl.unit_active_state.return_value = "inactive"
        self.ctl.other_running.return_value = []
        self.ctl.read_reservations.return_value = ([], None)
        self.ctl.reserved_totals.return_value = (0, 0)
        self.ctl.vram_free_mib.return_value = 15246
        self.ctl.ram_available_mib.return_value = 46792
        self.rows = {"qwen": dict(enabled=True, unit="unit", ram_mib=39000, vram_mib=14700)}
        self.switch = Mock(return_value=0)
        for item in (patch.dict(sys.modules, loki_relief=self.loki),
                     patch.object(relief, "PENDING", self.pending),
                     patch.object(relief.time, "sleep"),
                     patch.object(relief, "reclaim")):
            item.start()
            self.addCleanup(item.stop)

    def load(self, dry=False):
        return relief.make_room(self.ctl, self.rows, "qwen", self.switch, dry)

    def test_exact_logged_shortfall(self):
        def release(gap, read):
            self.assertEqual(gap(), 656)
            self.ctl.ram_available_mib.return_value += 700
        relief.reclaim.side_effect = release
        self.assertEqual(self.load(), 0)
        self.switch.assert_called_once_with()
        self.loki.pause.assert_not_called()

    def test_busy_or_ineffective_never_switches(self):
        self.assertEqual(self.load(), 1)
        self.switch.assert_not_called()
        self.loki.pause.assert_not_called()

    def test_no_reclaim_on_dry_run_or_unknown(self):
        self.assertEqual(self.load(True), 0)
        self.ctl.ram_available_mib.return_value = None
        self.assertEqual(self.load(), 1)
        relief.reclaim.assert_not_called()
        self.switch.assert_not_called()

    def test_reservations_still_protected(self):
        self.ctl.reserved_totals.return_value = (0, 512)
        self.assertEqual(self.load(), 1)
        self.switch.assert_not_called()
        self.ctl.reserved_totals.return_value = (1024, 0)
        self.assertEqual(self.load(), 1)
        relief.reclaim.assert_not_called()

    def test_failed_load_restores_loki_only_when_safe(self):
        self.loki.preview.return_value = {"eligible": True, "reclaim_mib": 5500}
        def pause():
            self.ctl.ram_available_mib.return_value += 5000
            return {"restart_mib": 11264}
        self.loki.pause.side_effect = pause
        self.switch.return_value = 1
        self.assertEqual(self.load(), 1)
        self.assertTrue(self.pending.exists())
        self.ctl.ram_available_mib.return_value = 10000
        relief.recover(self.ctl)
        self.loki.restore.assert_not_called()
        self.ctl.ram_available_mib.return_value = 22500
        relief.recover(self.ctl)
        relief.recover(self.ctl)
        self.loki.restore.assert_called_once()
        self.assertFalse(self.pending.exists())

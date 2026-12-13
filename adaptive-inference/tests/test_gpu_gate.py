"""One exclusive gate between model transitions and renders."""
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from _isolation import ensure_isolated

BOX = ensure_isolated()
sys.path.insert(0, str(BOX.adaptive))
import gpu_gate  # noqa: E402

# The module resolves its state from HOME at import. Point it at the throwaway
# sandbox explicitly so a direct run can never create the owner's real lock.
_GATE_TMP = tempfile.TemporaryDirectory(dir="/tmp/opencode")
_GATE_STATE = Path(_GATE_TMP.name)
gpu_gate.STATE = _GATE_STATE
gpu_gate.LOCK = _GATE_STATE / "gpu-gate.lock"
gpu_gate.INFO = _GATE_STATE / "gpu-gate.json"


class Gate(unittest.TestCase):
    def test_exclusive_and_released(self):
        with gpu_gate.hold("render:image"):
            with self.assertRaises(gpu_gate.Busy):
                with gpu_gate.hold("model transition"):
                    pass
            self.assertEqual(gpu_gate.holder()["purpose"], "render:image")
        self.assertIsNone(gpu_gate.holder())

    def test_waiter_gets_it_after_release(self):
        order = []

        def render():
            with gpu_gate.hold("render:video"):
                time.sleep(0.3)
                order.append("render")

        thread = threading.Thread(target=render)
        thread.start()
        time.sleep(0.05)
        with gpu_gate.hold("model transition", wait_s=5):
            order.append("switch")
        thread.join()
        self.assertEqual(order, ["render", "switch"])

    def test_dead_holder_does_not_wedge(self):
        self.assertIsNone(gpu_gate.holder())
        with gpu_gate.hold("render:image", wait_s=1):
            pass


if __name__ == "__main__":
    unittest.main()

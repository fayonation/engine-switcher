"""Deferred-load tickets: persistence, ordering, terminal transitions."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

from _isolation import ensure_isolated

BOX = ensure_isolated()
sys.path.insert(0, str(BOX.adaptive))
import queued_jobs as jobs  # noqa: E402


class Queue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.path = Path(self.tmp.name) / "queue.json"
        self.addCleanup(self.tmp.cleanup)

    def test_round_trip_and_private_mode(self):
        rows, ticket = jobs.add([], "m1", "switch", "interactive", "busy", now=1000.0)
        jobs.save(rows, self.path)
        self.assertEqual(os.stat(self.path).st_mode & 0o777, 0o600)
        loaded = jobs.load(self.path)
        self.assertEqual(loaded[0]["id"], ticket["id"])
        self.assertEqual(len(ticket["id"]), 12)

    def test_corrupt_file_is_empty_not_fatal(self):
        self.path.write_text("{not json")
        self.assertEqual(jobs.load(self.path), [])

    def test_dedup_and_priority_aging(self):
        rows, first = jobs.add([], "a", "switch", "background", now=1000.0)
        rows, again = jobs.add(rows, "a", "switch", "interactive", now=1001.0)
        self.assertEqual(first["id"], again["id"])
        rows, _ = jobs.add(rows, "b", "switch", "normal", now=1002.0)
        self.assertEqual(jobs.next_ticket(rows, 1003.0)["model"], "b")
        rows, _ = jobs.add(rows, "c", "add", "background", now=1003.0)
        # Equal aging: the higher base priority still wins the tie.
        self.assertEqual(jobs.next_ticket(rows, 2000.0)["model"], "b")

    def test_terminal_is_final_and_expiry(self):
        rows, ticket = jobs.add([], "m", "add", now=1000.0)
        rows = jobs.finish(rows, ticket["id"], True, "ok", now=1001.0)
        rows = jobs.finish(rows, ticket["id"], False, "late", now=1002.0)
        self.assertEqual(rows[0]["status"], "completed")
        self.assertEqual(jobs.summary(rows), [])
        rows, stale = jobs.add([], "s", "add", now=0.0)
        self.assertEqual(jobs.expire(rows, 10**9)[0]["status"], "expired")


class QueueRunSafety(unittest.TestCase):
    """The timer path keeps the ticket while a visual engine is busy."""

    def setUp(self):
        import runpy
        import time
        self.cli = runpy.run_path(str(BOX.cli))
        self.now = time.time()

    def test_busy_visual_waits_and_keeps_ticket(self):
        import contextlib
        import io
        from unittest.mock import patch
        rows, ticket = jobs.add([], "model-a", "switch", "interactive", "busy",
                                now=self.now)
        scope = self.cli["cmd_queue"].__globals__
        registry = {"model-a": {"id": "model-a", "enabled": True, "vram_mib": 100,
                                "ram_mib": 100, "unit": "u", "port": 1}}
        with patch.dict(scope, visual_block=lambda: "ComfyUI busy"), \
                patch.object(scope["queue_store"](), "load", lambda *a: rows), \
                patch.object(scope["queue_store"](), "save", lambda *a: None):
            with contextlib.redirect_stdout(io.StringIO()):
                rc = self.cli["cmd_queue"](registry, ["run"], True, False)
        self.assertEqual(rc, 4)
        self.assertEqual(jobs.next_ticket(rows, self.now)["id"], ticket["id"])


if __name__ == "__main__":
    unittest.main()

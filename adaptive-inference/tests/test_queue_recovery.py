"""Queue recovery safety: malformed files, honest cancel, crash reclaim.

These tests use temp files and the current process identity only; no model,
service or GPU action is taken.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _isolation import ensure_isolated

BOX = ensure_isolated()
sys.path.insert(0, str(BOX.adaptive))
import queued_jobs as jobs  # noqa: E402


class QueueFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.path = Path(self.tmp.name) / "queue.json"
        self.addCleanup(self.tmp.cleanup)

    def test_corrupt_json_is_quarantined_not_lost(self):
        self.path.write_text("{not json")
        self.assertEqual(jobs.load(self.path), [])
        self.assertFalse(self.path.exists())
        preserved = list(self.path.parent.glob("queue.json.corrupt-*"))
        self.assertEqual(len(preserved), 1)
        self.assertEqual(preserved[0].read_text(), "{not json")
        self.assertEqual(preserved[0].stat().st_mode & 0o777, 0o600)

    def test_wrong_outer_shape_is_quarantined(self):
        self.path.write_text(json.dumps({"schema": 1, "tickets": "nope"}))
        self.assertEqual(jobs.load(self.path), [])
        self.assertFalse(self.path.exists())
        self.assertEqual(len(list(self.path.parent.glob("queue.json.corrupt-*"))), 1)

    def test_missing_file_is_plain_empty(self):
        self.assertEqual(jobs.load(self.path), [])
        self.assertFalse(list(self.path.parent.glob("queue.json.corrupt-*")))

    def test_read_error_does_not_authorize_overwrite(self):
        self.path.write_text("unread")
        with patch.object(Path, "read_text", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                jobs.save(jobs.load(self.path), self.path)
        self.assertEqual(self.path.read_text(), "unread")

    def test_malformed_ticket_kept_for_recovery(self):
        self.path.write_text('[{"id":"a","model":"b","mode":[]}]')
        self.assertEqual(jobs.load(self.path), [])
        self.assertEqual(len(list(self.path.parent.glob("queue.json.corrupt-*"))), 1)

    def test_legacy_list_still_loads(self):
        row = {"id": "aaa", "model": "m", "mode": "switch",
               "priority": "normal", "status": "queued",
               "created": 1000.0, "expires": 9999.0}
        self.path.write_text(json.dumps([row]))
        self.assertEqual([r["id"] for r in jobs.load(self.path)], ["aaa"])

    def test_save_round_trip_preserves_runner_identity(self):
        rows, _ = jobs.add([], "m", "switch", now=1000.0)
        rows = jobs.mark_running(rows, rows[0]["id"], pid=os.getpid(), now=1001.0)
        jobs.save(rows, self.path)
        loaded = jobs.load(self.path)
        self.assertEqual(loaded[0]["runner"], os.getpid())
        self.assertEqual(loaded[0]["runner_start"], jobs.proc_start(os.getpid()))
        self.assertEqual(loaded[0]["runner_boot"], jobs.boot_id())


class CancelTests(unittest.TestCase):
    def _rows(self):
        rows, queued = jobs.add([], "queued-model", "switch", now=1000.0)
        rows, running = jobs.add(rows, "running-model", "add", now=1000.0)
        rows = jobs.mark_running(rows, running["id"], pid=os.getpid(), now=1001.0)
        rows, done = jobs.add(rows, "done-model", "add", now=1000.0)
        rows = jobs.finish(rows, done["id"], True, "done", now=1002.0)
        return rows, queued["id"], running["id"]

    def test_cancel_only_queued_and_reports_running(self):
        rows, queued_id, running_id = self._rows()
        rows, cancelled, running = jobs.cancel(rows, now=1003.0)
        self.assertEqual(cancelled, [queued_id])
        self.assertEqual(running, [running_id])
        by_id = {t["id"]: t for t in rows}
        self.assertEqual(by_id[queued_id]["status"], "expired")
        self.assertEqual(by_id[queued_id]["detail"], "cancelled by owner")
        self.assertEqual(by_id[running_id]["status"], "running")
        self.assertEqual(by_id[running_id]["detail"], "started")

    def test_cancel_specific_queued_ticket(self):
        rows, ticket = jobs.add([], "m", "switch", now=1000.0)
        rows, cancelled, running = jobs.cancel(rows, ticket["id"], now=1001.0)
        self.assertEqual(cancelled, [ticket["id"]])
        self.assertEqual(running, [])
        self.assertEqual(rows[0]["status"], "expired")
        self.assertEqual(rows[0]["detail"], "cancelled by owner")

    def test_cancel_unknown_id_changes_nothing(self):
        rows, ticket = jobs.add([], "m", "switch", now=1000.0)
        rows, cancelled, running = jobs.cancel(rows, "missing", now=1001.0)
        self.assertEqual((cancelled, running), ([], []))
        self.assertEqual(rows[0]["status"], "queued")


class RunningReclaimTests(unittest.TestCase):
    def setUp(self):
        self.self_pid = os.getpid()
        self.self_start = jobs.proc_start(self.self_pid)
        if self.self_start is None:
            self.skipTest("cannot read own /proc start time")

    def running_ticket(self, **overrides):
        base = {"id": "run-1", "model": "m", "mode": "switch",
                "priority": "normal", "note": "", "status": "running",
                "created": 1000.0, "expires": 1000.0 + jobs.TTL_S,
                "finished": None, "started": 1000.0, "detail": "started"}
        base.update(overrides)
        return base

    def test_mark_running_records_verifiable_identity(self):
        rows, ticket = jobs.add([], "m", "switch", now=1000.0)
        rows = jobs.mark_running(rows, ticket["id"], pid=self.self_pid, now=1001.0)
        row = rows[0]
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["runner"], self.self_pid)
        self.assertEqual(row["runner_start"], self.self_start)
        self.assertEqual(row["runner_boot"], jobs.boot_id())
        self.assertEqual(row["started"], 1001.0)

    def test_live_runner_survives_grace_then_expires_on_ttl(self):
        rows = [self.running_ticket(runner=self.self_pid,
                                    runner_start=self.self_start,
                                    runner_boot=jobs.boot_id())]
        fresh = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S + 1)
        self.assertEqual(fresh[0]["status"], "running")
        late = jobs.expire(rows, now=1000.0 + jobs.RUNNING_TTL_S + 1)
        self.assertEqual(late[0]["status"], "failed")
        self.assertIn("lease expired", late[0]["detail"])

    def test_dead_runner_reclaimed_after_grace(self):
        rows = [self.running_ticket(runner=2**31 - 1)]
        early = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S - 1)
        self.assertEqual(early[0]["status"], "running")
        late = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(late[0]["status"], "failed")
        self.assertIn("not replayed", late[0]["detail"])

    def test_reused_pid_is_not_treated_as_the_runner(self):
        # The pid is alive (it is this process) but its start time differs, so
        # this is a different process that reused the number.
        rows = [self.running_ticket(runner=self.self_pid,
                                    runner_start=self.self_start - 1,
                                    runner_boot=jobs.boot_id())]
        result = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(result[0]["status"], "failed")

    def test_large_kernel_tick_identity_is_still_compared(self):
        # A long-uptime host can exceed 1e10 ticks. That must not be read as
        # "unknown" and downgraded to the slow TTL path.
        rows = [self.running_ticket(runner=self.self_pid,
                                    runner_start=20_000_000_000,
                                    runner_boot=jobs.boot_id())]
        result = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(result[0]["status"], "failed")

    def test_boot_change_invalidates_every_recorded_pid(self):
        rows = [self.running_ticket(runner=self.self_pid,
                                    runner_start=self.self_start,
                                    runner_boot="previous-boot")]
        with patch.object(jobs, "boot_id", lambda: "current-boot"):
            result = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(result[0]["status"], "failed")

    def test_missing_identity_waits_for_ttl(self):
        rows = [self.running_ticket()]  # legacy ticket: no runner fields
        early = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S + 1)
        self.assertEqual(early[0]["status"], "running")
        late = jobs.expire(rows, now=1000.0 + jobs.RUNNING_TTL_S + 1)
        self.assertEqual(late[0]["status"], "failed")

    def test_reclaimed_ticket_is_not_replayed(self):
        rows = [self.running_ticket(runner=2**31 - 1)]
        rows = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(rows[0]["status"], "failed")
        self.assertNotEqual(rows[0]["status"], "queued")
        self.assertEqual(jobs.active(rows, now=2000.0), [])
        after_finish = jobs.finish(rows, "run-1", True, "late", now=2001.0)
        self.assertEqual(after_finish[0]["status"], "failed")

    def test_add_unblocks_after_a_dead_runner(self):
        rows, first = jobs.add([], "m", "switch", now=1000.0)
        rows = jobs.mark_running(rows, first["id"], pid=2**31 - 1, now=1000.0)
        rows, second = jobs.add(rows, "m", "switch", "normal",
                                "retry", now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(second["status"], "queued")
        by_id = {t["id"]: t for t in rows}
        self.assertEqual(by_id[first["id"]]["status"], "failed")

    def test_add_still_dedupes_a_live_runner(self):
        rows, first = jobs.add([], "m", "switch", now=1000.0)
        rows = jobs.mark_running(rows, first["id"], pid=self.self_pid, now=1000.0)
        rows, again = jobs.add(rows, "m", "switch", "normal",
                               "duplicate", now=1000.0 + jobs.RUNNING_GRACE_S)
        self.assertEqual(again["id"], first["id"])
        self.assertEqual(len(rows), 1)

    def test_queued_cancel_and_reclaim_are_independent(self):
        rows, queued = jobs.add([], "a", "switch", now=1000.0)
        rows, running = jobs.add(rows, "b", "add", now=1000.0)
        rows = jobs.mark_running(rows, running["id"], pid=2**31 - 1, now=1000.0)
        rows, cancelled, refused = jobs.cancel(rows, now=1000.0)
        self.assertEqual(cancelled, [queued["id"]])
        self.assertEqual(refused, [running["id"]])
        rows = jobs.expire(rows, now=1000.0 + jobs.RUNNING_GRACE_S)
        by_id = {t["id"]: t for t in rows}
        self.assertEqual(by_id[queued["id"]]["status"], "expired")
        self.assertEqual(by_id[running["id"]]["status"], "failed")


if __name__ == "__main__":
    unittest.main()

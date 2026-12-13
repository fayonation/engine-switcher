#!/usr/bin/env python3
"""Manual reservation tests (T12), with temp files and patched boundaries."""
import contextlib
import importlib.machinery
import importlib.util
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from _isolation import ensure_isolated

CLI = ensure_isolated().cli


def load_cli():
    loader = importlib.machinery.SourceFileLoader("local_model_reservations", str(CLI))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


class ReservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cli = load_cli()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir="/tmp/opencode")
        self.path = Path(self.tmp.name) / "reservations.json"
        self.addCleanup(self.tmp.cleanup)

    def reserve(self, **overrides):
        now = time.time()
        item = {"id": "res-1", "owner": "owner", "type": "manual",
                "vram_mib": 4000, "ram_mib": 2000,
                "until": "2026-12-06T22:30:00Z", "until_ts": now + 600,
                "reason": "test", "created": "2026-12-06T22:00:00Z"}
        item.update(overrides)
        return item

    def test_missing_file_is_empty(self):
        rows, error = self.cli.read_reservations(self.path)
        self.assertEqual(rows, [])
        self.assertIsNone(error)

    def test_round_trip_and_expiry(self):
        self.cli.write_reservations([self.reserve(),
                                     self.reserve(id="res-old", until_ts=time.time() - 1)],
                                    self.path)
        rows, error = self.cli.read_reservations(self.path)
        self.assertIsNone(error)
        active = self.cli.active_reservations(rows)
        self.assertEqual([row["id"] for row in active], ["res-1"])
        self.assertEqual(self.cli.reserved_totals(active), (4000, 2000))

    def test_unreadable_is_an_error(self):
        self.path.write_text("{not json")
        rows, error = self.cli.read_reservations(self.path)
        self.assertEqual(rows, [])
        self.assertEqual(error, "reservations_unreadable")

    def test_parse_until(self):
        ts, text = self.cli._parse_until({"--minutes": "5"})
        self.assertGreater(ts, time.time())
        self.assertTrue(text.endswith("Z"))
        with self.assertRaises(ValueError):
            self.cli._parse_until({"--minutes": "0"})
        with self.assertRaises(ValueError):
            self.cli._parse_until({"--minutes": "5", "--until": "2030-01-01T00:00:00Z"})
        with self.assertRaises(ValueError):
            self.cli._parse_until({"--until": "2020-01-01T00:00:00Z"})

    def test_add_dry_run_writes_nothing(self):
        with patch.object(self.cli, "RESERVATIONS", self.path):
            code = self.cli.cmd_reserve({}, ["add", "--vram", "1000",
                                             "--minutes", "5", "--reason", "x"],
                                        False, True)
        self.assertEqual(code, 0)
        self.assertFalse(self.path.exists())

    def test_add_list_remove(self):
        with patch.object(self.cli, "RESERVATIONS", self.path):
            code = self.cli.cmd_reserve({}, ["add", "--vram", "1000",
                                             "--ram", "500", "--minutes", "5",
                                             "--reason", "smoke"], False, False)
            self.assertEqual(code, 0)
            rows, error = self.cli.read_reservations(self.path)
            self.assertIsNone(error)
            self.assertEqual(len(rows), 1)
            rid = rows[0]["id"]
            self.assertEqual(self.cli.cmd_reserve({}, ["remove", rid], False, False), 1)
            self.assertEqual(self.cli.cmd_reserve({}, ["remove", rid], True, False), 0)
            self.assertEqual(self.cli.read_reservations(self.path)[0], [])

    def test_capacity_subtracts_reservations(self):
        cli = self.cli
        cli.write_reservations([self.reserve()], self.path)
        regged = {"m": {"id": "m", "unit": "local-model@m.service", "port": 18080,
                        "engine": "llama.cpp", "vram_mib": 1000, "ram_mib": 1000,
                        "enabled": True, "label": "m"}}
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(cli, "RESERVATIONS", self.path))
            stack.enter_context(patch.object(
                cli, "gpu_memory",
                lambda: {"total_mib": 16303, "used_mib": 9000, "free_mib": 7000}))
            stack.enter_context(patch.object(
                cli, "ram_memory",
                lambda: {"total_mib": 63665, "available_mib": 10000}))
            stack.enter_context(patch.object(cli, "status_units", lambda r: {}))
            stack.enter_context(patch.object(cli, "foreign_gpu_holders", lambda r: []))
            stack.enter_context(patch.object(cli, "health_ok", lambda p: True))
            stack.enter_context(patch.object(cli, "port_open", lambda p: False))
            stack.enter_context(patch.object(cli, "read_team_state", lambda: {}))
            stack.enter_context(patch.object(cli, "served_model", lambda p=18080: None))
            stack.enter_context(patch.object(cli, "model_health_ok", lambda m: True))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = cli.cmd_capacity(regged, json_mode=True)
        self.assertEqual(code, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["reserved"], {"vram_mib": 4000, "ram_mib": 2000})
        self.assertEqual(data["effective_free_mib"], 3000)
        self.assertEqual(data["effective_available_mib"], 8000)


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""The client's pause/resume/status subcommands (no live service needed)."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import io
import json
import subprocess
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import admit.client_cli as client


class ClientCliTests(unittest.TestCase):
    def invoke(self, argv, payload, status=200):
        output = io.StringIO()
        with patch.object(client, "call", return_value=(status, payload)) as call:
            with redirect_stdout(output):
                code = client.main(argv)
        return code, json.loads(output.getvalue()), call.call_args

    def test_pause_sends_reason_and_prints_payload(self):
        payload = {"ok": True, "paused": True, "reason": "maintenance"}
        code, printed, invocation = self.invoke(
            ["pause", "--reason", "maintenance"], payload
        )
        self.assertEqual(code, 0)
        self.assertEqual(printed, payload)
        self.assertEqual(invocation.args, ("POST", "/pause", {"reason": "maintenance"}))

    def test_pause_without_reason_sends_no_body(self):
        payload = {"ok": True, "paused": True, "reason": "manual_pause"}
        code, printed, invocation = self.invoke(["pause"], payload)
        self.assertEqual(code, 0)
        self.assertEqual(printed, payload)
        self.assertEqual(invocation.args, ("POST", "/pause", {}))

    def test_resume_uses_resume_endpoint(self):
        payload = {"ok": True, "paused": False, "reason": None}
        code, printed, invocation = self.invoke(["resume"], payload)
        self.assertEqual(code, 0)
        self.assertEqual(printed, payload)
        self.assertEqual(invocation.args, ("POST", "/resume", {}))

    def test_status_uses_status_endpoint_and_metrics_keeps_its_own(self):
        status_payload = {"ok": True, "paused": False, "floor_cap": 2}
        code, printed, invocation = self.invoke(["status"], status_payload)
        self.assertEqual(code, 0)
        self.assertEqual(printed, status_payload)
        self.assertEqual(invocation.args, ("GET", "/status"))
        metrics_payload = {"streams": {"active_count": 0}}
        code, printed, invocation = self.invoke(["metrics"], metrics_payload)
        self.assertEqual(code, 0)
        self.assertEqual(printed, metrics_payload)
        self.assertEqual(invocation.args, ("GET", "/metrics"))

    def test_non_200_exit_code_is_preserved(self):
        error = {"error": {"code": "auth_required"}}
        code, printed, invocation = self.invoke(
            ["pause"], error, status=401
        )
        self.assertEqual(code, 1)
        self.assertEqual(printed, error)
        self.assertEqual(invocation.args, ("POST", "/pause", {}))

    def test_installed_entry_point_offers_new_commands(self):
        binary = Path.home() / ".local/bin/local-admit-client"
        if not binary.exists():
            self.skipTest("client entry point is not installed")
        result = subprocess.run(
            [str(binary), "--help"], capture_output=True, text=True, timeout=10
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in ("pause", "resume", "status", "metrics"):
            self.assertIn(command, result.stdout)


if __name__ == "__main__":
    unittest.main()

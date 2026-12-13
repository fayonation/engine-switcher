"""Fail-closed control token handling for the production CLI.

Regression for the release blocker where a missing token file started the
control API with ``auth=none``.  ``local-admit`` now refuses to run ``--check``
or serve unless the token exists and passes the 0600/0700/16-char checks.
Isolated fixtures keep an explicit opt-out through ``required=False``.
"""

import contextlib
import io
import json
import os
import pathlib
import sys
import tempfile
import unittest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from admit import cli
from admit.server import (
    ConfigError,
    LocalAdmitService,
    ServiceConfig,
    load_control_token,
)
from admit.tests.support.fakes import GateHarness


def run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTokenFailClosedTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="admit-token-")
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.token = self.root / "admit.token"

    def _write(self, value="t" * 32, mode=0o600):
        self.token.write_text(value, encoding="utf-8")
        os.chmod(self.token, mode)

    def test_missing_token_fails_check(self):
        code, out, err = run_cli(["--check", "--token-file", str(self.token)])
        self.assertEqual(code, 2)
        self.assertIn("missing", err)
        self.assertEqual(out, "")

    def test_missing_token_fails_before_serving(self):
        # The CLI pre-check runs before the service binds any port.
        code, _out, err = run_cli([
            "--token-file", str(self.token),
            "--inference-port", "0", "--control-port", "0",
        ])
        self.assertEqual(code, 2)
        self.assertIn("missing", err)

    def test_world_readable_token_fails_check(self):
        self._write(mode=0o644)
        code, _out, err = run_cli(["--check", "--token-file", str(self.token)])
        self.assertEqual(code, 2)
        self.assertIn("0600", err)

    def test_short_token_fails_check(self):
        self._write(value="short")
        code, _out, err = run_cli(["--check", "--token-file", str(self.token)])
        self.assertEqual(code, 2)
        self.assertIn("too short", err)

    def test_symlink_token_fails_check(self):
        target = self.root / "real.token"
        target.write_text("t" * 32, encoding="utf-8")
        os.chmod(target, 0o600)
        self.token.symlink_to(target)
        code, _out, err = run_cli(["--check", "--token-file", str(self.token)])
        self.assertEqual(code, 2)
        self.assertIn("symlink", err)

    def test_valid_token_check_reports_token_auth(self):
        self._write()
        code, out, _err = run_cli(["--check", "--token-file", str(self.token)])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["auth"], "token")


class LoaderPolicyTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="admit-token-")
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.token = self.root / "admit.token"

    def test_missing_token_is_strict_by_default(self):
        with self.assertRaises(ConfigError):
            load_control_token(self.token)

    def test_explicit_fixture_opt_out_returns_none(self):
        self.assertIsNone(load_control_token(self.token, required=False))

    def test_invalid_token_fails_even_when_not_required(self):
        self.token.write_text("t" * 32, encoding="utf-8")
        os.chmod(self.token, 0o644)
        with self.assertRaises(ConfigError):
            load_control_token(self.token, required=False)


class ServiceConstructionTokenTests(unittest.TestCase):
    """The token is validated at construction, closing the CLI-check race."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="admit-token-")
        self.addCleanup(self._tmp.cleanup)
        self.root = pathlib.Path(self._tmp.name)
        os.chmod(self.root, 0o700)
        self.token = self.root / "admit.token"
        self.config = ServiceConfig(
            inference_port=0, control_port=0, token_file=str(self.token)
        )

    def test_default_construction_refuses_missing_token(self):
        with self.assertRaises(ConfigError):
            LocalAdmitService(self.config)

    def test_default_construction_refuses_invalid_token(self):
        self.token.write_text("t" * 32, encoding="utf-8")
        os.chmod(self.token, 0o644)
        with self.assertRaises(ConfigError):
            LocalAdmitService(self.config)

    def test_explicit_test_opt_out_allows_missing_token(self):
        service = LocalAdmitService(self.config, allow_insecure_no_token=True)
        self.assertIsNone(service.token)

    def test_opt_out_never_excuses_invalid_token(self):
        self.token.write_text("t" * 32, encoding="utf-8")
        os.chmod(self.token, 0o644)
        with self.assertRaises(ConfigError):
            LocalAdmitService(self.config, allow_insecure_no_token=True)

    def test_cli_exposes_no_no_token_opt_out(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli.build_parser().parse_args(["--allow-insecure-no-token"])


class FixtureServerTokenTests(unittest.TestCase):
    def test_token_fixture_rejects_anonymous_control(self):
        harness = GateHarness()
        self.addCleanup(harness.close)
        anonymous = harness.control("GET", "/status", token="")
        self.assertEqual(anonymous["status"], 401, anonymous["body"])
        self.assertEqual(anonymous["json"]["error"]["code"], "auth_required")
        authenticated = harness.control("GET", "/status")
        self.assertEqual(authenticated["status"], 200, authenticated["body"])


if __name__ == "__main__":
    unittest.main()

#!/usr/bin/env python3
"""Run the checkout's adaptive-inference tests against an isolated sandbox.

The tests are legacy: they were written for a deployed install and resolve
``~/.local/bin/local-model`` and ``~/.agents/scripts/adaptive-inference``.  This
runner stages the checkout exactly like that deployment in a throwaway HOME
under ``/tmp/opencode`` and runs the tests with that HOME, so the real home,
registry, state, network, GPU, systemd units and installed app are never used.

Staging (per the project rule):
  * ``src/*.py`` -> ``$HOME/.local/bin/<name>`` without the ``.py`` suffix,
    except ``local_model_profiles.py``, which stays a module;
  * ``adaptive-inference/`` -> ``$HOME/.agents/scripts/adaptive-inference``.

Usage::

    scripts/test-isolated.py                  # discover every test
    scripts/test-isolated.py --keep           # keep the sandbox for inspection
    scripts/test-isolated.py test_teams       # one module
    scripts/test-isolated.py test_capacity.CapacityTests.test_normal_snapshot
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = REPO_ROOT / "adaptive-inference/tests"
sys.dont_write_bytecode = True
sys.path.insert(0, str(TESTS_DIR))

from _isolation import build_sandbox, sandbox_env  # noqa: E402


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "tests", nargs="*",
        help="unittest names; omit to discover every test_*.py module")
    parser.add_argument(
        "--pattern", default="test_*.py",
        help="discovery pattern (default: test_*.py)")
    parser.add_argument(
        "--keep", action="store_true",
        help="keep the sandbox directory and print its path")
    parser.add_argument(
        "--root", type=Path, default=None,
        help="create a temporary sandbox inside this directory")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    box = build_sandbox(args.root)
    env = sandbox_env(box)
    if args.tests:
        command = [sys.executable, "-B", "-m", "unittest", "-v", *args.tests]
        cwd = TESTS_DIR
    else:
        command = [
            sys.executable, "-B", "-m", "unittest", "discover", "-v",
            "-s", str(TESTS_DIR), "-t", str(TESTS_DIR),
            "-p", args.pattern,
        ]
        cwd = REPO_ROOT

    print(f"isolated HOME: {box.home}")
    print(f"sandbox root : {box.root}")
    print(f"tests        : {TESTS_DIR}")
    sys.stdout.flush()
    try:
        return subprocess.run(command, cwd=str(cwd), env=env,
                              check=False).returncode
    finally:
        if args.keep:
            print(f"kept sandbox : {box.root}")
        else:
            shutil.rmtree(box.root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())

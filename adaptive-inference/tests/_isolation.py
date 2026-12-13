"""Checkout-safe isolation for the legacy adaptive-inference tests.

These tests were originally written against a deployed install (``~/.local/bin``
and ``~/.agents/scripts/adaptive-inference``).  Running them unmodified on a
developer machine can read the owner's real registry, write real state, or call
the installed app.  This module resolves every path through a throwaway sandbox
under ``/tmp/opencode`` whose layout matches the deployed one:

    <sandbox>/home/.local/bin/<name>        src/*.py without the .py suffix,
    <sandbox>/home/.local/bin/local_model_profiles.py   (kept as a module)
    <sandbox>/home/.agents/scripts/adaptive-inference/  the adaptive tree
    <sandbox>/home/.config/local-models/                 fixture registry/teams

Setting ``ENGINE_SWITCHER_SANDBOX`` to an existing sandbox reuses it (the
isolated runner does this).  Otherwise one is built and activated in-process,
so a direct ``python -m unittest`` is just as safe as the runner.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.dont_write_bytecode = True

TESTS_DIR = Path(__file__).resolve().parent
ADAPTIVE_SOURCE = TESTS_DIR.parent
REPO_ROOT = ADAPTIVE_SOURCE.parent
SRC_DIR = REPO_ROOT / "src"
FIXTURES = TESTS_DIR / "fixtures"
SCRATCH = Path("/tmp/opencode")
SANDBOX_ENV = "ENGINE_SWITCHER_SANDBOX"

_EMPTY_REGISTRY = {"version": 1, "models": []}


def _ignore(directory: str, names: list[str]) -> set[str]:
    return {name for name in names
            if name == "__pycache__" or name.endswith(".pyc")}


@dataclass(frozen=True)
class Sandbox:
    root: Path
    home: Path
    bin_dir: Path
    adaptive: Path
    config: Path
    state: Path

    @property
    def cli(self) -> Path:
        return self.bin_dir / "local-model"

    @property
    def teams_bin(self) -> Path:
        return self.bin_dir / "local-model-teams"

    @property
    def tray_bin(self) -> Path:
        return self.bin_dir / "local-model-tray"

    @property
    def teams_fixture(self) -> Path:
        return self.config / "teams.json"


def _paths(root: Path) -> Sandbox:
    home = root / "home"
    return Sandbox(
        root=root,
        home=home,
        bin_dir=home / ".local/bin",
        adaptive=home / ".agents/scripts/adaptive-inference",
        config=home / ".config/local-models",
        state=home / ".local/state/local-model",
    )


def build_sandbox(root: Path | None = None) -> Sandbox:
    """Stage ``src`` and ``adaptive-inference`` into a fresh sandbox."""
    parent = SCRATCH if root is None else Path(root).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    # Cleanup may only remove a directory we created, never a caller's path.
    root = Path(tempfile.mkdtemp(prefix="engine-switcher-iso-", dir=parent))
    box = _paths(root)

    for directory in (box.bin_dir, box.config, box.state, box.adaptive,
                      box.home / ".cache", box.home / ".local/share",
                      box.home / ".config", box.home / ".run"):
        directory.mkdir(parents=True, exist_ok=True)
    (box.home / ".run").chmod(0o700)

    for source in sorted(SRC_DIR.glob("*.py")):
        name = (source.name if source.name == "local_model_profiles.py"
                else source.stem)
        target = box.bin_dir / name
        shutil.copy2(source, target)
        target.chmod(0o755)

    if box.adaptive.exists():
        shutil.rmtree(box.adaptive)
    shutil.copytree(ADAPTIVE_SOURCE, box.adaptive, ignore=_ignore)

    (box.config / "models.json").write_text(
        json.dumps(_EMPTY_REGISTRY) + "\n", encoding="utf-8")
    (box.config / "team-state.json").write_text("{}\n", encoding="utf-8")
    # teamflow/runner.py reads a backend key at import. Stage a throwaway value
    # so the import never reaches the owner's credential store.
    key_dir = box.home / ".local/share/bifrost-local/app-keys"
    key_dir.mkdir(parents=True, exist_ok=True)
    (key_dir / "opencode-local-llama.key").write_text(
        "sandbox-test-key\n", encoding="utf-8")
    fixture = FIXTURES / "teams.json"
    if not fixture.exists():
        raise FileNotFoundError(f"missing teams fixture: {fixture}")
    shutil.copy2(fixture, box.config / "teams.json")
    return box


def sandbox_env(box: Sandbox, base: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for a sandboxed test process (never the installed app)."""
    env = dict(os.environ if base is None else base)
    env.update({
        "HOME": str(box.home),
        "XDG_CONFIG_HOME": str(box.home / ".config"),
        "XDG_STATE_HOME": str(box.home / ".local/state"),
        "XDG_CACHE_HOME": str(box.home / ".cache"),
        "XDG_DATA_HOME": str(box.home / ".local/share"),
        "XDG_RUNTIME_DIR": str(box.home / ".run"),
        "TMPDIR": str(SCRATCH),
        "LOCAL_MODELS_JSON": str(box.config / "models.json"),
        "LOCAL_MODEL_TEAMS_JSON": str(box.teams_fixture),
        "LOCAL_MODEL_TEAM_STATE_JSON": str(box.config / "team-state.json"),
        "LOCAL_MODEL_PATH": str(box.cli),
        "LOCAL_MODEL_TEAMS_BIN": str(box.teams_bin),
        "LOCAL_MODEL_TRAY_BIN": str(box.tray_bin),
        "ADAPTIVE_INFERENCE_ROOT": str(box.adaptive),
        SANDBOX_ENV: str(box.root),
        "PYTHONDONTWRITEBYTECODE": "1",
        "QT_QPA_PLATFORM": "offscreen",
    })
    env["PATH"] = str(box.bin_dir) + os.pathsep + env.get("PATH", "")
    return env


_active: Sandbox | None = None


def activate(box: Sandbox) -> Sandbox:
    """Apply the sandbox environment to this process."""
    global _active
    os.environ.update(sandbox_env(box))
    SCRATCH.mkdir(parents=True, exist_ok=True)
    tempfile.tempdir = str(SCRATCH)
    _active = box
    return box


def ensure_isolated() -> Sandbox:
    """Return the active sandbox, building and activating one if needed."""
    global _active
    if _active is not None:
        return _active
    configured = os.environ.get(SANDBOX_ENV)
    if configured:
        box = _paths(Path(configured))
        if box.home.is_dir():
            return activate(box)
    box = build_sandbox()
    activate(box)
    atexit.register(shutil.rmtree, str(box.root), True)
    return box

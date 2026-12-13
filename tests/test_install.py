#!/usr/bin/env python3
"""ES6 installer tests.  Every path is a throwaway directory under /tmp/opencode.

No test reads the real HOME, registry, state, systemd units, network or GPU.
The installer is always invoked as a subprocess with ``HOME`` pointing at a
temporary account, a fake source tree and a stub ``systemctl`` on PATH.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
INSTALL = REPO / "install.py"
BASE = Path("/tmp/opencode/es6-installer-tests")

if not str(BASE).startswith("/tmp/opencode/"):
    raise RuntimeError("installer tests must run under /tmp/opencode")

BIN_NAMES = {
    "local-model",
    "local-model-exec",
    "local-model-switcher",
    "local-model-tray",
    "model-vitals",
    "local_model_profiles.py",
    "local_model_speeds.py",
}
ADAPTIVE_FILES = {
    "admit/__init__.py",
    "admit/cli.py",
    "admit/client_cli.py",
    "gpu_gate.py",
    "teamflow/analyze.py",
}
UNIT_NAMES = {
    "local-admit.service",
    "local-model-boot.service",
    "local-model@.service",
    "local-es-queue.service",
    "local-es-queue.timer",
}
ICON_NAMES = {"engine-switcher.svg", "engine-switcher-tray.svg"}
LAUNCHER_NAMES = {
    ".local/share/applications/local-inference-switch.desktop",
    ".local/share/applications/local-model-tray.desktop",
    ".config/autostart/local-model-tray.desktop",
    "Desktop/local-inference-switch.desktop",
}

ADMIT_UNIT = """\
[Unit]
Description=Test admission sidecar

[Service]
Type=simple
WorkingDirectory=%h/.agents/scripts/adaptive-inference
Environment=PYTHONUNBUFFERED=1
ExecStart=%h/.local/bin/local-model serve
ReadWritePaths=%h/.local/state/adaptive

[Install]
WantedBy=default.target
"""
BOOT_UNIT = """\
[Unit]
Description=Test boot restore

[Service]
Type=oneshot
ExecStart=%h/.local/bin/local-model boot-restore

[Install]
WantedBy=default.target
"""
TEMPLATE_UNIT = """\
[Unit]
Description=Test model %i

[Service]
Type=exec
Environment=CUDA_VISIBLE_DEVICES=0
ExecStart=%h/.local/bin/local-model-exec %i
"""
QUEUE_UNIT = """\
[Unit]
Description=Test queue runner

[Service]
Type=oneshot
ExecStart=%h/.local/bin/local-model queue run --yes
"""
QUEUE_TIMER = """\
[Unit]
Description=Test queue timer

[Timer]
OnUnitActiveSec=20s
Unit=local-es-queue.service

[Install]
WantedBy=timers.target
"""
SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16">
  <rect width="16" height="16" fill="#222222"/>
</svg>
"""


def write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def build_source(root: Path) -> None:
    scripts = {
        "local-model.py": "#!/usr/bin/env python3\nprint('local-model')\n",
        "local-model-exec.py": "#!/usr/bin/env python3\nprint('local-model-exec')\n",
        "local-model-switcher.py": "#!/usr/bin/env python3\nprint('switcher')\n",
        "local-model-tray.py": "#!/usr/bin/env python3\nprint('tray')\n",
        "model-vitals.py": "#!/usr/bin/env python3\nprint('vitals')\n",
        "local_model_profiles.py": '"""Fixture profile module."""\nVALUE = 1\n',
        "local_model_speeds.py": '"""Fixture speeds module."""\nWINDOW_S = 600.0\n',
    }
    for name, text in scripts.items():
        write(root / "src" / name, text, 0o755)

    adaptive = {
        "admit/__init__.py": '__version__ = "0.1.0"\n',
        "admit/cli.py": "print('admit cli')\n",
        "admit/client_cli.py": "#!/usr/bin/env python3\nprint('client cli')\n",
        "gpu_gate.py": "VALUE = 1\n",
        "teamflow/analyze.py": "VALUE = 2\n",
        "teamflow/tasks/task1/sample.py": "VALUE = 3\n",
        "tests/test_sample.py": "def test_ok():\n    assert True\n",
        "tests/fixtures/teams.json": '{"version": 1, "teams": {}}\n',
        "fixtures/sample.json": "{}\n",
    }
    for name, text in adaptive.items():
        # Entry points run as commands (symlinked into ~/.local/bin) and are
        # executable in the source tree; the installer must preserve that.
        mode = 0o755 if name == "admit/client_cli.py" else 0o644
        write(root / "adaptive-inference" / name, text, mode)

    units = {
        "local-admit.service": ADMIT_UNIT,
        "local-model-boot.service": BOOT_UNIT,
        "local-model@.service": TEMPLATE_UNIT,
        "local-es-queue.service": QUEUE_UNIT,
        "local-es-queue.timer": QUEUE_TIMER,
    }
    for name, text in units.items():
        write(root / "systemd" / name, text)

    for name in ICON_NAMES:
        write(root / "assets" / name, SVG)


class InstallerTests(unittest.TestCase):
    def setUp(self) -> None:
        BASE.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="case-", dir=str(BASE)))
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.source = self.tmp / "source"
        build_source(self.source)
        self.stubbin = self.tmp / "bin"
        self.stubbin.mkdir()
        self.systemctl_log = self.tmp / "systemctl.log"
        stub = self.stubbin / "systemctl"
        stub.write_text(
            "#!/bin/sh\nprintf '%s\\n' \"$*\" >> \"$SYSTEMCTL_LOG\"\nexit 0\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)
        self.env = {
            "HOME": str(self.home),
            "PATH": "%s:/usr/bin:/bin" % self.stubbin,
            "SYSTEMCTL_LOG": str(self.systemctl_log),
            "TMPDIR": str(BASE),
            "PYTHONDONTWRITEBYTECODE": "1",
            "LANG": "C.UTF-8",
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- helpers ---------------------------------------------------------

    def run_cli(self, *args: str, expect: int = 0, env: dict = None) -> subprocess.CompletedProcess:
        command = [sys.executable, "-B", str(INSTALL), *args]
        if args and args[0] in {"install", "doctor", "rollback", "uninstall"} and "--root" not in args:
            command.extend(["--root", str(self.source)])
        run_env = dict(self.env)
        if env:
            run_env.update(env)
        proc = subprocess.run(
            command,
            cwd=str(self.tmp),
            env=run_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
        if expect is not None:
            self.assertEqual(
                proc.returncode, expect,
                msg="command failed: %s\nstdout:\n%s\nstderr:\n%s"
                % (" ".join(command), proc.stdout, proc.stderr),
            )
        return proc

    def install(self, *args: str, expect: int = 0, env: dict = None) -> subprocess.CompletedProcess:
        return self.run_cli("install", *args, expect=expect, env=env)

    def uninstall(self, *args: str, expect: int = 0, env: dict = None) -> subprocess.CompletedProcess:
        return self.run_cli("uninstall", *args, expect=expect, env=env)

    def doctor(self, *args: str, expect: int = 0, env: dict = None) -> subprocess.CompletedProcess:
        return self.run_cli("doctor", *args, expect=expect, env=env)

    def rollback(self, *args: str, expect: int = 0) -> subprocess.CompletedProcess:
        return self.run_cli("rollback", *args, expect=expect)

    def manifest_path(self, home: Path = None) -> Path:
        home = home or self.home
        return home / ".local" / "state" / "engine-switcher" / "install-manifest.json"

    def manifest(self, home: Path = None) -> dict:
        return json.loads(self.manifest_path(home).read_text(encoding="utf-8"))

    def token_path(self, home: Path = None) -> Path:
        home = home or self.home
        return home / ".local" / "state" / "adaptive" / "admit.token"

    def installed_bin(self) -> set:
        directory = self.home / ".local" / "bin"
        return {path.name for path in directory.iterdir()}

    def assert_installed_tree(self) -> None:
        self.assertEqual(self.installed_bin(), BIN_NAMES)
        for name in BIN_NAMES:
            path = self.home / ".local" / "bin" / name
            expected = 0o644 if name.endswith(".py") else 0o755
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), expected, name)
            self.assertTrue(path.is_file())

        adaptive = self.home / ".agents" / "scripts" / "adaptive-inference"
        for name in ADAPTIVE_FILES:
            self.assertTrue((adaptive / name).is_file(), name)
        for name in ("tests", "fixtures", "teamflow/tasks"):
            self.assertFalse((adaptive / name).exists(), name)
        self.assertFalse((adaptive / "__pycache__").exists())

        units = self.home / ".config" / "systemd" / "user"
        self.assertEqual({path.name for path in units.iterdir()}, UNIT_NAMES)

        icons = self.home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps"
        self.assertEqual({path.name for path in icons.iterdir()}, ICON_NAMES)
        for name in ICON_NAMES:
            text = (icons / name).read_text(encoding="utf-8")
            self.assertIn("<svg", text)

        for relative in LAUNCHER_NAMES:
            self.assertTrue((self.home / relative).is_file(), relative)
        self.assertFalse(
            (self.home / ".local" / "share" / "applications" / "local-model-switcher.desktop").exists()
        )

        desktop_entries = [
            self.home / ".local" / "share" / "applications" / "local-inference-switch.desktop",
            self.home / ".local" / "share" / "applications" / "local-model-tray.desktop",
            self.home / ".config" / "autostart" / "local-model-tray.desktop",
            self.home / "Desktop" / "local-inference-switch.desktop",
        ]
        for launcher in desktop_entries:
            text = launcher.read_text(encoding="utf-8")
            self.assertIn("Icon=engine-switcher", text)
            self.assertIn(str(self.home / ".local" / "bin"), text)
        self.assertEqual(
            stat.S_IMODE((self.home / "Desktop" / "local-inference-switch.desktop").stat().st_mode),
            0o755,
        )

        data = self.manifest()
        self.assertEqual(data["schema"], 1)
        self.assertEqual(data["package"], "engine-switcher")
        self.assertEqual(data["version"], "0.1.0")
        self.assertEqual(len(data["files"]), 23)
        self.assertTrue(data["created_dirs"])
        for dest, meta in data["files"].items():
            path = Path(dest)
            self.assertTrue(path.is_file(), dest)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), meta["mode"], dest)

        token = self.token_path()
        self.assertTrue(token.is_file())
        self.assertEqual(stat.S_IMODE(token.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(token.parent.stat().st_mode), 0o700)
        value = token.read_text(encoding="utf-8").strip()
        self.assertGreaterEqual(len(value), 16)
        self.assertFalse(any(character.isspace() for character in value))

        for relative in (
            ".config/local-models",
            ".local/state/local-model",
            ".local/state/adaptive",
        ):
            self.assertTrue((self.home / relative).is_dir(), relative)

    # -- tests -----------------------------------------------------------

    def test_dry_run_writes_nothing(self) -> None:
        proc = self.install("--dry-run", "--no-systemctl")
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertIn("[plan] write", proc.stdout)
        self.assertIn("admit.token", proc.stdout)
        self.assertIn("dry run: nothing was written", proc.stdout)
        self.assertIn("skip systemctl --user daemon-reload", proc.stdout)
        self.assertNotIn("[plan] systemctl --user", proc.stdout)

        planned = self.install("--dry-run")
        self.assertIn("[plan] systemctl --user daemon-reload", planned.stdout)
        self.assertNotIn("--user enable", planned.stdout)
        self.assertEqual(list(self.home.iterdir()), [])

    def test_no_systemctl_is_accurate_in_every_dry_run(self) -> None:
        self.install("--no-systemctl")
        for name in ("install", "uninstall", "rollback"):
            proc = self.run_cli(name, "--dry-run", "--no-systemctl")
            self.assertIn("skip systemctl --user", proc.stdout, name)
            self.assertNotIn("[plan] systemctl --user", proc.stdout, name)
        self.assertFalse(self.systemctl_log.exists())
        self.assertTrue(self.manifest_path().is_file())

        enabled = self.install("--dry-run", "--no-systemctl", "--enable")
        self.assertIn("skip systemctl --user enable", enabled.stdout)

    def test_adaptive_entrypoints_keep_executable_mode(self) -> None:
        self.install("--no-systemctl")
        adaptive = self.home / ".agents" / "scripts" / "adaptive-inference"
        entrypoint = stat.S_IMODE((adaptive / "admit" / "client_cli.py").stat().st_mode)
        module = stat.S_IMODE((adaptive / "admit" / "cli.py").stat().st_mode)
        self.assertEqual(entrypoint, 0o755)
        self.assertEqual(module, 0o644)

    def test_install_layout_icons_idempotent_and_doctor(self) -> None:
        proc = self.install("--no-systemctl")
        self.assert_installed_tree()
        token = self.token_path().read_text(encoding="utf-8")
        self.assertNotIn(token.strip(), proc.stdout + proc.stderr)

        # Re-running is an upgrade in place, never a second copy or a new token.
        inode = self.token_path().stat().st_ino
        before = self.token_path().read_bytes()
        again = self.install("--no-systemctl")
        self.assertIn("0 new", again.stdout)
        self.assertEqual(self.token_path().stat().st_ino, inode)
        self.assertEqual(self.token_path().read_bytes(), before)
        self.assertEqual(self.installed_bin(), BIN_NAMES)

        doctor = self.doctor()
        self.assertIn("[summary]", doctor.stdout)
        self.assertNotIn("[fail]", doctor.stdout)

        registry = self.home / ".config" / "local-models" / "models.json"
        registry.write_text(json.dumps({"version": 1, "models": []}), encoding="utf-8")
        self.doctor()

    def test_unowned_file_requires_adopt_and_rollback_restores_it(self) -> None:
        bin_dir = self.home / ".local" / "bin"
        bin_dir.mkdir(parents=True)
        owner_file = bin_dir / "local-model"
        owner_file.write_text("#!/bin/sh\necho owner-script\n", encoding="utf-8")
        owner_file.chmod(0o755)

        refused = self.install("--no-systemctl", expect=1)
        self.assertIn("unowned", refused.stdout + refused.stderr)
        self.assertIn("--adopt", refused.stdout + refused.stderr)
        self.assertEqual(owner_file.read_text(encoding="utf-8"), "#!/bin/sh\necho owner-script\n")
        self.assertFalse(self.manifest_path().exists())
        self.assertFalse(self.token_path().exists())

        self.install("--adopt", "--no-systemctl")
        self.assertNotEqual(owner_file.read_text(encoding="utf-8"), "#!/bin/sh\necho owner-script\n")
        self.assertIn(str(bin_dir / "local-model"), self.manifest()["files"])

        backups = self.home / ".local" / "state" / "engine-switcher" / "backups"
        backup_files = [path for path in backups.glob("*/files/*") if path.is_file()]
        self.assertTrue(any(path.read_text(encoding="utf-8").startswith("#!/bin/sh") for path in backup_files))

        self.rollback("--no-systemctl")
        self.assertEqual(owner_file.read_text(encoding="utf-8"), "#!/bin/sh\necho owner-script\n")
        self.assertFalse((bin_dir / "model-vitals").exists())
        self.assertFalse(
            (self.home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "engine-switcher.svg").exists()
        )
        self.assertFalse(self.manifest_path().exists())
        self.assertTrue(self.token_path().is_file())

    def test_upgrade_rollback_restores_previous_version(self) -> None:
        self.install("--no-systemctl")
        installed = self.home / ".local" / "bin" / "local-model"
        first = installed.read_bytes()

        write(self.source / "src" / "local-model.py", "#!/usr/bin/env python3\nprint('version-two')\n")
        self.install("--no-systemctl")
        self.assertIn(b"version-two", installed.read_bytes())

        self.rollback("--no-systemctl")
        self.assertEqual(installed.read_bytes(), first)
        self.assertEqual(
            self.manifest()["files"][str(installed)]["sha256"],
            hashlib.sha256(first).hexdigest(),
        )

        again = self.rollback("--no-systemctl", expect=1)
        self.assertIn("already rolled back", again.stdout + again.stderr)

    def test_modified_managed_upgrade_requires_force(self) -> None:
        self.install("--no-systemctl")
        installed = self.home / ".local" / "bin" / "local-model"
        installed.write_text("#!/usr/bin/env python3\nprint('owner-edit')\n", encoding="utf-8")

        refused = self.install("--no-systemctl", expect=1)
        self.assertIn("modified since install", refused.stdout + refused.stderr)
        self.assertIn("--force", refused.stdout + refused.stderr)
        self.assertIn("owner-edit", installed.read_text(encoding="utf-8"))

        self.install("--no-systemctl", "--force")
        self.assertIn("local-model", installed.read_text(encoding="utf-8"))

        self.rollback("--no-systemctl")
        self.assertIn("owner-edit", installed.read_text(encoding="utf-8"))

    def test_symlink_ancestor_escaping_home_is_refused_without_external_write(self) -> None:
        external = self.tmp / "external-local"
        external.mkdir()
        (self.home / ".local").symlink_to(external, target_is_directory=True)

        refused = self.install("--no-systemctl", expect=1)
        self.assertIn("symlink escapes HOME", refused.stdout + refused.stderr)
        self.assertEqual(list(external.iterdir()), [])
        self.assertFalse(self.token_path().exists())

    def test_state_symlink_escape_blocks_rollback_and_uninstall(self) -> None:
        self.install("--no-systemctl")
        package_state = self.home / ".local" / "state" / "engine-switcher"
        external = self.tmp / "external-state"
        shutil.move(str(package_state), str(external))
        package_state.symlink_to(external, target_is_directory=True)
        before = sorted(str(path.relative_to(external)) for path in external.rglob("*"))

        refused = self.rollback("--no-systemctl", expect=1)
        self.assertIn("symlink escapes HOME", refused.stdout + refused.stderr)
        after = sorted(str(path.relative_to(external)) for path in external.rglob("*"))
        self.assertEqual(before, after)

        refused = self.uninstall("--no-systemctl", expect=1)
        self.assertIn("symlink escapes HOME", refused.stdout + refused.stderr)
        self.assertTrue((external / "install-manifest.json").is_file())
        self.assertTrue((external / "backups").is_dir())

    def test_symlink_ancestor_inside_home_is_allowed(self) -> None:
        real_local = self.home / "real-local"
        real_local.mkdir()
        (self.home / ".local").symlink_to(real_local, target_is_directory=True)

        self.install("--no-systemctl")
        self.assertTrue((real_local / "bin" / "local-model").is_file())
        self.assertTrue((real_local / "state" / "adaptive" / "admit.token").is_file())
        self.uninstall("--no-systemctl")
        self.assertFalse((real_local / "bin" / "local-model").exists())
        self.assertTrue((real_local / "state" / "adaptive" / "admit.token").is_file())

    def test_uninstall_preserves_models_state_and_token(self) -> None:
        self.install("--no-systemctl")
        token = self.token_path().read_bytes()

        registry = self.home / ".config" / "local-models" / "models.json"
        registry.write_text(json.dumps({"version": 1, "models": [{"id": "qwen", "port": 18080, "unit": "local-model@qwen.service"}]}), encoding="utf-8")
        state = self.home / ".local" / "state" / "local-model" / "active.json"
        state.write_text('{"id": "qwen"}\n', encoding="utf-8")
        weights = self.home / "models" / "qwen.gguf"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"weights")

        self.uninstall("--no-systemctl")
        self.assertFalse((self.home / ".local" / "bin" / "model-vitals").exists())
        self.assertFalse(self.manifest_path().exists())
        self.assertFalse(
            (self.home / ".local" / "share" / "icons" / "hicolor" / "scalable" / "apps" / "engine-switcher.svg").exists()
        )
        self.assertEqual(self.token_path().read_bytes(), token)
        self.assertTrue(registry.is_file())
        self.assertEqual(state.read_text(encoding="utf-8"), '{"id": "qwen"}\n')
        self.assertEqual(weights.read_bytes(), b"weights")
        backups = self.home / ".local" / "state" / "engine-switcher" / "backups"
        self.assertTrue(any(path.is_dir() for path in backups.iterdir()))

        self.rollback("--no-systemctl")
        self.assertTrue((self.home / ".local" / "bin" / "model-vitals").is_file())
        self.assertTrue(self.manifest_path().is_file())
        self.assertEqual(self.token_path().read_bytes(), token)

        self.uninstall("--no-systemctl")
        self.uninstall("--purge", "--no-systemctl")
        self.assertFalse((self.home / ".local" / "state" / "engine-switcher").exists())
        self.assertTrue(self.token_path().is_file())
        self.assertEqual(self.token_path().read_bytes(), token)
        self.assertTrue(registry.is_file())

    def test_systemctl_enable_is_opt_in_and_disable_on_uninstall(self) -> None:
        self.install()
        log = self.systemctl_log.read_text(encoding="utf-8")
        self.assertIn("--user daemon-reload", log)
        self.assertNotIn("--user enable", log)

        self.install("--enable")
        log = self.systemctl_log.read_text(encoding="utf-8")
        self.assertIn(
            "--user enable local-admit.service local-es-queue.timer local-model-boot.service",
            log,
        )
        self.assertNotIn("enable local-model@.service", log)

        self.uninstall()
        log = self.systemctl_log.read_text(encoding="utf-8")
        for unit in ("local-admit.service", "local-es-queue.timer", "local-model-boot.service"):
            self.assertIn("--user disable " + unit, log)
        self.assertNotIn("disable local-model@.service", log)
        self.assertGreaterEqual(log.count("--user daemon-reload"), 2)

    def test_doctor_detects_missing_drift_and_unsafe_token(self) -> None:
        self.install("--no-systemctl")

        (self.home / ".local" / "bin" / "model-vitals").unlink()
        missing = self.doctor(expect=1)
        self.assertIn("missing file", missing.stdout)

        self.install("--no-systemctl")
        installed = self.home / ".local" / "bin" / "local-model"
        installed.write_text(installed.read_text(encoding="utf-8") + "# drift\n", encoding="utf-8")
        drift = self.doctor(expect=1)
        self.assertIn("modified since install", drift.stdout)

        self.install("--no-systemctl", "--force")
        self.token_path().chmod(0o644)
        unsafe = self.doctor(expect=1)
        self.assertIn("unsafe", unsafe.stdout)
        refused = self.install("--no-systemctl", expect=1)
        self.assertIn("unsafe", refused.stdout + refused.stderr)
        self.assertEqual(stat.S_IMODE(self.token_path().stat().st_mode), 0o644)

        self.token_path().chmod(0o600)
        self.install("--no-systemctl")
        self.doctor()

        target = self.tmp / "secret"
        target.write_text("do-not-touch\n", encoding="utf-8")
        self.token_path().unlink()
        self.token_path().symlink_to(target)
        symlinked = self.install("--no-systemctl", expect=1)
        self.assertIn("symlink", symlinked.stdout + symlinked.stderr)
        self.assertTrue(self.token_path().is_symlink())
        self.assertEqual(target.read_text(encoding="utf-8"), "do-not-touch\n")
        self.doctor(expect=1)

    def test_token_is_random_retained_and_never_replaced(self) -> None:
        self.install("--no-systemctl")
        first = self.token_path().read_text(encoding="utf-8").strip()

        self.install("--no-systemctl")
        self.assertEqual(self.token_path().read_text(encoding="utf-8").strip(), first)
        self.uninstall("--no-systemctl")
        self.assertEqual(self.token_path().read_text(encoding="utf-8").strip(), first)

        second_home = self.tmp / "home-two"
        second_home.mkdir()
        self.install("--no-systemctl", env={"HOME": str(second_home)})
        second = self.token_path(second_home).read_text(encoding="utf-8").strip()
        self.assertNotEqual(first, second)
        self.assertEqual(stat.S_IMODE(self.token_path(second_home).stat().st_mode), 0o600)

        preseeded_home = self.tmp / "home-three"
        preseeded_home.mkdir()
        token = self.token_path(preseeded_home)
        token.parent.mkdir(parents=True)
        token.parent.chmod(0o700)
        token.write_text("preseeded-token-value-0123456789\n", encoding="utf-8")
        token.chmod(0o600)
        token.parent.chmod(0o755)
        self.install("--no-systemctl", env={"HOME": str(preseeded_home)})
        self.assertEqual(
            token.read_text(encoding="utf-8"), "preseeded-token-value-0123456789\n"
        )
        self.assertEqual(stat.S_IMODE(token.parent.stat().st_mode), 0o700)
        self.uninstall("--no-systemctl", env={"HOME": str(preseeded_home)})
        self.assertTrue(token.is_file())

        linked_home = self.tmp / "home-four"
        (linked_home / ".local" / "state").mkdir(parents=True)
        foreign = self.tmp / "foreign-adaptive"
        foreign.mkdir()
        (linked_home / ".local" / "state" / "adaptive").symlink_to(foreign)
        refused = self.install("--no-systemctl", env={"HOME": str(linked_home)}, expect=1)
        self.assertIn("symlink", refused.stdout + refused.stderr)
        self.assertFalse((foreign / "admit.token").exists())

    def test_manifest_path_outside_roots_is_rejected(self) -> None:
        self.install("--no-systemctl")
        victim = self.home / "victim.txt"
        victim.write_text("keep me\n", encoding="utf-8")
        outside = self.tmp / "outside.txt"
        outside.write_text("keep me too\n", encoding="utf-8")

        manifest = self.manifest()
        for path in (victim, outside):
            manifest["files"][str(path)] = {
                "kind": "bin",
                "source": "forged",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "mode": 0o644,
            }
        self.manifest_path().write_text(json.dumps(manifest), encoding="utf-8")
        try:
            self.uninstall("--no-systemctl", expect=1)
        finally:
            self.assertTrue(victim.is_file())
            self.assertTrue(outside.is_file())
            self.assertEqual(victim.read_text(encoding="utf-8"), "keep me\n")
            self.assertEqual(outside.read_text(encoding="utf-8"), "keep me too\n")

    def test_no_desktop_shortcut_and_stale_removal_rollback(self) -> None:
        self.install("--no-systemctl")
        shortcut = self.home / "Desktop" / "local-inference-switch.desktop"
        self.assertTrue(shortcut.is_file())
        self.assertIn(str(shortcut), self.manifest()["files"])

        self.install("--no-systemctl", "--no-desktop-shortcut")
        self.assertFalse(shortcut.exists())
        self.assertNotIn(str(shortcut), self.manifest()["files"])

        self.rollback("--no-systemctl")
        self.assertTrue(shortcut.is_file())

    def test_xdg_directories_with_fixed_bin_and_token(self) -> None:
        xdg = self.home / "xdg"
        env = {
            "XDG_BIN_HOME": str(xdg / "ignored-bin"),
            "XDG_DATA_HOME": str(xdg / "data"),
            "XDG_CONFIG_HOME": str(xdg / "config"),
            "XDG_STATE_HOME": str(xdg / "state"),
        }
        self.install("--no-systemctl", env=env)

        self.assertTrue((self.home / ".local" / "bin" / "local-model").is_file())
        self.assertFalse((xdg / "ignored-bin").exists())
        self.assertTrue((xdg / "data" / "applications" / "local-inference-switch.desktop").is_file())
        self.assertTrue(
            (xdg / "data" / "icons" / "hicolor" / "scalable" / "apps" / "engine-switcher.svg").is_file()
        )
        self.assertTrue((xdg / "config" / "autostart" / "local-model-tray.desktop").is_file())
        self.assertTrue((xdg / "config" / "systemd" / "user" / "local-admit.service").is_file())
        self.assertTrue((xdg / "state" / "engine-switcher" / "install-manifest.json").is_file())
        self.assertTrue(self.token_path().is_file())
        self.assertEqual(stat.S_IMODE(self.token_path().parent.stat().st_mode), 0o700)

        self.doctor(env=env)
        self.uninstall("--no-systemctl", env=env)
        self.assertFalse((xdg / "data" / "applications" / "local-inference-switch.desktop").exists())
        self.assertFalse((xdg / "config" / "systemd" / "user" / "local-admit.service").exists())
        self.assertTrue(self.token_path().is_file())

    def test_xdg_outside_home_is_refused(self) -> None:
        outside = self.tmp / "outside-data"
        refused = self.install("--no-systemctl", expect=1, env={"XDG_DATA_HOME": str(outside)})
        self.assertIn("inside HOME", refused.stdout + refused.stderr)
        self.assertFalse(outside.exists())
        self.assertEqual(list(self.home.iterdir()), [])

    def test_installer_source_has_no_live_home_or_network(self) -> None:
        text = INSTALL.read_text(encoding="utf-8")
        self.assertNotIn("/home/fay", text)
        for module in ("urllib", "requests", "http.client", "socket"):
            self.assertNotIn("import " + module, text)

    @unittest.skipUnless(
        (REPO / "assets" / "engine-switcher.svg").is_file()
        and (REPO / "assets" / "engine-switcher-tray.svg").is_file(),
        "leader-owned icon assets are not present yet",
    )
    def test_real_tree_dry_run(self) -> None:
        proc = self.run_cli("install", "--dry-run", "--no-systemctl", "--root", str(REPO))
        self.assertEqual(list(self.home.iterdir()), [])
        self.assertIn("local_model_profiles.py", proc.stdout)
        self.assertIn("local_model_speeds.py", proc.stdout)
        self.assertIn("admit/__main__.py", proc.stdout)
        self.assertIn("local-admit.service", proc.stdout)
        self.assertIn("engine-switcher.svg", proc.stdout)


if __name__ == "__main__":
    unittest.main()

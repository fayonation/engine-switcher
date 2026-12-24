#!/usr/bin/env python3
"""Portable user installer for the engine switcher (ES6).

Design rules
------------
* User scope only: files go under the invoking account's home, systemd units
  are user units.  It refuses to run as root and never uses sudo.
* Fixed runtime paths required by the shipped programs and units are used
  verbatim: ``~/.local/bin``, ``~/.agents/scripts/adaptive-inference`` and
  ``~/.local/state``.  Standard XDG data/config dirs are honoured for the menu,
  icons, autostart entries and user units.
* No network, no model weights, no credentials, no history.  Only explicit
  source files are packaged (``src/*.py``, ``adaptive-inference/**/*.py``,
  ``systemd/*.service|*.timer`` and the two ``assets/*.svg`` icons) plus
  generated desktop launchers.
* An unowned destination is never overwritten.  ``--adopt`` backs the existing
  file up first, and every write is journalled so ``rollback`` can restore the
  previous state.  Modified managed files are never clobbered without
  ``--force``.
* ``uninstall`` removes only files recorded in the manifest, and never touches
  the model registry, model files, runtime state or the control token.
* Units are installed but never started.  Login enablement is opt-in with
  ``--enable``.

Commands::

    install.py install [--dry-run] [--adopt] [--force] [--enable] [--no-desktop-shortcut]
    install.py doctor  [--strict] [--dry-run]
    install.py rollback [--dry-run] [--force]
    install.py uninstall [--dry-run] [--force] [--purge]

Everything is reversible except ``uninstall --purge`` (installer state only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SCHEMA = 1
PACKAGE = "engine-switcher"
DEFAULT_VERSION = "0.1.0"
PROFILE_MODULE = "local_model_profiles.py"
# Modules imported by the scripts (kept as .py, mode 644) rather than run as
# standalone entrypoints. local_model_speeds.py is the shared tok/s watcher.
MODULE_SOURCES = {PROFILE_MODULE, "local_model_speeds.py", "local_model_context.py"}
MAX_PAYLOAD = 8 * 1024 * 1024
TOKEN_REL = Path(".local/state/adaptive/admit.token")
EXCLUDED_DIRS = {"__pycache__", ".pytest_cache", ".mypy_cache", ".git", ".ruff_cache"}
EXCLUDED_SUFFIXES = {
    ".pyc", ".pyo", ".gguf", ".safetensors", ".ckpt", ".pt", ".pth", ".onnx",
    ".db", ".sqlite", ".log", ".key", ".pem",
}
UNIT_SUFFIXES = {".service", ".timer"}
PROTECTED_RUNTIME = (
    Path(".config/local-models"),
    Path(".local/state/local-model"),
    Path(".local/state/adaptive"),
)
HOME_PATH_RE = re.compile(r"(?<![\w./-])/(?:home|Users)/([A-Za-z0-9][A-Za-z0-9._-]*)(?=/)")


class InstallerError(Exception):
    """A safe, user-facing refusal.  Never carries secret material."""


class Report:
    def __init__(self, quiet: bool = False) -> None:
        self.quiet = quiet
        self.ok_count = 0
        self.warn_count = 0
        self.fail_count = 0

    def ok(self, message: str) -> None:
        self.ok_count += 1
        if not self.quiet:
            print("[ok] " + message)

    def warn(self, message: str) -> None:
        self.warn_count += 1
        if not self.quiet:
            print("[warn] " + message)

    def fail(self, message: str) -> None:
        self.fail_count += 1
        if not self.quiet:
            print("[fail] " + message)


def info(message: str) -> None:
    print("[info] " + message)


def plan(message: str) -> None:
    print("[plan] " + message)


def done(message: str) -> None:
    print("[done] " + message)


# --------------------------------------------------------------------------
# paths


@dataclass(frozen=True)
class Paths:
    home: Path
    bin: Path
    agents: Path
    systemd: Path
    applications: Path
    autostart: Path
    desktop: Optional[Path]
    icons: Path
    config: Path
    runtime_config: Path
    state: Path
    manifest: Path
    backups: Path
    token: Path

    @property
    def package_state(self) -> Path:
        return self.state / PACKAGE

    def file_roots(self) -> Tuple[Path, ...]:
        roots: List[Path] = [
            self.bin, self.agents, self.systemd, self.applications, self.autostart,
            self.icons,
        ]
        if self.desktop is not None:
            roots.append(self.desktop)
        return tuple(roots)


def _absolute(value: str) -> Path:
    return Path(os.path.abspath(os.path.expanduser(value)))


def _xdg(env_name: str, fallback: str) -> Path:
    raw = os.environ.get(env_name)
    if raw and os.path.isabs(raw):
        return _absolute(raw)
    return _absolute(str(Path(os.environ["HOME"]) / fallback))


def _home() -> Path:
    raw = os.environ.get("HOME")
    if not raw or not os.path.isabs(raw):
        raise InstallerError("HOME must be set to an absolute path")
    home = _absolute(raw)
    if not home.is_dir():
        raise InstallerError("HOME does not exist: %s" % home)
    if home == Path("/"):
        raise InstallerError("refusing to install into /")
    return home


def _desktop_dir(home: Path, config: Path) -> Optional[Path]:
    """Resolve the XDG Desktop directory, refusing one outside HOME."""
    candidate: Optional[Path] = None
    user_dirs = config / "user-dirs.dirs"
    try:
        for line in user_dirs.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line.startswith("XDG_DESKTOP_DIR="):
                continue
            raw = line.split("=", 1)[1].strip().strip('"')
            raw = raw.replace("${HOME}", str(home)).replace("$HOME", str(home))
            if raw.startswith("~/"):
                raw = str(home / raw[2:])
            if raw:
                candidate = _absolute(raw)
            break
    except OSError:
        candidate = None
    if candidate is None:
        candidate = home / "Desktop"
    if not _within(candidate, home) or candidate == home:
        return None
    return candidate


def resolve_paths() -> Paths:
    home = _home()
    bin_dir = home / ".local" / "bin"
    data_dir = _xdg("XDG_DATA_HOME", ".local/share")
    config_dir = _xdg("XDG_CONFIG_HOME", ".config")
    state_dir = _xdg("XDG_STATE_HOME", ".local/state")
    for label, directory in (
        ("XDG_DATA_HOME", data_dir),
        ("XDG_CONFIG_HOME", config_dir),
        ("XDG_STATE_HOME", state_dir),
    ):
        if not _within(directory, home) or _normalized(directory) == _normalized(home):
            raise InstallerError("%s must be inside HOME for a safe user install: %s" % (label, directory))
    desktop = _desktop_dir(home, config_dir)
    return Paths(
        home=home,
        bin=bin_dir,
        agents=home / ".agents" / "scripts" / "adaptive-inference",
        systemd=config_dir / "systemd" / "user",
        applications=data_dir / "applications",
        autostart=config_dir / "autostart",
        desktop=desktop,
        icons=data_dir / "icons" / "hicolor" / "scalable" / "apps",
        config=config_dir,
        runtime_config=home / ".config",
        state=state_dir,
        manifest=state_dir / PACKAGE / "install-manifest.json",
        backups=state_dir / PACKAGE / "backups",
        token=home / TOKEN_REL,
    )


# --------------------------------------------------------------------------
# small filesystem helpers


def _lexists(path: Path) -> bool:
    return os.path.lexists(str(path))


def _within(path: Path, root: Path) -> bool:
    try:
        common = os.path.commonpath([str(_absolute(str(path))), str(_absolute(str(root)))])
    except ValueError:
        return False
    return common == str(_absolute(str(root)))


def _within_any(path: Path, roots: Iterable[Path]) -> bool:
    return any(_within(path, root) for root in roots)


def _real_within(path: Path, real_root: Path) -> bool:
    try:
        common = os.path.commonpath([str(path), str(real_root)])
    except ValueError:
        return False
    return common == str(real_root)


def _escape_reason(path: Path, home: Path) -> Optional[str]:
    """Return why ``path`` escapes HOME through a symlink ancestor, if it does.

    Only symlinks that actually leave HOME are refused, so a normal account
    that symlinks ``~/.local`` to another directory inside HOME still works.
    """
    path_abs = _absolute(str(path))
    home_abs = _absolute(str(home))
    if not _within(path_abs, home_abs):
        return "outside HOME"
    real_home = Path(os.path.realpath(str(home_abs)))
    current = home_abs
    for part in path_abs.relative_to(home_abs).parts:
        current = current / part
        if os.path.islink(current):
            target = Path(os.path.realpath(str(current)))
            if not _real_within(target, real_home):
                return "symlink escapes HOME: %s -> %s" % (current, target)
    if os.path.lexists(path_abs):
        target = Path(os.path.realpath(str(path_abs)))
        if not _real_within(target, real_home):
            return "path resolves outside HOME: %s -> %s" % (path_abs, target)
    return None


def _require_contained(path: Path, home: Path, label: str) -> None:
    reason = _escape_reason(path, home)
    if reason:
        raise InstallerError("%s is unsafe: %s" % (label, reason))


def _require_inside(path: Path, root: Path, label: str) -> None:
    if not _within(path, root):
        raise InstallerError("%s is outside its transaction directory: %s" % (label, path))
    real_root = Path(os.path.realpath(str(root)))
    probe = Path(os.path.realpath(str(path))) if os.path.lexists(path) else Path(os.path.realpath(str(path.parent)))
    if not _real_within(probe, real_root):
        raise InstallerError("%s escapes its transaction directory: %s" % (label, path))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _mode(path: Path) -> Optional[int]:
    try:
        return stat.S_IMODE(os.lstat(str(path)).st_mode)
    except OSError:
        return None


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    """Write bytes next to the destination and replace it in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".engine-switcher-", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_json(path: Path, data: Dict, mode: int = 0o600) -> None:
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write(path, raw, mode)


def _remove_file(path: Path) -> None:
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        raise InstallerError("refusing to remove a directory: %s" % path)
    else:
        path.unlink()


def _prune_empty_dirs(candidates: Iterable[Path], protected: Iterable[Path], home: Path) -> List[Path]:
    removed: List[Path] = []
    protected_norm = {str(_absolute(str(p))) for p in protected}
    for directory in sorted({_absolute(str(p)) for p in candidates}, key=lambda p: len(p.parts), reverse=True):
        if directory == home or not _within(directory, home):
            continue
        if str(directory) in protected_norm:
            continue
        try:
            directory.rmdir()
            removed.append(directory)
        except OSError:
            pass
    return removed


def _tighten_dir(directory: Path, mode: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    os.chmod(directory, mode)


# --------------------------------------------------------------------------
# package contents


@dataclass(frozen=True)
class Entry:
    dest: Path
    kind: str
    source: str
    data: bytes
    mode: int

    @property
    def digest(self) -> str:
        return _sha256(self.data)


def _read_source(path: Path) -> bytes:
    try:
        st = path.lstat()
    except OSError as exc:
        raise InstallerError("cannot read source %s: %s" % (path, exc.strerror))
    if not stat.S_ISREG(st.st_mode):
        raise InstallerError("source is not a regular file: %s" % path)
    if st.st_size > MAX_PAYLOAD:
        raise InstallerError("refusing oversized source (possible weights): %s" % path)
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        raise InstallerError("refusing excluded file type: %s" % path)
    if path.name.startswith(".env") or path.name.startswith("."):
        raise InstallerError("refusing hidden or environment file: %s" % path)
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise InstallerError("cannot read source %s: %s" % (path, exc.strerror))
    if b"\x00" in data[:4096]:
        raise InstallerError("refusing binary source: %s" % path)
    return data


def _exec_field(path: Path) -> str:
    value = str(path)
    if any(character.isspace() for character in value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        escaped = escaped.replace("`", "\\`").replace("$", "\\$")
        return '"%s"' % escaped
    return value


def _switcher_desktop(paths: Paths, version: str) -> bytes:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.0",
        "Name=Local Model Switch",
        "Comment=Load a different local model (one at a time; finishes in-flight chats first)",
        "Exec=" + _exec_field(paths.bin / "local-model-switcher"),
        "Icon=engine-switcher",
        "Terminal=false",
        "Categories=System;",
        "StartupNotify=false",
        "X-Engine-Switcher-Version=" + version,
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _tray_desktop(paths: Paths, version: str, autostart: bool) -> bytes:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.0",
        "Name=Local Model Tray",
        "Comment=Local model status and controls in the system tray",
        "Exec=" + _exec_field(paths.bin / "local-model-tray"),
        "Icon=engine-switcher",
        "Terminal=false",
        "Categories=System;",
        "StartupNotify=false",
        "X-Engine-Switcher-Version=" + version,
    ]
    if autostart:
        lines.extend([
            "X-GNOME-Autostart-enabled=true",
            "X-KDE-autostart-after=panel",
        ])
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def build_entries(root: Path, paths: Paths, version: str, desktop_shortcut: bool = True) -> List[Entry]:
    src_root = root / "src"
    adaptive_root = root / "adaptive-inference"
    unit_root = root / "systemd"
    for required in (src_root, adaptive_root, unit_root):
        if not required.is_dir():
            raise InstallerError("source tree is incomplete: missing %s" % required)

    entries: List[Entry] = []
    seen: Dict[str, str] = {}

    def add(dest: Path, kind: str, source: str, data: bytes, mode: int) -> None:
        key = str(dest)
        if key in seen:
            raise InstallerError("two sources map to %s (%s and %s)" % (dest, seen[key], source))
        if not _within(dest, paths.home):
            raise InstallerError("destination outside HOME: %s" % dest)
        _require_contained(dest, paths.home, "destination")
        seen[key] = source
        entries.append(Entry(dest=dest, kind=kind, source=source, data=data, mode=mode))

    for source in sorted(src_root.glob("*.py")):
        if source.name.startswith("__"):
            continue
        name = source.name if source.name in MODULE_SOURCES else source.stem
        add(
            paths.bin / name,
            "bin",
            "src/" + source.name,
            _read_source(source),
            0o644 if name in MODULE_SOURCES else 0o755,
        )

    for source in sorted(adaptive_root.rglob("*.py")):
        relative = source.relative_to(adaptive_root)
        if any(part in EXCLUDED_DIRS or part.startswith(".") for part in relative.parts):
            continue
        if any(part in {"tests", "fixtures"} for part in relative.parts):
            continue
        if relative.parts[:2] == ("teamflow", "tasks"):
            continue
        if source.name.startswith(".env"):
            continue
        # Preserve the source mode: entrypoints (e.g. admit/client_cli.py,
        # symlinked as local-admit-client) must stay executable; modules are
        # 644 in the source tree and stay 644 here.
        add(
            paths.agents / relative,
            "adaptive",
            "adaptive-inference/" + str(relative),
            _read_source(source),
            _mode(source) if _mode(source) is not None else 0o644,
        )

    for source in sorted(unit_root.iterdir()):
        if source.suffix not in UNIT_SUFFIXES or source.name.startswith("."):
            continue
        add(
            paths.systemd / source.name,
            "systemd",
            "systemd/" + source.name,
            _read_source(source),
            0o644,
        )

    for name in ("engine-switcher.svg", "engine-switcher-tray.svg"):
        source = root / "assets" / name
        if not source.is_file():
            raise InstallerError("missing icon asset: %s" % source)
        add(
            paths.icons / name,
            "icon",
            "assets/" + name,
            _read_source(source),
            0o644,
        )

    add(
        paths.applications / "local-inference-switch.desktop",
        "launcher",
        "generated:local-inference-switch.desktop",
        _switcher_desktop(paths, version),
        0o644,
    )
    add(
        paths.applications / "local-model-tray.desktop",
        "launcher",
        "generated:local-model-tray.desktop",
        _tray_desktop(paths, version, autostart=False),
        0o644,
    )
    add(
        paths.autostart / "local-model-tray.desktop",
        "launcher",
        "generated:autostart/local-model-tray.desktop",
        _tray_desktop(paths, version, autostart=True),
        0o644,
    )
    if desktop_shortcut:
        if paths.desktop is None:
            raise InstallerError("desktop directory is outside HOME or unusable; pass --no-desktop-shortcut")
        add(
            paths.desktop / "local-inference-switch.desktop",
            "launcher",
            "generated:local-inference-switch.desktop",
            _switcher_desktop(paths, version),
            0o755,
        )

    entries.sort(key=lambda entry: str(entry.dest))
    return entries


def package_version(root: Path) -> str:
    version_file = root / "VERSION"
    try:
        value = version_file.read_text(encoding="utf-8").strip()
    except OSError:
        return DEFAULT_VERSION
    if value and re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._+-]{0,31}", value):
        return value
    return DEFAULT_VERSION


# --------------------------------------------------------------------------
# manifest / transaction


def _validate_dest(dest: str, roots: Sequence[Path], home: Path) -> Path:
    path = Path(dest)
    if not path.is_absolute():
        raise InstallerError("manifest path is not absolute: %s" % dest)
    if not _within_any(path, roots):
        raise InstallerError("manifest path is outside the install roots: %s" % dest)
    if _normalized(path) == _normalized(home):
        raise InstallerError("manifest path points at HOME")
    return path


def _normalized(path: Path) -> str:
    return os.path.normpath(os.path.abspath(str(path)))


def load_manifest(paths: Paths) -> Optional[Dict]:
    path = paths.manifest
    if not _lexists(path):
        return None
    _require_contained(path, paths.home, "install manifest")
    if path.is_symlink() or not path.is_file():
        raise InstallerError("install manifest is not a regular file: %s" % path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InstallerError("install manifest is unreadable: %s" % exc)
    if not isinstance(data, dict):
        raise InstallerError("install manifest is not an object")
    if data.get("schema") != SCHEMA:
        raise InstallerError("unsupported manifest schema: %r" % data.get("schema"))
    if data.get("package") != PACKAGE:
        raise InstallerError("manifest does not belong to %s" % PACKAGE)
    files = data.get("files")
    if not isinstance(files, dict):
        raise InstallerError("manifest files are missing")
    roots: List[Path] = list(paths.file_roots())
    stored_home = data.get("home")
    if stored_home and _absolute(str(stored_home)) != paths.home:
        raise InstallerError("manifest belongs to a different HOME: %s" % stored_home)
    stored_roots = data.get("roots")
    if stored_roots is not None:
        if not isinstance(stored_roots, list):
            raise InstallerError("manifest roots are malformed")
        for item in stored_roots:
            root = Path(str(item))
            if (
                not root.is_absolute()
                or not _within(root, paths.home)
                or _normalized(root) == _normalized(paths.home)
            ):
                raise InstallerError("manifest root is outside HOME: %s" % item)
            roots.append(root)
    for dest, meta in files.items():
        parsed = _validate_dest(dest, roots, paths.home)
        _require_contained(parsed, paths.home, "manifest file")
        if not isinstance(meta, dict) or not isinstance(meta.get("mode"), int):
            raise InstallerError("manifest entry is malformed: %s" % dest)
        if not re.fullmatch(r"[0-9a-f]{64}", str(meta.get("sha256", ""))):
            raise InstallerError("manifest hash is malformed: %s" % dest)
    created = data.get("created_dirs", [])
    if not isinstance(created, list):
        raise InstallerError("manifest created_dirs is malformed")
    for item in created:
        directory = Path(item)
        if not directory.is_absolute() or not _within(directory, paths.home):
            raise InstallerError("manifest directory is outside HOME: %s" % item)
        _require_contained(directory, paths.home, "manifest directory")
        if _normalized(directory) == _normalized(paths.home):
            raise InstallerError("manifest directory points at HOME")
    return data


def _manifest(entries: Sequence[Entry], created_dirs: Sequence[Path], version: str, root: Path, paths: Paths) -> Dict:
    return {
        "schema": SCHEMA,
        "package": PACKAGE,
        "version": version,
        "source_root": str(root),
        "home": str(paths.home),
        "roots": sorted(str(item) for item in paths.file_roots()),
        "installed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": {
            str(entry.dest): {
                "kind": entry.kind,
                "source": entry.source,
                "sha256": entry.digest,
                "mode": entry.mode,
            }
            for entry in entries
        },
        "created_dirs": sorted({str(path) for path in created_dirs}),
    }


def _new_txn(paths: Paths, operation: str, previous: Optional[Dict]) -> Tuple[Path, Dict]:
    _require_contained(paths.backups, paths.home, "installer backup directory")
    if paths.backups.is_symlink():
        raise InstallerError("installer backup directory must not be a symlink: %s" % paths.backups)
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = stamp + "-%d" % os.getpid()
    directory = paths.backups / base
    counter = 1
    while _lexists(directory):
        counter += 1
        directory = paths.backups / ("%s-%d" % (base, counter))
    _require_contained(directory, paths.home, "transaction directory")
    _tighten_dir(directory, 0o700)
    _tighten_dir(directory / "files", 0o700)
    if previous is not None:
        _atomic_json(directory / "manifest.previous.json", previous, 0o600)
    txn = {
        "schema": SCHEMA,
        "package": PACKAGE,
        "operation": operation,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "pending",
        "had_manifest": previous is not None,
        "home": str(paths.home),
        "roots": sorted(str(item) for item in paths.file_roots()),
        "created": [],
        "replaced": [],
        "created_dirs": [],
    }
    _atomic_json(directory / "txn.json", txn, 0o600)
    return directory, txn


def _save_txn(directory: Path, txn: Dict) -> None:
    _atomic_json(directory / "txn.json", txn, 0o600)


def _backup_existing(directory: Path, path: Path) -> Dict:
    index = len(list((directory / "files").glob("*"))) + 1
    target = directory / "files" / ("%04d" % index)
    if path.is_symlink():
        return {"type": "symlink", "target": os.readlink(str(path))}
    shutil.copy2(str(path), str(target), follow_symlinks=False)
    os.chmod(target, 0o600)
    return {
        "type": "file",
        "backup": str(target.relative_to(directory)),
        "mode": _mode(path),
    }


def _record_replaced(directory: Path, txn: Dict, path: Path, installed_sha: Optional[str]) -> None:
    meta = _backup_existing(directory, path)
    meta.update({
        "dest": str(path),
        "sha256": _sha256_file(path),
        "installed_sha256": installed_sha,
    })
    txn["replaced"].append(meta)


def _restore_replaced(directory: Path, meta: Dict) -> None:
    dest = Path(meta["dest"])
    if dest.is_dir() and not dest.is_symlink():
        raise InstallerError("refusing to restore over a directory: %s" % dest)
    if _lexists(dest):
        _remove_file(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if meta.get("type") == "symlink":
        os.symlink(meta["target"], str(dest))
        return
    backup = directory / meta["backup"]
    _require_inside(backup, directory, "backup file")
    if backup.is_symlink() or not backup.is_file():
        raise InstallerError("backup is missing or unsafe: %s" % backup)
    shutil.copy2(str(backup), str(dest))
    if isinstance(meta.get("mode"), int):
        os.chmod(dest, meta["mode"])


def _txn_file_allowed(path: Path, roots: Sequence[Path]) -> bool:
    return _within_any(path, roots)


def _load_txn(directory: Path, paths: Paths) -> Dict:
    _require_contained(directory, paths.home, "transaction directory")
    if directory.is_symlink():
        raise InstallerError("transaction directory must not be a symlink: %s" % directory)
    txn_path = directory / "txn.json"
    if txn_path.is_symlink() or not txn_path.is_file():
        raise InstallerError("transaction file is missing or unsafe: %s" % txn_path)
    try:
        txn = json.loads(txn_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise InstallerError("cannot read transaction %s: %s" % (directory.name, exc))
    if not isinstance(txn, dict) or txn.get("schema") != SCHEMA or txn.get("package") != PACKAGE:
        raise InstallerError("transaction is not a %s transaction" % PACKAGE)
    roots: List[Path] = list(paths.file_roots())
    stored_home = txn.get("home")
    if stored_home and _absolute(str(stored_home)) != paths.home:
        raise InstallerError("transaction belongs to a different HOME: %s" % stored_home)
    stored_roots = txn.get("roots", [])
    if not isinstance(stored_roots, list):
        raise InstallerError("transaction roots are malformed")
    for item in stored_roots:
        root = Path(str(item))
        if (
            not root.is_absolute()
            or not _within(root, paths.home)
            or _normalized(root) == _normalized(paths.home)
        ):
            raise InstallerError("transaction root is outside HOME: %s" % item)
        roots.append(root)
    for key in ("created", "replaced"):
        for item in txn.get(key, []):
            dest = Path(item.get("dest", ""))
            if not item.get("dest") or not _txn_file_allowed(dest, roots):
                raise InstallerError("transaction path is outside the install roots: %r" % item.get("dest"))
            _require_contained(dest, paths.home, "transaction file")
    for item in txn.get("created_dirs", []):
        directory_path = Path(item)
        if not directory_path.is_absolute() or not _within(directory_path, paths.home):
            raise InstallerError("transaction directory is outside HOME: %r" % item)
        _require_contained(directory_path, paths.home, "transaction directory")
    return txn


def _latest_txn(paths: Paths) -> Optional[Path]:
    if not paths.backups.is_dir():
        return None
    _require_contained(paths.backups, paths.home, "installer backup directory")
    if paths.backups.is_symlink():
        raise InstallerError("installer backup directory must not be a symlink: %s" % paths.backups)
    candidates = [
        item for item in paths.backups.iterdir()
        if item.is_dir() and not item.is_symlink() and (item / "txn.json").is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: item.name)


# --------------------------------------------------------------------------
# control token


def _token_state(paths: Paths) -> str:
    """Return absent|valid|unsafe.  Never returns or logs the token value."""
    path = paths.token
    parent = path.parent
    if _lexists(parent) and parent.is_symlink():
        return "unsafe"
    if not _lexists(path):
        return "absent"
    if path.is_symlink() or not path.is_file():
        return "unsafe"
    file_mode = _mode(path)
    if file_mode is None or file_mode & 0o077:
        return "unsafe"
    if parent.is_dir() and (_mode(parent) or 0) & 0o077:
        return "unsafe"
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return "unsafe"
    if len(value) < 16 or any(character.isspace() for character in value):
        return "unsafe"
    return "valid"


def _token_file_problem(path: Path) -> Optional[str]:
    if path.is_symlink():
        return "token is a symlink"
    if not path.is_file():
        return "token is not a regular file"
    mode = _mode(path)
    if mode is None or mode & 0o077:
        return "token mode is not 0600"
    try:
        value = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return "token is unreadable"
    if len(value) < 16:
        return "token is shorter than 16 characters"
    if any(character.isspace() for character in value):
        return "token contains whitespace"
    return None


def ensure_admit_token(paths: Paths, dry_run: bool, report: Report) -> bool:
    """Create the control token once, securely; never replace or print it.

    Existing files are validated only.  A symlink, a directory or looser
    permissions are reported as a failure and left untouched: the sidecar
    fails closed rather than accepting an unsafe secret.
    """
    path = paths.token
    parent = path.parent
    if _lexists(parent) and parent.is_symlink():
        report.fail("control token directory is a symlink; refusing to follow it: %s" % parent)
        return False

    if _lexists(path):
        problem = _token_file_problem(path)
        if problem:
            report.fail("control token is unsafe (%s); left untouched at %s" % (problem, path))
            return False
        parent_mode = _mode(parent) if parent.is_dir() else None
        if parent_mode is None or parent_mode & 0o077:
            if dry_run:
                plan("chmod 0700 %s" % parent)
                return True
            try:
                os.chmod(parent, 0o700)
            except OSError as exc:
                report.fail("cannot tighten control token directory %s: %s" % (parent, exc))
                return False
            report.ok("tightened control token directory to 0700: %s" % parent)
        report.ok("control token already present and private; left unchanged")
        return True

    if dry_run:
        plan("create %s (0600, parent 0700) if absent" % path)
        return True

    try:
        _tighten_dir(parent, 0o700)
    except OSError as exc:
        report.fail("cannot prepare control token directory %s: %s" % (parent, exc))
        return False
    if parent.is_symlink() or not parent.is_dir():
        report.fail("control token parent is not a real directory: %s" % parent)
        return False

    token = secrets.token_urlsafe(32).encode("ascii") + b"\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(str(path), flags, 0o600)
    except FileExistsError:
        # Lost a race with another installer: validate, never overwrite.
        problem = _token_file_problem(path)
        if problem is None:
            report.ok("control token appeared concurrently and is valid; left unchanged")
            return True
        report.fail("control token appeared concurrently but is unsafe (%s)" % problem)
        return False
    except OSError as exc:
        report.fail("cannot create control token %s: %s" % (path, exc))
        return False
    try:
        os.write(fd, token)
        os.fchmod(fd, 0o600)
        os.fsync(fd)
    finally:
        os.close(fd)

    if _token_state(paths) != "valid":
        report.fail("control token failed post-create validation: %s" % path)
        return False
    report.ok("created control token %s (0600, never printed)" % path)
    return True


# --------------------------------------------------------------------------
# systemd


def _unit_enable_targets(entries: Sequence[Entry]) -> List[str]:
    targets: List[str] = []
    for entry in entries:
        if entry.kind != "systemd" or "@" in entry.dest.name:
            continue
        text = entry.data.decode("utf-8", "replace")
        if re.search(r"^\[Install\]", text, re.MULTILINE) and re.search(
            r"^WantedBy=", text, re.MULTILINE
        ):
            targets.append(entry.dest.name)
    return sorted(targets)


def _systemctl(enabled: bool, dry_run: bool, args: Sequence[str]) -> bool:
    printable = "systemctl --user " + " ".join(args)
    if not enabled:
        if dry_run:
            plan("skip %s (--no-systemctl)" % printable)
        return True
    if dry_run:
        plan(printable)
        return True
    executable = shutil.which("systemctl")
    if executable is None:
        print("[warn] systemctl not found; skipped: " + printable)
        return False
    try:
        result = subprocess.run(
            [executable, "--user", *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        print("[warn] %s failed: %s" % (printable, exc))
        return False
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip().splitlines()
        suffix = (": " + detail[-1]) if detail else ""
        print("[warn] %s exited %d%s" % (printable, result.returncode, suffix))
        return False
    return True


# --------------------------------------------------------------------------
# install


def _parent_dirs_to_create(entries: Sequence[Entry], home: Path) -> List[Path]:
    missing: set = set()
    for entry in entries:
        directory = entry.dest.parent
        while _within(directory, home) and directory != home and not _lexists(directory):
            missing.add(directory)
            directory = directory.parent
    return sorted(missing, key=lambda item: len(item.parts))


def _destination_problem(path: Path) -> Optional[str]:
    if _lexists(path) and path.is_dir() and not path.is_symlink():
        return "is a directory"
    ancestor = path.parent
    while ancestor != ancestor.parent:
        if _lexists(ancestor) and not ancestor.is_dir():
            return "parent is not a directory: %s" % ancestor
        if ancestor == Path("/"):
            break
        ancestor = ancestor.parent
    return None


def _install_conflicts(entries: Sequence[Entry], managed: Iterable[str]) -> List[Tuple[Path, str]]:
    managed_set = set(managed)
    conflicts: List[Tuple[Path, str]] = []
    for entry in entries:
        problem = _destination_problem(entry.dest)
        if problem:
            conflicts.append((entry.dest, problem))
            continue
        if _lexists(entry.dest) and str(entry.dest) not in managed_set:
            conflicts.append((entry.dest, "unowned file already exists"))
    return conflicts


def _stale_entries(old: Optional[Dict], entries: Sequence[Entry]) -> List[Tuple[Path, Dict]]:
    if old is None:
        return []
    desired = {str(entry.dest) for entry in entries}
    return [
        (Path(dest), meta)
        for dest, meta in sorted(old.get("files", {}).items())
        if dest not in desired
    ]


def cmd_install(args: argparse.Namespace) -> int:
    paths = resolve_paths()
    if os.geteuid() == 0:
        raise InstallerError("refusing to install as root; run as the desktop user")
    for label, path in (
        ("install manifest", paths.manifest),
        ("installer backup directory", paths.backups),
        ("installer state directory", paths.package_state),
        ("control token", paths.token),
        ("runtime config directory", paths.runtime_config / "local-models"),
        ("local-model state directory", paths.home / ".local" / "state" / "local-model"),
        ("admission state directory", paths.home / ".local" / "state" / "adaptive"),
    ):
        _require_contained(path, paths.home, label)
    if paths.backups.is_symlink():
        raise InstallerError("installer backup directory must not be a symlink: %s" % paths.backups)
    root = _absolute(str(args.root))
    version = package_version(root)
    entries = build_entries(root, paths, version, desktop_shortcut=not args.no_desktop_shortcut)
    old = load_manifest(paths)
    old_files = old.get("files", {}) if old else {}
    conflicts = _install_conflicts(entries, old_files.keys())
    if conflicts and not args.adopt:
        lines = ["refusing to overwrite %d unowned path(s):" % len(conflicts)]
        lines.extend("  %s (%s)" % (dest, reason) for dest, reason in conflicts)
        lines.append("re-run with --adopt to back them up and take ownership, or move them away")
        raise InstallerError("\n".join(lines))
    blocking = [(dest, reason) for dest, reason in conflicts if "directory" in reason]
    if blocking:
        lines = ["cannot install over directories:"] + [
            "  %s (%s)" % (dest, reason) for dest, reason in blocking
        ]
        raise InstallerError("\n".join(lines))

    modified_managed: List[Path] = []
    for entry in entries:
        meta = old_files.get(str(entry.dest))
        if not isinstance(meta, dict) or not _lexists(entry.dest):
            continue
        if entry.dest.is_symlink() or _sha256_file(entry.dest) != meta.get("sha256"):
            modified_managed.append(entry.dest)
    if modified_managed and not args.force:
        lines = ["refusing to overwrite %d managed file(s) modified since install:" % len(modified_managed)]
        lines.extend("  %s" % path for path in modified_managed)
        lines.append("re-run with --force to overwrite them (the current versions are backed up),")
        lines.append("or run rollback to revert to the previous installed state")
        raise InstallerError("\n".join(lines))

    stale = _stale_entries(old, entries)
    created_dirs = _parent_dirs_to_create(entries, paths.home)
    enable_targets = _unit_enable_targets(entries)
    upgrades = sum(1 for entry in entries if str(entry.dest) in old_files)
    adoptions = sum(1 for dest, _ in conflicts if _lexists(dest))
    new_files = len(entries) - upgrades - adoptions

    info("engine-switcher %s from %s" % (version, root))
    info(
        "%d files: %d new, %d upgraded, %d adopted; %d stale to remove"
        % (len(entries), new_files, upgrades, adoptions, len(stale))
    )
    if created_dirs:
        info("will create %d directories" % len(created_dirs))
    if args.dry_run:
        for directory in created_dirs:
            plan("mkdir -p %s" % directory)
        for entry in entries:
            verb = "overwrite" if str(entry.dest) in old_files else (
                "adopt" if _lexists(entry.dest) else "write"
            )
            plan("%s %s (%s, %04o)" % (verb, entry.dest, entry.source, entry.mode))
        for path, _meta in stale:
            plan("remove stale %s" % path)
        _systemctl(not args.no_systemctl, True, ["daemon-reload"])
        if args.enable and enable_targets:
            _systemctl(not args.no_systemctl, True, ["enable", *enable_targets])
        for directory in (
            paths.runtime_config / "local-models",
            paths.home / ".local/state/local-model",
            paths.home / ".local/state/adaptive",
        ):
            plan("ensure directory %s" % directory)
        token_ok = ensure_admit_token(paths, True, Report(quiet=False))
        done("dry run: nothing was written")
        return 0 if token_ok else 1

    if not ensure_admit_token(paths, False, Report(quiet=False)):
        raise InstallerError("control token setup failed; nothing else was changed")

    for directory in (
        paths.runtime_config / "local-models",
        paths.home / ".local/state/local-model",
        paths.home / ".local/state/adaptive",
    ):
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise InstallerError("cannot create shared directory %s: %s" % (directory, exc))

    txn_dir, txn = _new_txn(paths, "install", old)
    try:
        made_dirs: List[Path] = []
        for directory in created_dirs:
            directory.mkdir(parents=True, exist_ok=True)
            os.chmod(directory, 0o755)
            made_dirs.append(directory)
        txn["created_dirs"] = [str(path) for path in made_dirs]
        _save_txn(txn_dir, txn)

        adopted = 0
        for entry in entries:
            if _lexists(entry.dest):
                _record_replaced(txn_dir, txn, entry.dest, entry.digest)
                if str(entry.dest) not in old_files:
                    adopted += 1
            else:
                txn["created"].append({
                    "dest": str(entry.dest),
                    "sha256": entry.digest,
                    "mode": entry.mode,
                })
            _save_txn(txn_dir, txn)
            _atomic_write(entry.dest, entry.data, entry.mode)

        removed_stale = 0
        for path, meta in stale:
            current = _sha256_file(path) if _lexists(path) else None
            if _lexists(path) and current != meta.get("sha256") and not args.force:
                print("[warn] stale file was modified; leaving it in place: %s" % path)
                continue
            if _lexists(path):
                _record_replaced(txn_dir, txn, path, None)
                _save_txn(txn_dir, txn)
                _remove_file(path)
                removed_stale += 1

        merge_dirs = []
        if old:
            merge_dirs.extend(Path(item) for item in old.get("created_dirs", []))
        merge_dirs.extend(made_dirs)
        merge_dirs = [path for path in merge_dirs if _lexists(path)]
        manifest = _manifest(entries, merge_dirs, version, root, paths)
        _atomic_write(
            paths.manifest,
            (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"),
            0o600,
        )
        txn["status"] = "complete"
        _save_txn(txn_dir, txn)
    except (OSError, InstallerError) as exc:
        print("[fail] install failed: %s" % exc)
        print("[info] partial changes can be reverted with: install.py rollback")
        return 1

    _systemctl(not args.no_systemctl, False, ["daemon-reload"])
    if args.enable and enable_targets:
        _systemctl(not args.no_systemctl, False, ["enable", *enable_targets])
    if args.enable and not args.no_systemctl:
        print("[info] user units enabled at login; services are not started")
    elif args.enable:
        print("[info] --enable requested but systemctl was skipped (--no-systemctl)")
    else:
        print("[info] user units installed but not enabled; use --enable to enable at login")

    report = Report()
    report.ok("installed %d files (%d adopted, %d stale removed)" % (len(entries), adopted, removed_stale))
    report.ok("manifest: %s" % paths.manifest)
    report.ok("backups: %s" % txn_dir)
    done("install complete; run: python3 %s doctor" % (root / "install.py"))
    return 0


# --------------------------------------------------------------------------
# uninstall


def _unit_names(manifest: Dict) -> List[str]:
    return sorted(
        Path(dest).name
        for dest, meta in manifest.get("files", {}).items()
        if meta.get("kind") == "systemd" and "@" not in Path(dest).name
    )


def _remove_unit_wants(systemd_dir: Path, units: Iterable[str]) -> int:
    """Drop enablement symlinks even when systemctl is unavailable."""
    names = set(units)
    removed = 0
    if not systemd_dir.is_dir():
        return 0
    for wants in systemd_dir.glob("*.wants"):
        if not wants.is_dir():
            continue
        for link in wants.iterdir():
            if link.is_symlink() and link.name in names:
                try:
                    link.unlink()
                    removed += 1
                except OSError:
                    pass
    return removed


def cmd_uninstall(args: argparse.Namespace) -> int:
    paths = resolve_paths()
    if os.geteuid() == 0:
        raise InstallerError("refusing to uninstall as root; run as the desktop user")
    manifest = load_manifest(paths)
    if manifest is None:
        info("engine-switcher is not installed (no manifest); nothing to remove")
        if args.purge:
            if args.dry_run:
                plan("remove installer state %s" % paths.package_state)
            else:
                try:
                    shutil.rmtree(paths.package_state)
                    print("[ok] removed installer state (backups and manifest)")
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    print("[warn] could not remove installer state: %s" % exc)
        return 0

    files = {Path(dest): meta for dest, meta in manifest.get("files", {}).items()}
    removable: List[Path] = []
    modified: List[Path] = []
    for path, meta in sorted(files.items()):
        if not _lexists(path):
            continue
        if path.is_dir() and not path.is_symlink():
            modified.append(path)
            continue
        if _sha256_file(path) != meta.get("sha256") and not args.force:
            modified.append(path)
        else:
            removable.append(path)

    units = _unit_names(manifest)
    info("%d managed files; %d removable, %d modified/skipped" % (len(files), len(removable), len(modified)))
    if modified:
        for path in modified:
            print("[warn] modified or replaced; left in place: %s" % path)
        if not args.force:
            print("[info] re-run with --force to remove these too")

    if args.dry_run:
        for unit in units:
            _systemctl(not args.no_systemctl, True, ["disable", unit])
        for path in removable:
            plan("remove %s" % path)
        if units:
            _systemctl(not args.no_systemctl, True, ["daemon-reload"])
        if args.purge:
            plan("remove installer state %s" % paths.package_state)
        plan("retain control token %s and all model/runtime state" % paths.token)
        done("dry run: nothing was removed")
        return 0

    for unit in units:
        _systemctl(not args.no_systemctl, False, ["disable", unit])

    _require_contained(paths.backups, paths.home, "installer backup directory")
    if paths.backups.is_symlink():
        raise InstallerError("installer backup directory must not be a symlink: %s" % paths.backups)
    txn_dir, txn = _new_txn(paths, "uninstall", manifest)
    removed = 0
    try:
        for path in removable:
            if not _lexists(path):
                continue
            _record_replaced(txn_dir, txn, path, None)
            _save_txn(txn_dir, txn)
            _remove_file(path)
            removed += 1
        _systemctl(not args.no_systemctl, False, ["daemon-reload"])
        _remove_unit_wants(paths.systemd, units)

        candidates: List[Path] = [Path(item) for item in manifest.get("created_dirs", [])]
        for path in files:
            candidates.append(path.parent)
        protected = [
            paths.bin, paths.applications, paths.autostart, paths.systemd,
            paths.icons, paths.config, paths.runtime_config, paths.state, paths.home / ".agents",
            paths.home / ".agents" / "scripts",
            *(paths.home / item for item in PROTECTED_RUNTIME),
        ]
        pruned = _prune_empty_dirs(candidates, protected, paths.home)
        txn["status"] = "complete"
        _save_txn(txn_dir, txn)
        paths.manifest.unlink()
    except (OSError, InstallerError) as exc:
        print("[fail] uninstall failed: %s" % exc)
        print("[info] partial changes can be reverted with: install.py rollback")
        return 1

    if args.purge:
        try:
            shutil.rmtree(paths.package_state)
            print("[ok] removed installer state (backups and manifest)")
        except OSError as exc:
            print("[warn] could not remove installer state: %s" % exc)

    report = Report()
    report.ok("removed %d files and %d empty directories" % (removed, len(pruned)))
    report.ok("retained control token: %s" % paths.token)
    report.ok("retained model registry, model files and runtime state")
    done("uninstall complete")
    return 0


# --------------------------------------------------------------------------
# rollback


def cmd_rollback(args: argparse.Namespace) -> int:
    paths = resolve_paths()
    directory = _latest_txn(paths)
    if directory is None:
        raise InstallerError("no install transaction to roll back")
    txn = _load_txn(directory, paths)
    if txn.get("status") == "rolled_back":
        raise InstallerError("the latest transaction (%s) was already rolled back" % directory.name)
    _require_contained(paths.manifest, paths.home, "install manifest")

    created = txn.get("created", [])
    replaced = txn.get("replaced", [])
    systemd_touched = any(
        Path(item["dest"]).suffix in UNIT_SUFFIXES for item in [*created, *replaced]
    )
    if args.dry_run:
        info("rollback %s transaction %s" % (txn.get("operation"), directory.name))
        for item in created:
            plan("remove %s" % item["dest"])
        for item in replaced:
            plan("restore %s" % item["dest"])
        plan("restore manifest state")
        if systemd_touched:
            _systemctl(not args.no_systemctl, True, ["daemon-reload"])
        done("dry run: nothing was changed")
        return 0

    failures = 0
    removed = 0
    restored = 0
    restored_any_systemd = False
    removed_unit_names: List[str] = []
    for item in created:
        path = Path(item["dest"])
        if not _lexists(path):
            continue
        if _sha256_file(path) != item.get("sha256") and not args.force:
            print("[warn] created file changed since install; leaving it: %s" % path)
            failures += 1
            continue
        try:
            _remove_file(path)
            removed += 1
            if path.suffix in UNIT_SUFFIXES:
                restored_any_systemd = True
                removed_unit_names.append(path.name)
        except (OSError, InstallerError) as exc:
            print("[warn] cannot remove %s: %s" % (path, exc))
            failures += 1

    for item in replaced:
        path = Path(item["dest"])
        if _lexists(path) and item.get("installed_sha256"):
            if _sha256_file(path) != item["installed_sha256"] and not args.force:
                print("[warn] file changed since install; not overwriting: %s" % path)
                failures += 1
                continue
        elif _lexists(path) and not args.force:
            # The transaction removed this path; do not clobber a newer file
            # the owner created there after the install/uninstall.
            print("[warn] a new file exists where the transaction had none; leaving it: %s" % path)
            failures += 1
            continue
        try:
            _restore_replaced(directory, item)
            restored += 1
            if path.suffix in UNIT_SUFFIXES:
                restored_any_systemd = True
        except (OSError, InstallerError) as exc:
            print("[warn] cannot restore %s: %s" % (path, exc))
            failures += 1

    previous = directory / "manifest.previous.json"
    previous_units: set = set()
    if txn.get("had_manifest") and previous.is_file():
        _require_inside(previous, directory, "previous manifest")
        if previous.is_symlink():
            raise InstallerError("previous manifest must not be a symlink: %s" % previous)
        try:
            previous_data = json.loads(previous.read_text(encoding="utf-8"))
            previous_units = {
                Path(dest).name
                for dest, meta in previous_data.get("files", {}).items()
                if isinstance(meta, dict) and meta.get("kind") == "systemd"
            }
        except (OSError, ValueError, AttributeError):
            previous_units = set()
        paths.manifest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(previous), str(paths.manifest))
        os.chmod(paths.manifest, 0o600)
    elif not txn.get("had_manifest"):
        try:
            paths.manifest.unlink()
        except OSError:
            pass

    stale_units = [name for name in removed_unit_names if name not in previous_units]
    if stale_units:
        _remove_unit_wants(paths.systemd, stale_units)

    _prune_empty_dirs(
        [Path(item) for item in txn.get("created_dirs", [])],
        [paths.home],
        paths.home,
    )
    if restored_any_systemd:
        _systemctl(not args.no_systemctl, False, ["daemon-reload"])

    txn["status"] = "rolled_back"
    txn["rolled_back_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_txn(directory, txn)

    report = Report()
    report.ok("removed %d created files and restored %d replaced files" % (removed, restored))
    report.ok("restored the previous manifest")
    done("rollback complete" + ("" if not failures else " (%d path(s) needed --force)" % failures))
    return 1 if failures else 0


# --------------------------------------------------------------------------
# doctor


def _parse_exec_first(text: str, home: Path) -> Optional[str]:
    match = re.search(r"^(ExecStart(?:Pre|Post)?)=(.*)$", text, re.MULTILINE)
    if not match:
        return None
    command = match.group(2).strip()
    if not command:
        return None
    first = command.split()[0].replace("%h", str(home))
    if first.startswith("/"):
        return first
    return None


def _doctor_manifest(paths: Paths, report: Report) -> Optional[Dict]:
    try:
        manifest = load_manifest(paths)
    except InstallerError as exc:
        report.fail(str(exc))
        return None
    if manifest is None:
        report.fail("not installed: %s is missing (run install.py install)" % paths.manifest)
        return None
    report.ok("manifest %s (version %s, %d files)" % (
        paths.manifest, manifest.get("version", "?"), len(manifest.get("files", {}))
    ))
    return manifest


def _doctor_files(paths: Paths, manifest: Dict, report: Report) -> None:
    for dest, meta in sorted(manifest.get("files", {}).items()):
        path = Path(dest)
        if not _lexists(path):
            report.fail("missing file: %s" % path)
            continue
        if path.is_symlink() or not path.is_file():
            report.fail("not a regular file: %s" % path)
            continue
        actual = _sha256_file(path)
        if actual != meta.get("sha256"):
            report.fail("modified since install: %s (reinstall or rollback)" % path)
            continue
        actual_mode = _mode(path)
        if actual_mode != meta.get("mode"):
            report.warn("mode %04o differs from manifest %04o: %s" % (
                actual_mode or 0, meta.get("mode", 0), path
            ))
        if meta.get("mode", 0) & 0o100 and not (actual_mode or 0) & 0o100:
            report.fail("not executable: %s" % path)
    report.ok("checked %d managed files" % len(manifest.get("files", {})))


def _doctor_source(paths: Paths, root: Path, manifest: Optional[Dict], report: Report) -> None:
    if manifest is None:
        return
    stored_roots = manifest.get("roots")
    if isinstance(stored_roots, list):
        current_roots = sorted(str(item) for item in paths.file_roots())
        if sorted(str(item) for item in stored_roots) != current_roots:
            report.warn("installed under different XDG paths; run doctor with the install environment")
    has_desktop = any(
        Path(dest).name == "local-inference-switch.desktop"
        for dest in manifest.get("files", {})
    )
    try:
        version = package_version(root)
        entries = build_entries(root, paths, version, desktop_shortcut=has_desktop)
    except InstallerError as exc:
        report.warn("source tree not usable for comparison: %s" % exc)
        return
    if manifest.get("version") != version:
        report.warn("installed version %s differs from source version %s" % (
            manifest.get("version"), version
        ))
    installed = manifest.get("files", {})
    drift = 0
    missing = 0
    for entry in entries:
        if str(entry.dest) not in installed:
            missing += 1
            continue
        if installed[str(entry.dest)].get("sha256") != entry.digest:
            drift += 1
    if missing:
        report.warn("source has %d file(s) not installed (run install.py install)" % missing)
    if drift:
        report.warn("source differs from installed copy in %d file(s) (reinstall)" % drift)
    if not missing and not drift:
        report.ok("installed files match the source tree")


def _doctor_token(paths: Paths, report: Report) -> None:
    try:
        _require_contained(paths.token, paths.home, "control token")
    except InstallerError as exc:
        report.fail(str(exc))
        return
    state = _token_state(paths)
    if state == "valid":
        report.ok("control token is present, 0600 and private")
    elif state == "absent":
        report.warn("control token missing: %s (control API fails closed; run install)" % paths.token)
    else:
        report.fail(
            "control token is unsafe (symlink, not 0600, bad parent, or malformed): %s"
            % paths.token
        )


def _doctor_units(paths: Paths, manifest: Dict, report: Report) -> None:
    unit_paths = [
        Path(dest) for dest, meta in manifest.get("files", {}).items()
        if meta.get("kind") == "systemd"
    ]
    for unit in sorted(unit_paths):
        if not unit.is_file():
            continue
        text = unit.read_text(encoding="utf-8", errors="replace")
        first = _parse_exec_first(text, paths.home)
        if first and not os.path.exists(first):
            report.fail("unit %s references a missing executable: %s" % (unit.name, first))
        for key in ("WorkingDirectory", "ReadWritePaths"):
            match = re.search(r"^%s=(.*)$" % key, text, re.MULTILINE)
            if match:
                value = match.group(1).strip().replace("%h", str(paths.home))
                for item in value.split():
                    if item.startswith("/") and not os.path.exists(item):
                        report.warn("unit %s %s path is missing: %s" % (unit.name, key, item))
        if re.search(r"CUDA_VISIBLE_DEVICES=GPU-[0-9a-fA-F-]+", text):
            report.warn("unit %s pins a specific GPU UUID; verify on the target host" % unit.name)
    if unit_paths:
        report.ok("checked %d systemd user unit(s)" % len(unit_paths))
    executable = shutil.which("systemctl")
    if executable is None:
        report.warn("systemctl not found; units cannot be enabled from this account")
    else:
        try:
            result = subprocess.run(
                [executable, "--user", "show-environment"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
                check=False,
            )
            if result.returncode == 0:
                report.ok("systemd user bus is reachable")
            else:
                report.warn("systemd user bus is not reachable (units install but need a login)")
        except (OSError, subprocess.SubprocessError):
            report.warn("systemd user bus check failed")


def _doctor_icons(paths: Paths, manifest: Dict, report: Report) -> None:
    icons = [
        Path(dest) for dest, meta in manifest.get("files", {}).items()
        if meta.get("kind") == "icon"
    ]
    expected = {"engine-switcher.svg", "engine-switcher-tray.svg"}
    found = {path.name for path in icons}
    missing = sorted(expected - found)
    if missing:
        report.fail("icon assets not installed: %s" % ", ".join(missing))
    for icon in sorted(icons):
        if not icon.is_file():
            continue
        try:
            head = icon.read_text(encoding="utf-8", errors="replace")[:4096]
        except OSError:
            continue
        if "<svg" not in head and "<?xml" not in head:
            report.fail("icon does not look like SVG: %s" % icon)
    if not missing:
        report.ok("checked %d installed icon asset(s)" % len(icons))


def _doctor_launchers(paths: Paths, manifest: Dict, report: Report) -> None:
    launchers = [
        Path(dest) for dest, meta in manifest.get("files", {}).items()
        if meta.get("kind") == "launcher"
    ]
    for launcher in sorted(launchers):
        if not launcher.is_file():
            continue
        text = launcher.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"^Exec=(.*)$", text, re.MULTILINE)
        if not match:
            report.fail("launcher has no Exec line: %s" % launcher)
            continue
        command = match.group(1).strip()
        if command.startswith('"'):
            end = command.find('"', 1)
            first = command[1:end] if end > 0 else command
        else:
            first = command.split()[0]
        if not os.path.isabs(first) or not os.path.isfile(first) or not os.access(first, os.X_OK):
            report.fail("launcher points at a missing executable: %s -> %s" % (launcher, first))
        icon_match = re.search(r"^Icon=(.*)$", text, re.MULTILINE)
        if icon_match:
            icon_value = icon_match.group(1).strip()
            if not os.path.isabs(icon_value):
                if not (paths.icons / (icon_value + ".svg")).is_file():
                    report.fail(
                        "launcher icon is not installed: %s -> %s" % (launcher, icon_value)
                    )
    if launchers:
        report.ok("checked %d desktop launcher(s)" % len(launchers))


def _doctor_registry(paths: Paths, report: Report) -> None:
    configured = os.environ.get("LOCAL_MODELS_JSON")
    primary = Path(configured) if configured else paths.runtime_config / "local-models" / "models.json"
    candidates = [primary]
    fallback = paths.config / "local-models" / "models.json"
    if fallback != primary:
        candidates.append(fallback)
    registry = next((path for path in candidates if _lexists(path)), primary)
    if not _lexists(registry):
        report.warn("model registry missing (owner-provided): %s" % registry)
        return
    try:
        data = json.loads(registry.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        report.fail("model registry is not valid JSON: %s (%s)" % (registry, exc))
        return
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, list):
        report.fail("model registry has no models list: %s" % registry)
        return
    bad = []
    for model in models:
        if not isinstance(model, dict):
            bad.append("<not an object>")
            continue
        missing = [key for key in ("id", "port", "unit") if key not in model]
        if missing:
            bad.append("%s missing %s" % (model.get("id", "?"), ",".join(missing)))
    if bad:
        report.fail("model registry entries are incomplete: %s" % "; ".join(bad[:5]))
    else:
        report.ok("model registry parses (%d models): %s" % (len(models), registry))


def _doctor_portability(paths: Paths, manifest: Dict, root: Path, report: Report) -> None:
    hits: List[str] = []
    for dest, meta in manifest.get("files", {}).items():
        if meta.get("kind") not in {"bin", "adaptive", "systemd", "launcher"}:
            continue
        path = Path(dest)
        if meta.get("kind") == "adaptive" and "tests" in path.parts:
            continue  # fixtures intentionally use fake example paths
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for match in HOME_PATH_RE.finditer(text):
            if match.group(1) != paths.home.name:
                line = text.count("\n", 0, match.start()) + 1
                hits.append("%s:%d" % (path, line))
        if str(root) in text:
            hits.append("%s (source path)" % path)
    if hits:
        report.warn(
            "portability: %d hardcoded path(s) in installed files, e.g. %s"
            % (len(hits), ", ".join(sorted(set(hits))[:5]))
        )
    else:
        report.ok("no obvious hardcoded home paths in installed files")


def _doctor_python(paths: Paths, manifest: Dict, report: Report) -> None:
    if sys.version_info < (3, 9):
        report.fail("Python 3.9+ is required (running %s)" % sys.version.split()[0])
    else:
        report.ok("Python %s" % sys.version.split()[0])
    failures = 0
    for dest, meta in manifest.get("files", {}).items():
        if meta.get("kind") not in {"bin", "adaptive"}:
            continue
        path = Path(dest)
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        if path.suffix != ".py" and not source.startswith("#!"):
            continue
        try:
            compile(source, str(path), "exec")
        except SyntaxError as exc:
            report.fail("syntax error in %s:%s: %s" % (path, exc.lineno, exc.msg))
            failures += 1
    if not failures:
        report.ok("all installed Python files compile")
    try:
        import importlib.util
        if importlib.util.find_spec("PyQt6") is None:
            report.warn("PyQt6 is not importable; tray, picker and teams UI need it")
        else:
            report.ok("PyQt6 is importable")
    except (ImportError, ValueError):
        report.warn("PyQt6 check could not run")


def _doctor_weights(manifest: Dict, report: Report) -> None:
    suspicious = []
    for dest, meta in manifest.get("files", {}).items():
        path = Path(dest)
        if path.suffix.lower() in EXCLUDED_SUFFIXES - {".pyc", ".pyo"}:
            suspicious.append(str(path))
            continue
        try:
            if path.stat().st_size > MAX_PAYLOAD:
                suspicious.append(str(path))
        except OSError:
            pass
    if suspicious:
        report.fail("installer packaged suspicious large/weight files: %s" % ", ".join(suspicious[:5]))
    else:
        report.ok("no model weights or oversized payloads in the manifest")


def cmd_doctor(args: argparse.Namespace) -> int:
    paths = resolve_paths()
    report = Report()
    info("engine-switcher doctor for %s" % paths.home)
    manifest = _doctor_manifest(paths, report)
    if manifest is not None:
        _doctor_files(paths, manifest, report)
        _doctor_units(paths, manifest, report)
        _doctor_launchers(paths, manifest, report)
        _doctor_icons(paths, manifest, report)
        _doctor_portability(paths, manifest, _absolute(str(args.root)), report)
        _doctor_python(paths, manifest, report)
        _doctor_weights(manifest, report)
    _doctor_source(paths, _absolute(str(args.root)), manifest, report)
    _doctor_token(paths, report)
    _doctor_registry(paths, report)
    for directory in (
        paths.runtime_config / "local-models",
        paths.home / ".local/state/local-model",
        paths.home / ".local/state/adaptive",
    ):
        if directory.is_dir():
            report.ok("runtime directory present: %s" % directory)
        else:
            report.warn("runtime directory missing: %s (run install.py install)" % directory)
    print(
        "[summary] %d ok, %d warn, %d fail"
        % (report.ok_count, report.warn_count, report.fail_count)
    )
    if report.fail_count:
        return 1
    if args.strict and report.warn_count:
        return 1
    return 0


# --------------------------------------------------------------------------
# CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Portable per-user installer for the local engine switcher.",
    )
    parser.add_argument("--version", action="version", version=PACKAGE + " installer " + DEFAULT_VERSION)
    sub = parser.add_subparsers(dest="command")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--version", action="version", version=PACKAGE + " installer " + DEFAULT_VERSION)
    common.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="source tree root (default: this script's directory)")
    common.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    common.add_argument("--no-systemctl", action="store_true", help="do not call systemctl")

    install = sub.add_parser("install", parents=[common], help="install or upgrade")
    install.add_argument("--adopt", action="store_true",
                         help="back up and take ownership of unowned destination files")
    install.add_argument("--force", action="store_true", help="overwrite modified managed/stale files")
    install.add_argument("--enable", action="store_true",
                         help="enable installed user units at login (never starts them)")
    install.add_argument("--no-desktop-shortcut", action="store_true",
                         help="do not create ~/Desktop/local-inference-switch.desktop")
    install.set_defaults(func=cmd_install)

    uninstall = sub.add_parser("uninstall", parents=[common], help="remove managed files")
    uninstall.add_argument("--force", action="store_true", help="remove modified managed files too")
    uninstall.add_argument("--purge", action="store_true",
                           help="also delete installer backups/manifest (never token or models)")
    uninstall.set_defaults(func=cmd_uninstall)

    rollback = sub.add_parser("rollback", parents=[common], help="revert the latest install/uninstall")
    rollback.add_argument("--force", action="store_true", help="revert even if files changed afterwards")
    rollback.set_defaults(func=cmd_rollback)

    doctor = sub.add_parser("doctor", parents=[common], help="check the installed system")
    doctor.add_argument("--strict", action="store_true", help="treat warnings as failure")
    doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        arguments = ["install"]
    elif arguments[0].startswith("-") and arguments[0] not in ("-h", "--help"):
        arguments = ["install", *arguments]
    parser = _parser()
    args = parser.parse_args(arguments)
    if not hasattr(args, "func"):
        parser.print_help()
        return 2
    try:
        return int(args.func(args))
    except InstallerError as exc:
        print("[fail] " + str(exc))
        return 1
    except KeyboardInterrupt:
        print("[fail] interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

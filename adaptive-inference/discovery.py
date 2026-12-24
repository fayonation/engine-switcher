#!/usr/bin/python3
"""ES2 discovery — one read-only sampler and identity model.

The tray, the model widget and the memory dialog share this module so they
report the same clients, the same classification and the same *sample ID*
for one hardware instant. It is deliberately dependency-free (stdlib only)
and never writes a file.

Portable paths — every host-specific location is an override, so a clean
account works without Fay's hardcoded paths (ES6 foundation):

  ES_PROC_ROOT             process tree root            (default /proc)
  ES_MODEL_ROOTS           os.pathsep model roots       (default ~/ai-workspace/Models)
  ES_REGISTRY              models.json registry
  ES_MAYA_CONFIG_GLOB      Maya config glob
  ES_COMFY_URL             ComfyUI base URL             (default 127.0.0.1:8188)
  ES_MAESTRO_URL           verified Maestro controller URL (no default)
  ES_DRIVER_RESERVE_MIB    driver reserve estimate      (default 0)
  ES_ACTIVE_TTL_S / ES_IDLE_TTL_S   sample cache ages
  ES_LIBRARY_ROWS / ES_LIBRARY_CLIENTS   bounded library payload sizes
  ES_PROCESS_ONLY_MIN_MIB  prominent unknown-client floor (default 256)

A snapshot never contains raw argv, prompts, request bodies or keys. Public
process records carry the executable basename (``argv0``) and an argument
count only; internal parsing happens before the record is built.

States: installed, referenced, loading, resident, active, cached, unknown.
Residency comes only from a live process or a verified endpoint — never from
the index or a history file alone.
"""

import hashlib
import glob as globmod
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_MODEL_ROOTS = ("~/ai-workspace/Models",)
PROC_ROOT = Path(os.environ.get("ES_PROC_ROOT", "/proc"))
ACTIVE_TTL_S = float(os.environ.get("ES_ACTIVE_TTL_S", "3"))
IDLE_TTL_S = float(os.environ.get("ES_IDLE_TTL_S", "20"))
DRIVER_RESERVE_MIB = int(os.environ.get("ES_DRIVER_RESERVE_MIB", "0") or 0)
PROBE_TIMEOUT_S = float(os.environ.get("ES_PROBE_TIMEOUT_S", "1.2"))
MAX_INDEX_FILES = int(os.environ.get("ES_MAX_INDEX_FILES", "20000"))
# Desktop/compositor GPU users with a small mapping are not model clients;
# an unknown model client is one holding a real allocation.
PROCESS_ONLY_MIN_MIB = int(os.environ.get("ES_PROCESS_ONLY_MIN_MIB", "256"))
# Bounded output for the memory dialog: rows, minor clients, and JSON size.
LIBRARY_ROWS_MAX = int(os.environ.get("ES_LIBRARY_ROWS", "400"))
LIBRARY_CLIENTS_MAX = int(os.environ.get("ES_LIBRARY_CLIENTS", "20"))
# CPU-only discovery bounds: processes scanned and clients returned.
MAX_PROCESS_SCAN = int(os.environ.get("ES_MAX_PROCESS_SCAN", "4096"))
CPU_CLIENTS_MAX = int(os.environ.get("ES_CPU_CLIENTS", "32"))
UNIT_TIMEOUT_S = 2.0

WEIGHT_SUFFIXES = (".gguf", ".ggml", ".safetensors", ".basalt", ".ninfer",
                   ".bin", ".pth", ".pt", ".onnx", ".ckpt")
MODEL_FLAGS = ("--model", "-m", "--model-path", "--model-file", "--checkpoint",
               "--ckpt", "--draft", "--draft-model", "--mmproj", "--lora",
               "--weights")
SHARD_RE = re.compile(r"-\d{5}-of-\d{5}(\.[a-z0-9]+)?$", re.I)
# One decode-speed line shape for every engine log (Maya, llama.cpp, vLLM/Basalt).
SPEED_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens?/s|tokens? per second|t/s)", re.I)
# Ordered: specific engines first, because "polystrata" contains "strata".
ENGINE_SIGNATURES = (
    ("maya", re.compile(r"build/maya(\s|$)|maya\.py|serve/server\.py|/maya/", re.I)),
    ("ninfer-all", re.compile(r"ninfer-serve|ninfer-linux|\.ninfer(\s|$)", re.I)),
    ("prism-bonsai", re.compile(r"llama-prism|llama\.cpp-bonsai", re.I)),
    ("basalt", re.compile(r"basalt", re.I)),
    ("xolotl", re.compile(r"xolotl", re.I)),
    ("polystrata", re.compile(r"polystrata", re.I)),
    ("strata", re.compile(r"strata", re.I)),
    ("llama.cpp", re.compile(r"llama-server|llama-cli|llama\.cpp", re.I)),
    ("ollama", re.compile(r"ollama", re.I)),
    ("vllm", re.compile(r"vllm", re.I)),
    ("sglang", re.compile(r"sglang", re.I)),
    ("tgi", re.compile(r"text-generation-launcher", re.I)),
    ("comfyui", re.compile(r"comfyui|comfy\.py", re.I)),
    ("maestro", re.compile(r"maestro", re.I)),
)
SERVING_ENGINES = {"llama.cpp", "ollama", "vllm", "tgi", "sglang", "strata",
                   "basalt", "tandem", "maya", "polystrata", "xolotl",
                   "ninfer-all", "prism-bonsai", "prism-bonsai-gpu",
                   "prism-bonsai-27b"}
UNKNOWN = "unknown"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_CACHE = {}


# --------------------------------------------------------------------------
# Portable locations
# --------------------------------------------------------------------------
def expand(path):
    return Path(str(path)).expanduser()


def model_roots():
    """Configured model roots.

    Portable default: ``~/ai-workspace/Models`` (never one machine's ``/mnt`` path).
    ``ES_MODEL_ROOTS`` accepts an os.pathsep list and wins; the legacy
    ``LOCAL_MODEL_ROOTS`` name is honoured for existing installs.
    """
    raw = os.environ.get("ES_MODEL_ROOTS") or os.environ.get("LOCAL_MODEL_ROOTS")
    patterns = raw.split(os.pathsep) if raw else DEFAULT_MODEL_ROOTS
    return tuple(expand(p) for p in patterns if p and p.strip())


def registry_path():
    override = os.environ.get("ES_REGISTRY")
    if override:
        return expand(override)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "local-models" / "models.json"


def command_path(name, env_var=None):
    """First existing executable for a portable install, or None.

    Checks the explicit override, ``~/.local/bin``, PATH, and the usual
    system prefixes; no single user's home is assumed.
    """
    candidates = []
    override = os.environ.get(env_var) if env_var else None
    if override:
        candidates.append(expand(override))
    candidates.append(Path.home() / ".local" / "bin" / name)
    for prefix in ("/usr/local/bin", "/usr/bin", "/bin"):
        candidates.append(Path(prefix) / name)
    found = shutil.which(name)
    if found:
        candidates.append(Path(found))
    return next((p for p in candidates if p.is_file()), None)


def adaptive_dirs():
    """Import locations for this module's siblings, portable and ordered."""
    here = Path(__file__).resolve().parent
    dirs = [here, here.parent / "adaptive-inference"]
    for env in ("ES_ADAPTIVE_DIR", "ES_ADAPTIVE_INFERENCE"):
        if os.environ.get(env):
            dirs.append(expand(os.environ[env]))
    dirs.append(Path.home() / ".agents" / "scripts" / "adaptive-inference")
    xdg = os.environ.get("XDG_DATA_HOME")
    dirs.append((Path(xdg) if xdg else Path.home() / ".local" / "share")
                / "adaptive-inference")
    out = []
    for directory in dirs:
        if directory not in out:
            out.append(directory)
    return out


def load_registry(path=None):
    """Registry rows for naming units; [] when unreadable (never fatal)."""
    try:
        data = json.loads(Path(path or registry_path()).read_text())
        rows = data.get("models")
        return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []
    except (OSError, ValueError, TypeError, AttributeError):
        return []


# --------------------------------------------------------------------------
# /proc identity
# --------------------------------------------------------------------------
def _read(path):
    try:
        return Path(path).read_text(errors="replace")
    except OSError:
        return ""


def cmdline(pid, proc_root=None):
    """Raw argv for internal parsing; never put this in a public record."""
    try:
        raw = (Path(proc_root or PROC_ROOT) / str(pid) / "cmdline").read_bytes()
    except OSError:
        return ""
    return raw.replace(b"\0", b" ").decode("utf-8", "replace").strip()


def boot_id(proc_root=None):
    """Kernel boot ID; with the start time it makes PID reuse unambiguous."""
    return _read(Path(proc_root or PROC_ROOT) / "sys/kernel/random/boot_id").strip()


def process_stat(pid, proc_root=None):
    """(comm, ppid, starttime) from /proc/<pid>/stat, or None if gone."""
    raw = _read(Path(proc_root or PROC_ROOT) / str(pid) / "stat")
    if not raw:
        return None
    try:
        head, tail = raw.rsplit(")", 1)
        comm = head.split("(", 1)[1]
        fields = tail.split()
        return comm, int(fields[1]), fields[19]
    except (IndexError, ValueError):
        return None


def parent_pid(pid, proc_root=None):
    stat = process_stat(pid, proc_root)
    return stat[1] if stat else None


def service_unit(cgroup_text):
    """Innermost systemd .service of a cgroup (user managers flattened)."""
    for part in reversed((cgroup_text or "").strip().split("/")):
        if part.endswith(".service") and not part.startswith("user@"):
            return part
    return ""


def unit_of(pid, proc_root=None):
    return service_unit(_read(Path(proc_root or PROC_ROOT) / str(pid) / "cgroup"))


def memory_mib(pid, proc_root=None):
    """RSS plus on-demand PSS/private breakdown; missing fields stay None."""
    base = Path(proc_root or PROC_ROOT) / str(pid)
    out = {"rss_mib": None, "pss_mib": None, "private_mib": None}
    for line in _read(base / "status").splitlines():
        if line.startswith("VmRSS:"):
            out["rss_mib"] = int(line.split()[1]) // 1024
            break
    private = pss = 0
    try:
        for line in _read(base / "smaps_rollup").splitlines():
            key, _, value = line.partition(":")
            if key in ("Private_Clean", "Private_Dirty"):
                private += int(value.split()[0])
            elif key == "Pss":
                pss += int(value.split()[0])
    except (ValueError, IndexError):
        return out
    if private:
        out["private_mib"] = round(private / 1024, 1)
    if pss:
        out["pss_mib"] = round(pss / 1024, 1)
    return out


def listening_ports(pid, proc_root=None):
    """Listening TCP ports owned by pid, via its own socket inodes."""
    root = Path(proc_root or PROC_ROOT)
    inodes = set()
    try:
        for fd in (root / str(pid) / "fd").iterdir():
            try:
                link = os.readlink(fd)
            except OSError:
                continue
            if link.startswith("socket:["):
                inodes.add(link[len("socket:["):-1])
    except OSError:
        return []
    ports = []
    for table in (root / str(pid) / "net/tcp", root / str(pid) / "net/tcp6",
                  root / "net/tcp", root / "net/tcp6"):
        for line in _read(table).splitlines()[1:]:
            parts = line.split()
            if len(parts) < 10 or parts[3] != "0A":     # LISTEN
                continue
            if parts[9] not in inodes:
                continue
            try:
                port = int(parts[1].split(":")[1], 16)
            except (ValueError, IndexError):
                continue
            if port not in ports:
                ports.append(port)
    return ports


# --------------------------------------------------------------------------
# Engine and model identity
# --------------------------------------------------------------------------
def detect_engine(argv_or_text):
    """Known executable/argument signature; None for unknown GPU clients."""
    text = argv_or_text or ""
    for engine, pattern in ENGINE_SIGNATURES:
        if pattern.search(text):
            return engine
    return None


def get_arg(cmdline_text, flag):
    """Value of flag (``--flag value`` or ``--flag=value``); "" otherwise."""
    try:
        args = shlex.split(cmdline_text)
    except ValueError:
        return ""
    for index, arg in enumerate(args):
        if arg == flag and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith(flag + "="):
            return arg[len(flag) + 1:]
    return ""


def weight_paths(cmdline_text):
    """Every weight file named on the command line (two weights -> two paths)."""
    try:
        args = shlex.split(cmdline_text)
    except ValueError:
        return []
    found = []
    for index, arg in enumerate(args):
        if "=" in arg and arg.startswith("-"):
            flag, _, value = arg.partition("=")
            if flag in MODEL_FLAGS and value.lower().endswith(WEIGHT_SUFFIXES):
                found.append(value)
        elif arg in MODEL_FLAGS and index + 1 < len(args):
            value = args[index + 1]
            if value.lower().endswith(WEIGHT_SUFFIXES):
                found.append(value)
    # NInfer takes its .ninfer checkpoint as a positional argument.
    for arg in args:
        if (not arg.startswith("-") and arg.lower().endswith(".ninfer")
                and arg not in found):
            found.append(arg)
    return found


def model_names(cmdline_text, engine=None):
    """Deduplicated weight basenames; served alias is separate."""
    names = []
    for path in weight_paths(cmdline_text):
        name = os.path.basename(path)
        if name not in names:
            names.append(name)
    if not names:
        alias = (get_arg(cmdline_text, "-a") or get_arg(cmdline_text, "--alias")
                 or get_arg(cmdline_text, "--served-model-name")
                 or get_arg(cmdline_text, "--model-id"))
        if alias:
            names.append(os.path.basename(alias))
    return names


def served_name(cmdline_text):
    return (get_arg(cmdline_text, "-a") or get_arg(cmdline_text, "--alias")
            or get_arg(cmdline_text, "--served-model-name")
            or get_arg(cmdline_text, "--model-id"))


def served_model(port, probe=None):
    """Served model id from the engine's own API (Maya/Ollama /api/ps first,
    else the OpenAI-style /v1/models that llama.cpp, Basalt and vLLM serve)."""
    probe = probe or http_json
    data = probe(f"http://127.0.0.1:{port}/api/ps")
    if isinstance(data, dict):
        rows = data.get("models") or []
        if rows and isinstance(rows[0], dict):
            maya = rows[0].get("maya") or {}
            label = maya.get("title") or rows[0].get("name")
            if label:
                return label
    data = probe(f"http://127.0.0.1:{port}/v1/models")
    if isinstance(data, dict):
        ids = [row.get("id") for row in (data.get("data") or [])
               if isinstance(row, dict) and row.get("id")]
        if ids:
            return ids[0]
    return None


def log_candidates(pid, cmdline_text, parent_cmdline="", proc_root=None):
    """Where an engine's live log may live, even when launched by hand.

    Covers a ``--config`` JSON ``log`` field, ``--log-file``/``--log``,
    ``*.log`` files in the process cwd, and a directly launched Maya engine
    whose config arguments appear in its own command line. The Maya config
    location is a portable glob, not one version path.
    """
    root = Path(proc_root or PROC_ROOT)
    found = []

    def log_field(text):
        config = get_arg(text, "--config")
        if config:
            try:
                log = json.loads(Path(config).read_text()).get("log")
                if isinstance(log, str):
                    found.append(log)
            except (OSError, ValueError, AttributeError):
                pass
        for flag in ("--log-file", "--log"):
            value = get_arg(text, flag)
            if value:
                found.append(value)

    log_field(cmdline_text)
    log_field(parent_cmdline)
    try:
        found += [str(path) for path in (root / str(pid) / "cwd").glob("*.log")]
    except OSError:
        pass
    glob_pattern = os.environ.get("ES_MAYA_CONFIG_GLOB") or str(
        Path.home() / ".local" / "opt" / "maya" / "*" / "maya-*.json")
    try:
        for config in globmod.glob(os.path.expanduser(glob_pattern)):
            data = json.loads(Path(config).read_text())
            paths = [str(arg) for arg in (data.get("args") or [])
                     if isinstance(arg, str) and arg.startswith("/")]
            if paths and any(path in cmdline_text for path in paths) \
                    and isinstance(data.get("log"), str):
                found.append(data["log"])
    except (OSError, ValueError, AttributeError):
        pass
    out = []
    for path in found:
        if path not in out and Path(path).exists():
            out.append(path)
    return out


def live_tok_s(engine, pid, cmdline_text, parent_cmdline="", extra_logs=(),
               proc_root=None):
    """Last plausible decode speed from the engine's own logs.

    Works for manually launched engines too (no registration or API needed).
    ``extra_logs`` lets a registered row name its log directly. Strata/Xolotl
    prefill lines in the same shape are skipped: they are prompt rates.
    """
    paths = list(extra_logs) + log_candidates(pid, cmdline_text,
                                             parent_cmdline, proc_root)
    for path in paths:
        try:
            with open(path, "rb") as handle:
                handle.seek(0, 2)
                handle.seek(max(0, handle.tell() - 16384))
                tail = handle.read().decode("utf-8", "replace")
        except OSError:
            continue
        for line in reversed(tail.splitlines()):
            if "serve: prompt " in line:
                continue
            for value in reversed(SPEED_RE.findall(line)):
                try:
                    speed = float(value)
                except ValueError:
                    continue
                if 0 < speed < 1000:
                    return speed
    return None


def model_key(name):
    """Compare installed files with process identities (shard/stem tolerant)."""
    base = os.path.basename(str(name or "")).lower()
    base = SHARD_RE.sub("", base)
    for suffix in WEIGHT_SUFFIXES:
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def redact_argv(cmdline_text):
    """Display copy of argv with secret-bearing values removed.

    Kept for diagnostics only: public records carry no argv at all, because a
    raw command line can contain ``--api-key`` or tokens.
    """
    try:
        args = shlex.split(cmdline_text)
    except ValueError:
        return "[unparsable]"
    secret_flags = ("--api-key", "--token", "--password", "--secret")
    out = []
    hide = False
    for arg in args:
        if hide:
            out.append("[redacted]")
            hide = False
            continue
        if arg in secret_flags:
            out.append(arg)
            hide = True
            continue
        if any(arg.startswith(flag + "=") for flag in secret_flags):
            out.append(arg.partition("=")[0] + "=[redacted]")
            continue
        out.append(arg)
    return " ".join(out)


def process_record(pid, proc_root=None, boot=None, memory=False):
    """Public identity for one live process; raw argv never leaves here."""
    stat = process_stat(pid, proc_root)
    if stat is None:
        return None
    comm, ppid, start = stat
    raw = cmdline(pid, proc_root)
    engine = detect_engine(raw) or detect_engine(comm)
    record = {
        "pid": pid, "start": start, "boot": boot if boot is not None else boot_id(proc_root),
        "ppid": ppid, "argv0": _argv0(raw),
        "argc": len(raw.split()), "engine": engine,
        "models": model_names(raw, engine), "served": served_name(raw),
        "unit": unit_of(pid, proc_root),
        "state": "process", "placement": "cpu",
        "report_only": engine is None,
    }
    record["ports"] = listening_ports(pid, proc_root)
    if memory:
        record.update(memory_mib(pid, proc_root))
    return record


def _argv0(cmdline_text):
    try:
        args = shlex.split(cmdline_text)
    except ValueError:
        return ""
    return os.path.basename(args[0]) if args else ""


def identity_of(record):
    """One stable line per live client; allocation sizes and names excluded."""
    return "|".join(str(part) for part in (
        record.get("pid"), record.get("start"), record.get("boot"),
        record.get("engine") or UNKNOWN,
        ",".join(record.get("models") or []) or record.get("served") or "",
        record.get("gpu_uuid") or "",
    ))


def sample_id(records):
    """Short hardware-sample ID: identical inputs -> identical ID.

    The tray and the widget compute this from the same live client set, so a
    snapshot shown in one view is identifiable in the other.
    """
    lines = sorted(identity_of(record) for record in records or [] if record)
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    return "es-" + digest[:12]


# --------------------------------------------------------------------------
# GPU sampling
# --------------------------------------------------------------------------
def _default_run(cmd, timeout=1.5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None


def _mib(value):
    try:
        number = int(float(str(value).strip()))
        return number if number >= 0 else None
    except (ValueError, TypeError):
        return None


def parse_cards(text):
    """--query-gpu=uuid,memory.total,memory.used,name rows."""
    cards = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) < 4:
            continue
        total, used = _mib(parts[1]), _mib(parts[2])
        if total is None:
            continue
        cards.append({"uuid": parts[0], "total_mib": total,
                      "used_mib": used, "name": parts[3]})
    return cards


def parse_compute_apps(text):
    """--query-compute-apps=gpu_uuid,pid,process_name,used_memory rows."""
    rows = []
    for line in (text or "").splitlines():
        parts = [part.strip() for part in line.split(",", 3)]
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        mib = _mib(parts[3])
        if mib is None:
            continue
        rows.append({"uuid": parts[0], "pid": int(parts[1]),
                     "name": os.path.basename(parts[2]), "mib": mib,
                     "kinds": {"compute"}})
    return rows


def parse_pmon(text, cards=()):
    """nvidia-smi pmon rows (graphics and compute) with memory in MiB."""
    rows = []
    for line in (text or "").splitlines():
        if line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 5 or not fields[0].isdigit() or not fields[1].isdigit():
            continue
        mib = _mib(fields[4])
        if mib is None:                      # graphics paused: no memory figure
            continue
        index = int(fields[0])
        uuid = cards[index]["uuid"] if 0 <= index < len(cards) else ""
        rows.append({"uuid": uuid, "pid": int(fields[1]),
                     "name": os.path.basename(fields[5]) if len(fields) > 5 else "",
                     "mib": mib, "kinds": {"graphics"}})
    return rows


def merge_clients(compute_rows, pmon_rows):
    """Deduplicate one PID seen as both graphics and compute client.

    Memory is the larger single figure, never the sum, so a card's client
    total is never double counted.
    """
    merged = {}
    for row in list(compute_rows) + list(pmon_rows):
        key = (row.get("uuid") or "", row["pid"])
        current = merged.get(key)
        if current is None:
            current = {"pid": row["pid"], "uuid": row.get("uuid") or "",
                       "name": row.get("name") or "", "mib": row.get("mib"),
                       "kinds": set()}
            merged[key] = current
        current["kinds"] |= row["kinds"]
        if row.get("mib") is not None:
            current["mib"] = (row["mib"] if current["mib"] is None
                              else max(current["mib"], row["mib"]))
        current["name"] = current["name"] or row.get("name") or ""
    rows = []
    for current in merged.values():
        current["kinds"] = sorted(current["kinds"])
        rows.append(current)
    return rows


def gpu_state(run=None):
    """Cards, deduplicated clients, and reserve vs unattributed usage.

    Returns None when nvidia-smi fails or is unparsable (a failed probe is
    unknown, never zero usage).
    """
    runner = run or _default_run
    cards_proc = runner(["nvidia-smi", "--query-gpu=uuid,memory.total,"
                         "memory.used,name", "--format=csv,noheader,nounits"])
    if cards_proc is None or cards_proc.returncode != 0:
        return None
    cards = parse_cards(cards_proc.stdout)
    if not cards:
        return None
    compute_proc = runner(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,"
                           "process_name,used_memory",
                           "--format=csv,noheader,nounits"])
    pmon_proc = runner(["nvidia-smi", "pmon", "-s", "m", "-c", "1"])
    clients = merge_clients(
        parse_compute_apps(compute_proc.stdout) if compute_proc else [],
        parse_pmon(pmon_proc.stdout, cards) if pmon_proc else [])
    total = sum(card["total_mib"] for card in cards)
    used = sum(card["used_mib"] or 0 for card in cards)
    client_mib = sum(client["mib"] or 0 for client in clients)
    return {
        "cards": cards, "clients": clients,
        "total_mib": total, "used_mib": used, "free_mib": total - used,
        "client_mib": client_mib, "reserved_mib": DRIVER_RESERVE_MIB,
        "unattributed_mib": max(0, used - client_mib - DRIVER_RESERVE_MIB),
    }


# --------------------------------------------------------------------------
# Memory
# --------------------------------------------------------------------------
def memory_state(proc_root=None):
    """MemAvailable, swap, and PSI pressure; missing samples stay unknown."""
    root = Path(proc_root or PROC_ROOT)
    out = {"total_mib": None, "available_mib": None, "used_mib": None,
           "swap_total_mib": None, "swap_free_mib": None,
           "swap_in": None, "swap_out": None, "pressure": {}}
    fields = {}
    for line in _read(root / "meminfo").splitlines():
        key, _, value = line.partition(":")
        if value.strip():
            fields[key] = value.split()[0]
    def mib(key):
        try:
            return int(fields[key]) // 1024
        except (KeyError, ValueError):
            return None
    total, available = mib("MemTotal"), mib("MemAvailable")
    out.update(total_mib=total, available_mib=available,
               swap_total_mib=mib("SwapTotal"), swap_free_mib=mib("SwapFree"))
    if total is not None and available is not None:
        out["used_mib"] = total - available
    for line in _read(root / "vmstat").splitlines():
        key, _, value = line.partition(" ")
        if key == "pswpin":
            out["swap_in"] = int(value) if value.strip().isdigit() else None
        elif key == "pswpout":
            out["swap_out"] = int(value) if value.strip().isdigit() else None
    for name in ("cpu", "memory", "io"):
        text = _read(root / "pressure" / name)
        summary = next((line.strip() for line in text.splitlines()
                        if line.startswith("some")), "")
        if summary:
            out["pressure"][name] = summary
    return out


# --------------------------------------------------------------------------
# Model library index
# --------------------------------------------------------------------------
def _entry_key(path):
    try:
        info = path.stat()
    except OSError:
        return None
    return info.st_dev, info.st_ino


def index_models(roots=None, previous=None, now=None):
    """Incrementally index configured roots; dedupe symlinks and shards.

    ``previous`` is a prior ``index_models()`` result. Unchanged files keep
    their earlier ``checked_at`` (no re-derivation), and a missing or
    unplugged root is flagged instead of raising.
    """
    now = time.time() if now is None else now
    previous_models = {}
    if isinstance(previous, dict):
        for entry in previous.get("models") or []:
            for real in entry.get("reals") or ([entry.get("real")] if entry.get("real") else []):
                previous_models[real] = entry
    groups = {}
    seen_inodes = {}
    root_rows = []
    duplicates = []
    errors = []
    count = 0
    candidates = []
    for root in (roots if roots is not None else model_roots()):
        root = Path(root)
        if not root.is_dir():
            root_rows.append({"path": str(root), "exists": False})
            errors.append(f"library missing: {root}")
            continue
        root_rows.append({"path": str(root), "exists": True})
        for path in root.rglob("*"):
            if count >= MAX_INDEX_FILES:
                errors.append(f"library index truncated at {MAX_INDEX_FILES} files")
                break
            if path.is_file() and path.name.lower().endswith(WEIGHT_SUFFIXES):
                candidates.append(path)
                count += 1
    # Deterministic: a real file is the canonical path for its inode, and a
    # symlink to it is the duplicate, whatever order the tree walk returned.
    candidates.sort(key=lambda path: (path.is_symlink(), str(path)))
    for path in candidates:
        key = _entry_key(path)
        if key is None:
            continue
        if key in seen_inodes:
            if seen_inodes[key] != str(path):
                duplicates.append({"real": str(path.resolve()),
                                   "also": seen_inodes[key]})
            continue
        seen_inodes[key] = str(path)
        name = path.name
        group = SHARD_RE.sub("", name)
        base = os.path.splitext(group)[0]
        group_key = (str(path.parent.resolve()), model_key(base))
        entry = groups.get(group_key)
        stat = path.stat()
        if entry is None:
            entry = {"path": str(path), "real": str(path.resolve()), "name": base,
                     "size": 0, "mtime_ns": 0, "shards": [],
                     "reals": [], "engine_hint": engine_hint(name),
                     "checked_at": now, "unchanged": False}
            groups[group_key] = entry
        entry["size"] += stat.st_size
        entry["mtime_ns"] = max(entry["mtime_ns"], stat.st_mtime_ns)
        entry["shards"].append(name)
        entry["reals"].append(str(path.resolve()))
    models = []
    for entry in groups.values():
        old = next((previous_models[real] for real in entry["reals"]
                    if real in previous_models), None)
        if old and old.get("size") == entry["size"] and old.get("mtime_ns") == entry["mtime_ns"]:
            entry["checked_at"] = old.get("checked_at", now)
            entry["unchanged"] = True
        if len(entry["shards"]) > 1:
            entry["name"] = SHARD_RE.sub("", entry["shards"][0])
        models.append(entry)
    return {"models": models, "roots": root_rows,
            "missing_roots": [row["path"] for row in root_rows if not row["exists"]],
            "duplicates": duplicates, "errors": errors, "indexed_at": now}


def engine_hint(name):
    lowered = name.lower()
    if lowered.endswith(".gguf") or lowered.endswith(".ggml"):
        return "llama.cpp"
    if lowered.endswith(".safetensors"):
        return "transformers"
    if lowered.endswith(".basalt"):
        return "basalt"
    if lowered.endswith(".ninfer"):
        return "ninfer-all"
    return ""


def mapped_weights(pid, proc_root=None):
    """Weight files the process has actually mapped (maps, not argv).

    A path merely mentioned in the command line is not residency evidence;
    an mmap of a checkpoint is. Deleted mappings keep their path.
    """
    base = Path(proc_root or PROC_ROOT) / str(pid)
    found = []
    for line in _read(base / "maps").splitlines():
        fields = line.split(None, 5)
        if len(fields) < 6:
            continue
        perms = fields[1]
        if "x" in perms:
            continue                     # executable mapping, not a weight
        path = fields[5].strip()
        if path.endswith(" (deleted)"):
            path = path[: -len(" (deleted)")]
        if not path.startswith("/") or not path.lower().endswith(WEIGHT_SUFFIXES):
            continue
        if path not in found:
            found.append(path)
    return found


# Registry keys that may name a weight file for a unit (registry evidence,
# never a command line).
REGISTRY_MODEL_KEYS = ("model_path", "model_file", "file", "weights")


def registry_model_path(row):
    for key in REGISTRY_MODEL_KEYS:
        value = row.get(key) if isinstance(row, dict) else None
        if isinstance(value, str) and value.startswith("/") \
                and value.lower().endswith(WEIGHT_SUFFIXES):
            return value
    return ""


def unit_states(units, run=None):
    """ActiveState for the requested user units; {} when unreadable.

    Unit evidence is only used when it was actually read: a failed call is
    unknown, never "active".
    """
    names = [unit for unit in units
             if isinstance(unit, str) and unit.endswith(".service")]
    if not names:
        return {}
    proc = (run or _default_run)(["systemctl", "--user", "show", "--no-pager",
                                   "--property=Id,ActiveState", "--", *names],
                                  UNIT_TIMEOUT_S)
    if proc is None or proc.returncode != 0:
        return {}
    states = {}
    for block in (proc.stdout or "").strip().split("\n\n"):
        props = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        unit = props.get("Id")
        if unit in names and props.get("ActiveState"):
            states[unit] = props["ActiveState"]
    return states


def cpu_model_records(*, proc_root=None, registry=(), units=None,
                      exclude_pids=(), boot=None, memory=True, limit=None):
    """CPU-only model processes, identified strictly.

    Required: a known engine executable/unit signature, plus evidence that
    is *not* the command line — a mapped weight file, or a registered unit
    whose state was actually read. A model path that only appears in argv is
    never residency. Processes already in ``exclude_pids`` (GPU clients or
    explicit extras) are skipped, so no client is counted twice.

    Returns ``(records, notes)``; scanning is bounded by
    ``MAX_PROCESS_SCAN`` and the caller's ``limit`` (``CPU_CLIENTS_MAX``).
    """
    root = Path(proc_root or PROC_ROOT)
    limit = CPU_CLIENTS_MAX if limit is None else max(0, int(limit))
    unit_rows = {}
    for row in registry or ():
        if isinstance(row, dict) and isinstance(row.get("unit"), str):
            unit_rows[row["unit"]] = row
    excluded = {int(pid) for pid in exclude_pids or () if str(pid).isdigit()}
    excluded |= {os.getpid(), os.getppid()}
    records = []
    notes = []
    scanned = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return [], ["process tree unreadable"]
    for entry in entries:
        if not entry.name.isdigit():
            continue
        scanned += 1
        if scanned > MAX_PROCESS_SCAN:
            notes.append(f"process scan truncated at {MAX_PROCESS_SCAN}")
            break
        pid = int(entry.name)
        if pid in excluded:
            continue
        record = process_record(pid, root, boot=boot, memory=False)
        if record is None:
            continue
        engine = record.get("engine")
        row = unit_rows.get(record.get("unit") or "")
        if engine not in SERVING_ENGINES and row is None:
            continue
        mapped = mapped_weights(pid, root)
        state = (units or {}).get(record.get("unit") or "")
        if mapped:
            record["models"] = list(dict.fromkeys(os.path.basename(path)
                                                  for path in mapped))
            record["state"] = "resident"
            record["evidence"] = "mapped"
        elif row is not None and state in ("active", "activating", "reloading"):
            # Unit evidence with no mapping (non-mmap loader or still loading).
            expected = registry_model_path(row)
            record["models"] = [os.path.basename(expected)] if expected else []
            record["state"] = "loading" if state in ("activating", "reloading") \
                else "resident"
            record["registry_id"] = row.get("id")
            record["evidence"] = "unit"
        else:
            continue
        if memory:
            record.update(memory_mib(pid, root))
        record["kind"] = "process"
        record["placement"] = "cpu"
        record["report_only"] = engine not in SERVING_ENGINES
        records.append(record)
        if len(records) >= limit:
            if scanned < MAX_PROCESS_SCAN:
                notes.append(f"CPU client list capped at {limit}")
            break
    return records, notes


def classify_models(index, records, referenced=(), cached=()):
    """Attach live state to indexed models without inferring residency.

    resident/active/loading need a live process or verified endpoint; a file
    that only appears in a workflow or registry stays referenced/installed.
    ``cached`` is caller-supplied page-cache evidence; a definition that no
    live probe supports is never promoted to resident.
    """
    wanted = {model_key(item) for item in referenced if item}
    warm = {model_key(item) for item in cached if item}
    owners = {}
    for record in records or []:
        for name in record.get("models") or []:
            owners.setdefault(model_key(name), []).append(record)
    rows = []
    for entry in (index or {}).get("models") or []:
        key = model_key(entry.get("name") or entry.get("path"))
        live = owners.get(key) or []
        states = {record.get("state") for record in live}
        if "active" in states:
            state = "active"
        elif "loading" in states:
            state = "loading"
        elif "resident" in states:
            state = "resident"
        elif live:
            # A live process whose state could not be established is unknown,
            # never inferred resident from argv.
            state = "unknown"
        elif key in warm:
            state = "cached"
        elif key in wanted:
            state = "referenced"
        else:
            state = "installed"
        rows.append({**entry, "key": key, "state": state,
                     "pids": [record["pid"] for record in live]})
    return rows


# --------------------------------------------------------------------------
# Sampling and snapshot identity
# --------------------------------------------------------------------------
def _location(path, roots):
    """(root label, path relative to it) — no other machine path in output."""
    full = Path(path)
    for root in roots:
        try:
            return str(root), str(full.relative_to(root))
        except ValueError:
            continue
    return "", full.name


def library_snapshot(*, roots=None, previous=None, referenced=(), limit=None,
                     run=None, proc_root=None, probe=None, registry=None,
                     units=None):
    """Bounded library payload for the memory dialog.

    Rows are capped (``ES_LIBRARY_ROWS``) and each carries display fields
    only: no resolved paths, argv, endpoints, prompts or keys. Missing roots
    are explicit; installed and resident counts are separate. CPU-only model
    processes are included when they have mapped-weight or registered-unit
    evidence (never from argv alone).
    """
    roots = tuple(roots) if roots is not None else model_roots()
    limit = LIBRARY_ROWS_MAX if limit is None else max(0, int(limit))
    registry_rows = registry if registry is not None else load_registry()
    if units is None:
        units = unit_states({row.get("unit") for row in registry_rows
                             if isinstance(row, dict)}, run=run)
    snapshot = sample(roots=roots, previous_index=previous,
                      referenced=referenced, scan_models=True, cpu_scan=True,
                      proc_root=proc_root, run=run, probe=probe, memory=False,
                      registry=registry_rows, units=units)
    rows = snapshot.get("library") or []
    counts = {}
    for row in rows:
        counts[row["state"]] = counts.get(row["state"], 0) + 1
    models = []
    for row in rows[:limit]:
        root, relative = _location(row.get("path") or "", roots)
        models.append({
            "name": row.get("name") or Path(relative).name,
            "state": row.get("state"),
            "size_mib": round((row.get("size") or 0) / 1048576, 1),
            "shards": len(row.get("shards") or []),
            "pids": list(row.get("pids") or []),
            "root": root,
            "relative": relative,
        })

    def clients(records):
        return [{"pid": record["pid"], "argv0": record.get("argv0") or "",
                 "engine": record.get("engine"), "mib": record.get("mib")}
                for record in (records or [])[:LIBRARY_CLIENTS_MAX]]

    return {
        "sample_id": snapshot["sample_id"],
        "generated_at": snapshot["generated_at"],
        "roots": snapshot["index"]["roots"],
        "missing_roots": snapshot["missing_roots"],
        "counts": counts,
        "installed": counts.get("installed", 0),
        "resident": counts.get("resident", 0) + counts.get("active", 0),
        "total": len(rows),
        "models": models,
        "truncated": len(rows) > limit,
        "unknown_total": len(snapshot.get("process_only") or []),
        "minor_total": len(snapshot.get("process_only_minor") or []),
        "minor_threshold_mib": PROCESS_ONLY_MIN_MIB,
        "unknown_clients": clients(snapshot.get("process_only")),
        "minor_clients": clients(snapshot.get("process_only_minor")),
        "errors": snapshot.get("errors") or [],
    }


def sample(*, proc_root=None, roots=None, run=None, probe=None, registry=None,
           units=None, extra_pids=(), scan_models=False, previous_index=None,
           referenced=(), memory=True, now=None, cpu_scan=False):
    """One coherent snapshot shared by tray, widget and memory dialog.

    ``probe`` is an optional callable ``url -> dict|None`` used only for
    endpoint verification; None skips all network access. ``run`` is an
    injectable subprocess runner so fixture tests never touch the host.
    ``cpu_scan`` adds CPU-only model processes that have mapped-weight or
    registered-unit evidence; ``extra_pids`` never duplicates a GPU client.
    """
    proc_root = Path(proc_root or PROC_ROOT)
    errors = []
    boot = boot_id(proc_root)
    gpu = gpu_state(run)
    if gpu is None:
        errors.append("GPU telemetry unavailable")
    clients = []
    seen_pids = set()
    for client in (gpu or {}).get("clients", []):
        record = process_record(client["pid"], proc_root, boot=boot, memory=memory)
        if record is None:
            errors.append(f"GPU client {client['pid']} exited before sampling")
            continue
        record.update(gpu_uuid=client.get("uuid") or "",
                      mib=client.get("mib"),
                      gpu_kinds=client.get("kinds") or [],
                      name=client.get("name") or record["argv0"])
        record["placement"] = "gpu" if client.get("mib") is not None else "cpu"
        record["kind"] = "gpu"
        # A live allocation is residency evidence; nothing else is.
        record["state"] = "resident" if client.get("mib") is not None else "unknown"
        clients.append(record)
        seen_pids.add(record["pid"])
    known_units = {}
    for row in (registry if registry is not None else load_registry()):
        if isinstance(row.get("unit"), str):
            known_units[row["unit"]] = row
    for pid in extra_pids:
        pid = int(pid)
        if pid in seen_pids:
            continue                      # already represented by its GPU row
        record = process_record(pid, proc_root, boot=boot, memory=memory)
        if record is None:
            errors.append(f"process {pid} unavailable")
            continue
        record["placement"] = "cpu"
        record["kind"] = "process"
        record["state"] = "unknown"
        clients.append(record)
        seen_pids.add(pid)
    if cpu_scan:
        # Strict CPU-only identification: mapped weight files or a registered
        # unit state, never an argv mention. GPU clients are already included.
        cpu_records, notes = cpu_model_records(
            proc_root=proc_root, registry=list(known_units.values()),
            units=units, exclude_pids=seen_pids, boot=boot, memory=memory)
        errors.extend(notes)
        for record in cpu_records:
            clients.append(record)
            seen_pids.add(record["pid"])
    # Registry and unit evidence only annotate; they never invent clients.
    for record in clients:
        row = known_units.get(record["unit"])
        if row:
            record["registry_id"] = row.get("id")
            if not record.get("served"):
                record["served"] = str(row.get("served_id") or row.get("alias") or "")
        unit_state = (units or {}).get(record["unit"])
        if unit_state:
            record["unit_state"] = unit_state
            if unit_state in ("activating", "reloading"):
                record["state"] = "loading"
            elif unit_state == "active" and record["state"] == "unknown":
                record["state"] = "resident"
        if probe and record.get("ports"):
            endpoint = _verified_endpoint(record["ports"][0], probe)
            if endpoint:
                record["endpoint"] = endpoint
                record["state"] = "active" if endpoint.get("busy") else "resident"
                record["served"] = endpoint.get("model") or record.get("served")
    unknown = [record for record in clients
               if not record.get("registry_id")
               and (record.get("engine") is None
                    or (record.get("engine") not in SERVING_ENGINES
                        and record.get("engine") not in ADAPTERS))]
    process_only = [record for record in unknown
                    if (record.get("mib") or 0) >= PROCESS_ONLY_MIN_MIB]
    process_only_minor = [record for record in unknown
                          if (record.get("mib") or 0) < PROCESS_ONLY_MIN_MIB]
    for record in unknown:
        record["report_only"] = True
    snapshot = {
        "sample_id": sample_id(clients),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "cached": False,
        "gpu": gpu,
        "ram": memory_state(proc_root),
        "clients": clients,
        "process_only": process_only,
        # Small unknown graphics users stay available for the dialog's
        # details without flooding the prominent list.
        "process_only_minor": process_only_minor,
        "errors": errors,
    }
    if scan_models:
        index = index_models(roots if roots is not None else model_roots(),
                             previous_index, now=now)
        snapshot["library"] = classify_models(index, clients, referenced)
        snapshot["missing_roots"] = index["missing_roots"]
        snapshot["index"] = {key: index[key] for key in
                            ("roots", "duplicates", "errors", "indexed_at")}
    return snapshot


def _verified_endpoint(port, probe):
    """Endpoint evidence only when the process owns the listening port."""
    for path in ("/health", "/v1/models", "/api/ps"):
        data = probe(f"http://127.0.0.1:{port}{path}")
        if not isinstance(data, dict):
            continue
        model = data.get("model") if isinstance(data.get("model"), str) else None
        rows = data.get("models")
        if isinstance(rows, list) and rows:
            maya = (rows[0].get("maya") or {}) if isinstance(rows[0], dict) else {}
            model = maya.get("title") or rows[0].get("name")
        served = data.get("data")
        if isinstance(served, list) and served and isinstance(served[0], dict):
            model = model or served[0].get("id")
        return {"path": path, "model": model,
                "busy": bool(data.get("busy") or data.get("in_flight"))}
    return None


def current_sample_id(*, run=None, proc_root=None):
    """Sample ID only — cheap enough for a 12 s refresh in tray and widget."""
    snapshot = sample(proc_root=proc_root, run=run, probe=None,
                      registry=[], scan_models=False, memory=False)
    return snapshot["sample_id"]


def cached_sample(*, idle=False, ttl=None, **kwargs):
    """Reuse the last snapshot for a short age (slow polling when idle).

    In-memory only: this module never writes a cache file. The snapshot says
    so explicitly: ``cached`` and ``age_s``.
    """
    ttl = ttl if ttl is not None else (IDLE_TTL_S if idle else ACTIVE_TTL_S)
    key = (str(kwargs.get("proc_root") or PROC_ROOT),
           tuple(str(root) for root in (kwargs.get("roots") or ())),
           bool(kwargs.get("scan_models")))
    hit = _CACHE.get(key)
    now = time.monotonic()
    if hit and now - hit[0] < ttl:
        value = dict(hit[1])
        value["cached"] = True
        value["age_s"] = round(now - hit[0], 1)
        return value
    value = sample(**kwargs)
    _CACHE[key] = (now, value)
    return value


# --------------------------------------------------------------------------
# Verified media endpoints (one adapter per runtime, not per checkpoint)
# --------------------------------------------------------------------------
def http_json(url, timeout=None):
    """Bounded loopback JSON GET; None on any failure (a probe, not a scan)."""
    try:
        request = urllib.request.Request(url, headers={"Accept": "application/json"})
        with _OPENER.open(request, timeout=timeout or PROBE_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except (OSError, ValueError, urllib.request.HTTPError):
        return None


def comfyui_state(probe=None, base=None):
    """ComfyUI queue/job state from verified endpoints only."""
    probe = probe or http_json
    base = (base or os.environ.get("ES_COMFY_URL", "http://127.0.0.1:8188")).rstrip("/")
    queue = probe(base + "/queue")
    if not isinstance(queue, dict):
        return {"verified": False, "note": "queue endpoint unreachable"}
    running = queue.get("queue_running") or []
    pending = queue.get("queue_pending") or []
    job = None
    if running and isinstance(running[0], list) and len(running[0]) > 1:
        job = running[0][1]
    return {"verified": True, "running": len(running), "pending": len(pending),
            "job": job, "progress": None,
            "progress_note": "websocket progress unsupported"}


def maestro_state(probe=None, base=None):
    """Maestro producer state from a verified controller URL only."""
    probe = probe or http_json
    base = (base or os.environ.get("ES_MAESTRO_URL") or "").rstrip("/")
    if not base:
        return {"verified": False,
                "note": "no verified controller URL (set ES_MAESTRO_URL)"}
    data = probe(base + "/v1/status")
    if not isinstance(data, dict):
        return {"verified": False, "note": "controller unreachable"}
    return {"verified": True, "producer": data.get("producer"),
            "busy": bool(data.get("busy"))}


ADAPTERS = {"comfyui": comfyui_state, "maestro": maestro_state}


def adapter_state(engine, probe=None, base=None):
    adapter = ADAPTERS.get((engine or "").lower())
    if adapter is None:
        return {"verified": False, "note": "no adapter for this runtime"}
    return adapter(probe=probe, base=base)


# --------------------------------------------------------------------------
# CLI (used by the memory dialog's background probe)
# --------------------------------------------------------------------------
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if "--sample-id" in args:
        print(json.dumps({"sample_id": current_sample_id()}))
        return 0
    if "--library" in args:
        print(json.dumps(library_snapshot(), default=str))
        return 0
    if "--comfyui" in args:
        print(json.dumps(comfyui_state()))
        return 0
    print(json.dumps(cached_sample(scan_models="--index" in args), default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

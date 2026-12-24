#!/usr/bin/env python3
"""model-vitals — what LLM is loaded in RAM/VRAM and by which engine.

Feeds the KDE 'Command Output' desktop widget (com.github.zren.commandoutput).
Reads ground truth only: nvidia-smi, /proc, local engine HTTP APIs, systemd
unit names/journal, and strata's own switch.log. HTTP probes are bounded;
unreachable servers leave identity and speed explicitly unverified.

Modes:
  (default)  compact HTML for the desktop widget
  --long     plain text, more detail; used as the widget's hover tooltip
"""

import json
import html
import math
import os
import pathlib
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request

CACHE_HOME = pathlib.Path(os.environ.get("XDG_CACHE_HOME")
                          or pathlib.Path.home() / ".cache")
STATE = CACHE_HOME.joinpath("model-vitals.json")


def _load_discovery():
    """Shared ES2 sampler, imported from a portable location when present.

    The widget must still render when discovery is missing, so every use is
    guarded; discovery is never required for the existing probes.
    """
    here = pathlib.Path(__file__).resolve().parent
    candidates = [here.parent / "adaptive-inference", here / "adaptive-inference"]
    for env in ("ES_ADAPTIVE_DIR", "ES_ADAPTIVE_INFERENCE"):
        if os.environ.get(env):
            candidates.append(pathlib.Path(os.environ[env]).expanduser())
    candidates.append(pathlib.Path.home() / ".agents" / "scripts" / "adaptive-inference")
    xdg = os.environ.get("XDG_DATA_HOME")
    candidates.append((pathlib.Path(xdg) if xdg else pathlib.Path.home() / ".local/share")
                      / "adaptive-inference")
    for directory in candidates:
        if (directory / "discovery.py").is_file():
            sys.path.insert(0, str(directory))
            import discovery
            return discovery
    return None


discovery = _load_discovery()

VRAM_OTHER_MIN_MIB = 32      # aggregate lesser GPU processes under "other"
ENGINE_LABELS = {"maya": "Maya", "polystrata": "PolyStrata",
                 "strata": "Strata", "basalt": "Basalt",
                 "llama.cpp": "llama.cpp", "xolotl": "Xolotl",
                 "ninfer-all": "NInfer-all",
                 "prism-bonsai": "Prism Bonsai",
                 "prism-bonsai-gpu": "Prism Bonsai GPU",
                 "prism-bonsai-27b": "PrismML fork"}
HTTP_TIMEOUT_S = 0.7
PROBE_TIMEOUT_S = 0.8
SAMPLE_TIMEOUT_S = 4
ERRORS = []


class SampleDeadline(RuntimeError):
    """Must not be swallowed by best-effort OSError handlers."""


def unknown(message):
    if message not in ERRORS:
        ERRORS.append(message)


def timestamp():
    return time.strftime("%Y-%m-%d %H:%M:%S %z")

ACCENT = "#80caff"           # labels
DIM = "#8a8f98"              # secondary info
GREEN = "#66bb6a"
AMBER = "#e5a50a"            # matches kvitals warning color
RED = "#da4453"              # matches kvitals critical color
BAR_SEGMENTS = 20


def run(cmd, allowed_codes=(0,), **kw):
    kw["timeout"] = min(kw.get("timeout", PROBE_TIMEOUT_S), PROBE_TIMEOUT_S)
    if "env" not in kw:
        environment = dict(os.environ)
        environment.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        environment.setdefault("DBUS_SESSION_BUS_ADDRESS", f"unix:path=/run/user/{os.getuid()}/bus")
        kw["env"] = environment
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, **kw)
    except (OSError, subprocess.TimeoutExpired) as exc:
        unknown(f"{os.path.basename(cmd[0])}: {type(exc).__name__}")
        return subprocess.CompletedProcess(cmd, 124, "", "")
    if result.returncode not in allowed_codes:
        unknown(f"{os.path.basename(cmd[0])}: exit {result.returncode}")
    return result


def number(value, integer=False):
    """NVIDIA may emit N/A or [Not Supported], not a number."""
    try:
        n = float(value)
        if not math.isfinite(n) or n < 0 or (integer and not n.is_integer()):
            return None
        return int(n) if integer else n
    except (ValueError, TypeError):
        return None


def nvidia():
    """Return (total_mib, used_mib, {pid: used_mib}, {temp,power,name})."""
    q = run(["nvidia-smi", "--query-gpu=memory.total,memory.used,temperature.gpu,"
             "power.draw,name", "--format=csv,noheader,nounits"])
    if q.returncode != 0:
        return None
    try:
        parts = [x.strip() for x in q.stdout.strip().splitlines()[0].split(",")]
        total, used, temp, power, name = parts[0], parts[1], parts[2], parts[3], parts[4]
        total, used = number(total, True), number(used, True)
        temp, power = number(temp, True), number(power)
        if not total or used is None:
            unknown("GPU memory unavailable")
            return None
    except (ValueError, IndexError):
        unknown("malformed GPU telemetry")
        return None
    procs = {}
    p = run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader,nounits"])
    for line in p.stdout.splitlines():
        pr = [x.strip() for x in line.split(",")]
        if len(pr) == 2 and pr[0].isdigit():
            procs[int(pr[0])] = number(pr[1], True)
            if procs[int(pr[0])] is None:
                unknown(f"GPU memory N/A for PID {pr[0]}")
        elif line.strip():
            unknown("malformed GPU process telemetry")
    return total, used, procs, {"temp": temp, "power": power, "name": name}


def read_process(pid):
    """Return (cmdline, ram_rss_mib, unit) for a PID, or None."""
    cmdline, rss_mib, unit = "", 0, ""
    try:
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
        cmdline = shlex.join(arg.decode(errors="replace") for arg in
                             cmdline.rstrip(b"\0").split(b"\0"))
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    rss_mib = int(line.split()[1]) // 1024
                    break
    except (OSError, ValueError, IndexError):
        return None
    # Which systemd unit (if any) owns this process.
    try:
        cgroup = pathlib.Path(f"/proc/{pid}/cgroup").read_text()
        unit = cgroup.strip().split("/")[-1]
    except OSError:
        pass
    return cmdline, rss_mib, unit


def detect_engine(cmdline):
    """Engine from argv0, or from Basalt's wrapper/engine-bin invocation."""
    try:
        args = shlex.split(cmdline)
    except ValueError:
        return None
    argv0 = args[0] if args else ""
    base = os.path.basename(argv0).lower()
    if base.startswith("ninfer"):
        return "ninfer-all"
    engine = {"llama-server": "llama.cpp", "llama-cli": "llama.cpp",
              "ollama": "ollama", "vllm": "vLLM",
              "text-generation-launcher": "TGI", "sglang": "SGLang"}.get(base)
    if engine:
        return engine
    lower = cmdline.lower()
    # Maya runs as `maya.py` plus a `build/maya-<pack> --serve` worker.
    if (base.startswith("maya-") or base == "maya" or "maya.py" in lower
            or "/maya/" in lower):
        return "maya"
    engine_bin = get_arg(cmdline, "--engine-bin").lower()
    # Basalt runs as `basalt serve …` or as `python -m serve.server
    # --engine-bin …/bin/basalt`; the packaged model file does not matter.
    if (base in ("basalt", "basalt-server") or "basalt" in engine_bin
            or ("serve.server" in lower and "basalt" in lower)):
        return "basalt"
    if ("tandem" in base or "tandem" in engine_bin
            or any("tandem" in os.path.basename(arg).lower()
                   for arg in args[:3])):
        return "tandem"
    if "strata" in lower:
        return "strata"
    return None


def model_identity(cmdline, engine):
    """Served name: Basalt's --alias, otherwise the usual alias/model basename."""
    alias = get_arg(cmdline, "-a") or get_arg(cmdline, "--alias")
    # --model first: python's `-m serve.server` is not a model argument.
    model = os.path.basename(get_arg(cmdline, "--model") or get_arg(cmdline, "-m"))
    if engine == "basalt":
        name = alias or model
        if name.lower().endswith(".basalt"):
            name = name[:-7]
        return name
    if engine == "ninfer-all":
        named = get_arg(cmdline, "--model-id") or alias
        if named:
            return named
        try:
            for arg in shlex.split(cmdline)[1:]:
                if arg.lower().endswith(".ninfer"):
                    return os.path.basename(arg)[:-7]
        except ValueError:
            pass
    return alias or model


def argv_summary(cmdline):
    """(executable basename, argument count) — never the argv itself.

    A raw command line can carry ``--api-key`` or a token, so public and
    serialized output gets this summary only. Internal parsing still uses
    the raw string before the record is built.
    """
    try:
        args = shlex.split(cmdline)
    except ValueError:
        return "", 0
    return (os.path.basename(args[0]) if args else ""), len(args)


def proc_info(pid):
    """Return (cmdline, engine, model, ram_rss_mib, unit) for a PID."""
    raw = read_process(pid)
    if raw is None:
        unknown(f"process {pid} unavailable")
        return None
    cmdline, rss_mib, unit = raw
    try:
        argv0 = shlex.split(cmdline)[0] if cmdline else ""
    except ValueError:
        argv0 = ""
        unknown("malformed process arguments")
    base = os.path.basename(argv0) if argv0 else ""
    engine = detect_engine(cmdline)
    model = model_identity(cmdline, engine)
    return cmdline, (engine or base or f"pid {pid}"), model, rss_mib, unit


def read_api_key(cmdline):
    """First line of --api-key-file (never logged); direct --api-key as fallback."""
    keyfile = get_arg(cmdline, "--api-key-file")
    if keyfile:
        try:
            lines = pathlib.Path(os.path.expanduser(keyfile)).read_text().splitlines()
            return lines[0].strip() if lines else ""
        except (OSError, UnicodeError):
            return ""
    return get_arg(cmdline, "--api-key")


def selected_profile(entry):
    """Return (profile_name, profile_dict) for a registry row's chosen profile."""
    if not isinstance(entry, dict):
        return None, None
    name = entry.get("selected_profile")
    profiles = entry.get("profiles")
    if isinstance(name, str) and name and isinstance(profiles, dict):
        profile = profiles.get(name)
        if isinstance(profile, dict):
            return name, profile
    return None, None


def http_json(port, path, key=""):
    """Bounded loopback JSON read; the API key stays out of argv and output."""
    if not str(port).isdigit() or not 1 <= int(port) <= 65535:
        unknown("invalid API port")
        return None
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(f"http://127.0.0.1:{int(port)}{path}",
                                     headers=headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=HTTP_TIMEOUT_S) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as exc:  # 401/404 are expected degradation paths
        exc.close()
        return None
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None


def basalt_models(port, key):
    """Authenticated /v1/models ids, or None when unavailable/unauthorized."""
    data = http_json(port, "/v1/models", key)
    try:
        models = data["data"]
        if not isinstance(models, list) or not models:
            raise ValueError("empty model list")
        ids = [m["id"] for m in models]
        if not all(isinstance(m, str) and m for m in ids):
            raise ValueError("invalid model id")
        return ", ".join(ids)
    except (KeyError, TypeError, ValueError):
        return None


def basalt_status(port, key):
    """Authenticated /v1/status payload, or None; never inferred from SSE."""
    data = http_json(port, "/v1/status", key)
    return data if isinstance(data, dict) and data.get("service") == "basalt" else None


def maya_health(port):
    """Maya's /health: served id and max_context, or None when not up."""
    data = http_json(port, "/health")
    return data if isinstance(data, dict) and data.get("status") == "ok" else None


def basalt_speed_from_status(status):
    """Last request's engine clock from /v1/status last_timings (no SSE counts)."""
    if not isinstance(status, dict):
        return None
    activity = status.get("activity")
    activity = activity if isinstance(activity, dict) else {}
    queue = number(activity.get("in_flight"), True)
    timings = status.get("last_timings")
    if not isinstance(timings, dict):
        # Busy first request: report its queue even before any timing exists.
        if not queue:
            return None
        timings = {}
    prompt = number(timings.get("prompt_per_second"))
    decode = number(timings.get("predicted_per_second"))
    if prompt is None and decode is None and not queue:
        return None
    stamp = number(timings.get("at")) or number(activity.get("last_request_at"))
    return {"tps": decode, "prompt_tps": prompt, "queue": queue,
            "kind": "last reply", "timestamp": stamp or time.time()}


def get_arg(cmdline, flag):
    try:
        args = shlex.split(cmdline)
        for i, arg in enumerate(args):
            if arg == flag and i + 1 < len(args):
                return args[i + 1]
            if arg.startswith(flag + "="):
                return arg.split("=", 1)[1]
    except ValueError:
        unknown("malformed process arguments")
    return ""


def llama_api_model(cmdline):
    """Ask the llama.cpp server what it is actually serving, if reachable."""
    port = get_arg(cmdline, "--port") or "18080"
    if not port.isdigit() or not 1 <= int(port) <= 65535:
        unknown("invalid API port")
        return None
    key = ""
    keyfile = get_arg(cmdline, "--api-key-file")
    if keyfile:
        try:
            key = pathlib.Path(keyfile).read_text().strip()
        except OSError:
            key = ""
    q = run(["curl", "--noproxy", "*", "--fail", "--silent", "--max-time",
             str(HTTP_TIMEOUT_S), "-H", f"Authorization: Bearer {key}",
             f"http://127.0.0.1:{port}/v1/models"], timeout=HTTP_TIMEOUT_S + 2)
    if q.returncode != 0:
        return None
    try:
        data = json.loads(q.stdout)
        models = data["data"]
        if not isinstance(models, list) or not models:
            raise ValueError("empty model list")
        ids = [m["id"] for m in models]
        if not all(isinstance(m, str) and m for m in ids):
            raise ValueError("invalid model id")
        return ", ".join(ids)
    except (ValueError, KeyError, TypeError):
        unknown(f"API {port}: invalid model response")
        return None


def fmt_mib(mib):
    if mib is None:
        return "UNKNOWN"
    return f"{mib / 1024:.1f} GiB" if mib >= 1024 else f"{mib:.1f} MiB"


def read_meminfo():
    """Return (used_mib, total_mib) for system RAM."""
    info = {}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            info[k] = int(v.split()[0])  # KiB
    except (OSError, ValueError, IndexError):
        unknown("system RAM unavailable")
        return None
    if not info.get("MemTotal") or "MemAvailable" not in info:
        unknown("system RAM unavailable")
        return None
    return (info["MemTotal"] - info["MemAvailable"]) // 1024, \
        info["MemTotal"] // 1024


def read_sensors():
    """Return (ssd_temps_c, fan_rpm) from lm-sensors, best effort."""
    ssd, fan = [], None
    q = run(["sensors", "-j"], timeout=4)
    if q.returncode != 0:
        return ssd, fan
    # sensors -j sometimes prints "ERROR: Can't read subfeature" lines to
    # stdout before the JSON; skip to the first brace.
    brace = q.stdout.find("{")
    if brace < 0:
        unknown("invalid sensors response")
        return ssd, fan
    try:
        data = json.loads(q.stdout[brace:])
    except ValueError:
        unknown("invalid sensors response")
        return ssd, fan
    if not isinstance(data, dict):
        unknown("invalid sensors response")
        return ssd, fan
    for chip, vals in data.items():
        if not isinstance(vals, dict):
            continue
        c = chip.lower()
        if "nvme" in c or "drivetemp" in c:
            for sub in vals.values():
                if isinstance(sub, dict):
                    t = sub.get("temp1_input")
                    if isinstance(t, (int, float)) and math.isfinite(t):
                        ssd.append(round(t))
        if "fan" in c:
            for sub in vals.values():
                if isinstance(sub, dict):
                    f = sub.get("fan1_input")
                    if isinstance(f, (int, float)) and math.isfinite(f):
                        fan = int(f)
    return ssd, fan


def read_net():
    """Return (rx_rate, tx_rate) bytes/s across all non-lo interfaces.

    Rates need the previous sample, kept in ~/.cache/model-vitals.json.
    """
    rx = tx = 0
    try:
        for line in pathlib.Path("/proc/net/dev").read_text().splitlines()[2:]:
            if ":" not in line:
                continue
            dev, rest = line.split(":", 1)
            if dev.strip() == "lo":
                continue
            cols = rest.split()
            rx += int(cols[0])
            tx += int(cols[8])
    except (OSError, ValueError, IndexError):
        unknown("network counters unavailable")
        return None, None
    now = time.time()
    rate_rx = rate_tx = None
    try:
        prev = json.loads(STATE.read_text())
        dt = now - prev["ts"]
        if 0.5 < dt < 300:
            rate_rx = max(0.0, (rx - prev["rx"]) / dt)
            rate_tx = max(0.0, (tx - prev["tx"]) / dt)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"ts": now, "rx": rx, "tx": tx}))
    except OSError:
        pass
    return rate_rx, rate_tx


def read_uptime():
    try:
        s = int(float(pathlib.Path("/proc/uptime").read_text().split()[0]))
    except (OSError, ValueError, IndexError):
        unknown("uptime unavailable")
        return ""
    d, rem = divmod(s, 86400)
    h, rem = divmod(rem, 3600)
    m = rem // 60
    if d:
        return f"{d}d {h}h"
    if h:
        return f"{h}h {m}m"
    return f"{m}m"


def fmt_rate(bps):
    if bps is None:
        return "–"
    for unit in ("B/s", "KB/s", "MB/s", "GB/s"):
        if bps < 1024 or unit == "GB/s":
            return f"{bps:.0f} {unit}" if unit == "B/s" else f"{bps:.1f} {unit}"
        bps /= 1024
    return "–"


def font(color, s):
    # Qt's rich-text subset (QML Text) supports <font color>, not <span style>.
    return f'<font color="{color}">{s}</font>'


def bar(frac):
    filled = max(0, min(BAR_SEGMENTS, round(frac * BAR_SEGMENTS)))
    return (font(ACCENT, "█" * filled)
            + font(DIM, "░" * (BAR_SEGMENTS - filled)))


def quant_of(model_file):
    """UD-IQ4_NL, IQ3_S, Q4_K_M … from a gguf filename, or ''."""
    base = os.path.basename(model_file)
    m = re.search(r"(?:it-)?((?:UD-)?[IFS]?Q\d[0-9A-Za-z_]*)\.gguf", base,
                  re.IGNORECASE)
    return m.group(1) if m else ""


def last_switches(n=3):
    """Last strata switch.log entries as short plain strings."""
    try:
        lines = pathlib.Path.home().joinpath(
            ".local/state/local-model/switch.log").read_text().splitlines()[-n:]
    except OSError:
        return []
    out = []
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        t = e.get("time", "?")
        out.append(f"{t[11:19]} {e.get('action')} {e.get('model','')}"
                   + ("" if e.get("ok") else "  ✗ " + str(e.get("error", ""))[:60]))
    return out


def decode_speed_message(message):
    """Parse native engine timing, never SSE chunk counts or prefill speed."""
    live = re.search(r"\bn_gen\s*=\s*\d+.*\btg_3s\s*=\s*([\d.]+)\s*t/s", message)
    if live:
        value = number(live.group(1))
        return (value, "decode sample") if value is not None else None
    final = re.search(
        r"(?<!prompt )\beval time\s*=.*?,\s*([\d.]+)\s+tokens per second",
        message)
    if final and "prompt eval time" not in message:
        value = number(final.group(1))
        return (value, "last reply") if value is not None else None
    return None


def strata_speed(port, replies=None):
    """Read-only metrics: server-observed live rate or current-generation decode."""
    port = str(port)
    if not port.isdigit() or not 1 <= int(port) <= 65535:
        unknown("invalid metrics port")
        return None
    result = run([
        "curl", "--noproxy", "*", "--fail", "--silent", "--max-time",
        str(HTTP_TIMEOUT_S), f"http://127.0.0.1:{port}/metrics"],
        timeout=HTTP_TIMEOUT_S)
    if result.returncode:
        return None

    def metric(value, integer=False):
        return None if isinstance(value, bool) else number(value, integer)

    try:
        data = json.loads(result.stdout)
        live, engine = data["live"], data["engine"]
        stamp = metric(data["time"])
        if stamp is None:
            return None
        if not isinstance(live, dict):
            return None
        if replies is not None:
            for row in data.get("requests") or []:
                if not isinstance(row, dict):
                    continue
                n = metric(row.get("engine_generated") or row.get("output_tokens"), True)
                ms = metric(row.get("decode_ms"))
                rate = metric(row.get("decode_tok_s")) or (n * 1000 / ms if n and ms else None)
                replies.append((rate, n))
        prefill_tps = metric(live.get("prefill_tok_s_mean"))
        prompt_read = metric(live.get("prompt_read"), True)
        prompt_total = metric(live.get("prompt_total"), True)
        elapsed_s = metric(live.get("elapsed_s"))
        if live.get("state") == "reading" and prompt_total:
            # Prefill is not decode: report it separately with progress and its
            # own engine-observed rate so a long prompt read is visible.
            if prefill_tps is None and prompt_read and elapsed_s:
                prefill_tps = prompt_read / elapsed_s
            out = {"kind": "prefill", "timestamp": stamp,
                   "prompt_read": prompt_read, "prompt_total": prompt_total,
                   "elapsed_s": elapsed_s}
            if prefill_tps is not None:
                out["prefill_tps"] = prefill_tps
            return out
        if live.get("state") == "generating":
            # The server's tok_s is a ~2 s window and can spike (or crater)
            # around a window boundary; tok_s_mean is the honest sustained rate.
            rate = metric(live.get("tok_s_mean"))
            if rate is None:
                rate = metric(live.get("tok_s"))
            if rate is not None:
                out = {"tps": rate, "kind": "live (server)", "timestamp": stamp}
                if prefill_tps is not None:
                    out["prefill_tps"] = prefill_tps
                return out
        # Xolotl's serve_ds41 metrics carry the per-request decode rate and no
        # engine "gen" counter, so the authoritative value is decode_tok_s.
        requests = data.get("requests", [])
        if not isinstance(requests, list):
            return None
        for request in requests:  # /metrics orders completed requests newest first.
            if not isinstance(request, dict):
                continue
            started = metric(request.get("time"))
            duration = metric(request.get("duration_s"))
            n = metric(request.get("engine_generated"), True)
            ms = metric(request.get("decode_ms"))
            rate = metric(request.get("decode_tok_s"))
            if rate is None:
                if n is None or n < 2 or ms is None or ms <= 0:
                    continue
                rate = n * 1000 / ms
            if started is None or duration is None:
                continue
            completed = started + duration
            if math.isfinite(rate) and math.isfinite(completed):
                out = {"tps": rate, "kind": "last reply", "timestamp": completed}
                # Keep the last request's prompt-read rate next to its decode rate.
                prompt_ms = metric(request.get("prompt_ms"))
                read = metric(request.get("prompt_read"), True)
                direct = metric(request.get("prefill_tok_s"))
                if read is None:
                    total = metric(request.get("prompt_tokens"), True)
                    read = total - (metric(request.get("reused"), True) or 0) if total else None
                if direct:
                    out["prefill_tps"] = direct
                elif prompt_ms and read and read > 0:
                    out["prefill_tps"] = read * 1000 / prompt_ms
                return out
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        unknown(f"API {port}: invalid metrics response")
    return None


def ninfer_speed(port):
    """NInfer session-average decode rate from /stats counters."""
    data = http_json(port, "/stats")
    if not isinstance(data, dict):
        return None
    counters = data.get("counters")
    work = (data.get("host_work") or {}).get("work_class_seconds") or {}
    if not isinstance(counters, dict) or not isinstance(work, dict):
        return None
    tokens = number(counters.get("committed_decode_tokens"), True)
    wait = number(work.get("decode_device_wait"))
    host = number(work.get("decode_host")) or 0.0
    if not tokens or wait is None or wait + host <= 0:
        return None
    return {"tps": tokens / (wait + host), "kind": "session average",
            "timestamp": time.time()}


def journal_speed(pid, unit, engine, invocation="", replies=None):
    """Keep live buckets distinct from final per-request clocks."""
    ninfer = engine == "ninfer-all"
    match = (f"_SYSTEMD_INVOCATION_ID={invocation}" if invocation else f"_PID={pid}")
    result = run(["journalctl", "--user", "-b", "--no-pager", "-u", unit,
                  match, "-n", "64", "--grep",
                  "req#.*done|throughput |req#.*started" if ninfer else "tg_3s|eval time",
                  "-o", "json", "--output-fields=MESSAGE,__REALTIME_TIMESTAMP"],
                 allowed_codes=(0, 1))
    latest, prompts, active = None, {}, False
    events = []
    for line in result.stdout.splitlines():
        try:
            row = json.loads(line)
            msg = row["MESSAGE"]
            stamp = int(row["__REALTIME_TIMESTAMP"]) / 1e6
        except (ValueError, KeyError, TypeError):
            continue
        if isinstance(msg, str):
            events.append((stamp, msg))
    # journalctl --grep -n can imply --reverse depending on systemd version.
    for stamp, msg in sorted(events, key=lambda event: (event[0], "prompt eval time" not in event[1])):
        if ninfer:
            if re.search(r"req#\d+ started", msg):
                active = True
                if time.time() - stamp <= 6:
                    latest = None
                continue
            done = bool(re.search(r"req#\d+ done", msg))
            if done:
                active = False
            elif "running 0" in msg or time.time() - stamp > 12:
                continue
            rates = {k: float(v) * (1000 if scale else 1) for k, v, scale in
                     re.findall(r"\b(prefill|decode) ([0-9]+(?:\.[0-9]+)?)(k?) tok/s", msg)}
            if not rates:
                continue
            if done and replies is not None:
                count = re.search(r"\| output ([\d,]+)", msg)
                if count:
                    replies.append((rates.get("decode"), int(count[1].replace(",", ""))))
            out = {"timestamp": stamp, "kind": "last reply" if done else "live (5s)"}
            if done:
                details = re.search(r"prompt ([\d,]+) \| output ([\d,]+).*?TTFT ([\d.]+ ?m?s)", msg)
                if details:
                    out["detail"] = f'{details[1]} in · {details[2]} out · TTFT {details[3]}'
            if "decode" in rates:
                out["tps"] = rates["decode"]
            else:
                out["kind"] = "prefill"
            if "prefill" in rates:
                out["prefill_tps"] = rates["prefill"]
            elif active and latest and latest["kind"] != "last reply" and "prefill_tps" in latest:
                out["prefill_tps"] = latest["prefill_tps"]
            latest = out
        else:
            task = re.search(r"\btask\s+(\d+)", msg)
            key = task[1] if task else ""
            prompt = re.search(r"prompt eval time.*?,\s*([\d.]+) tokens per second", msg)
            if prompt:
                prompts[key] = number(prompt[1])
                continue
            parsed = decode_speed_message(msg)
            if parsed:
                latest = {"tps": parsed[0], "kind": parsed[1], "timestamp": stamp}
                if prompts.get(key):
                    latest["prefill_tps"] = prompts.pop(key)
                count = re.search(r"eval time.*?/\s*(\d+) tokens", msg)
                if count and replies is not None:
                    replies.append((parsed[0], int(count[1])))
    return latest


def model_speed(pid, unit, engine, port="18080", basalt=None, invocation="", replies=None):
    """Current engine timing; Strata's live rate is explicitly server-observed."""
    if engine == "basalt":
        if replies is not None:
            last = (basalt or {}).get("last_timings") or {}
            replies.append((number(last.get("predicted_per_second")), number(last.get("predicted_n"), True)))
        return basalt_speed_from_status(basalt)
    if pid <= 0:
        return None
    # Xolotl (ds41_generate --serve fronted by serve_ds41.py) exposes the same
    # /metrics shape as Strata, so the widget gets live/last-reply decode rate.
    if engine in ("strata", "xolotl", "maya", "polystrata"):
        return strata_speed(port, replies)
    if not unit.endswith(".service") or engine not in (
            "ninfer-all", "llama.cpp", "prism-bonsai", "prism-bonsai-gpu", "prism-bonsai-27b"):
        return None
    speed = journal_speed(pid, unit, engine, invocation, replies)
    if not speed and engine == "ninfer-all" and replies is None:
        return ninfer_speed(port)
    return speed


def speed_text(speed):
    if not speed:
        return "— waiting for engine timing"
    age = max(0, int(time.time() - speed["timestamp"]))
    ago = f"{age}s ago" if age < 60 else f"{age // 60}m ago"
    if speed.get("kind") == "prefill":
        parts = []
        if speed.get("prefill_tps") is not None:
            parts.append(f'{speed["prefill_tps"]:.0f} tok/s prefill')
        else:
            parts.append("prefill")
        total = speed.get("prompt_total")
        read = speed.get("prompt_read") or 0
        if total:
            pct = max(0.0, min(100.0, 100.0 * read / total))
            parts.append(f"{read // 1024}K/{total // 1024}K ({pct:.0f}%)")
        elapsed = speed.get("elapsed_s")
        if elapsed is not None:
            parts.append(f"{elapsed / 60:.1f}m" if elapsed >= 60 else f"{elapsed:.0f}s")
        return " · ".join(parts)
    if "prompt_tps" in speed:  # Basalt reports prompt and decode clocks separately.
        parts = []
        if speed.get("tps") is not None:
            parts.append(f'{speed["tps"]:.1f} tok/s decode')
        else:
            parts.append("— decode")
        if speed.get("prompt_tps") is not None:
            parts.append(f'{speed["prompt_tps"]:.0f} tok/s prompt')
        parts.append(ago)
        if speed.get("queue"):
            parts.append(f'queue {speed["queue"]}')
        return " · ".join(parts)
    text = f'{speed["tps"]:.1f} tok/s · {speed["kind"]} · {ago}'
    if speed.get("prefill_tps") is not None:
        text += f' · prefill {speed["prefill_tps"]:.0f} tok/s'
    return text


def collect():
    """Gather everything; returns a dict."""
    ERRORS.clear()
    gpu = nvidia()
    d = {"gpu": gpu, "models": [], "others_vram": 0, "timestamp": timestamp()}
    gpu_procs = gpu[2] if gpu else {}
    candidates = {pid: (None, "") for pid in gpu_procs}
    process_info = {pid: proc_info(pid) for pid in gpu_procs}
    serving_info = {}
    for pid, entry, state in managed_processes():
        # Strata's GPU worker and Basalt's wrapper/serve.server share a unit.
        # Attach service metadata to the observed worker, not a second model row.
        workers = [worker for worker, info in process_info.items()
                   if info and info[4] == entry["unit"]
                   and info[1] in ("llama.cpp", "strata", "basalt", "tandem",
                                   "ollama", "vLLM", "TGI", "SGLang",
                                   "maya", "polystrata", "xolotl",
                                   "ninfer-all", "prism-bonsai",
                                   "prism-bonsai-gpu", "prism-bonsai-27b")]
        if workers:
            main_info = process_info.get(pid) or proc_info(pid)
            for worker in workers:
                candidates[worker] = (entry, state)
                # The GPU child lacks the HTTP wrapper's alias, port and key.
                # Keep its PID/RSS, but take serving arguments from the same unit.
                if (main_info and main_info[4] == entry["unit"]
                        and main_info[1] == process_info[worker][1] == "basalt"):
                    serving_info[worker] = main_info
        else:
            candidates[pid] = (entry, state)
    for pid, (entry, state) in candidates.items():
        vram = gpu_procs.get(pid)
        profile_name, profile = selected_profile(entry)
        info = process_info[pid] if pid in process_info else proc_info(pid)
        if info is None:
            if entry is None:
                d["others_vram"] += vram or 0
                continue
            engine = (profile or {}).get("engine") or entry.get("engine", "UNKNOWN")
            info = ("", engine, "", None, entry["unit"])
        cmdline, engine, model, rss, unit = info
        wrapper = serving_info.get(pid)
        if wrapper:
            cmdline = wrapper[0]
            model = wrapper[2] or model
        if profile:
            # A selected profile is the row's real engine, not the legacy field.
            engine = profile.get("engine") or engine
            if not model:
                model = str(entry.get("served_id") or entry.get("alias")
                            or entry.get("id") or "")
        if entry is not None:
            # The registry names the engine that was actually selected,
            # including engines whose argv0 is a generic Python process.
            registry_engine = (profile or {}).get("engine") or entry.get("engine")
            if isinstance(registry_engine, str) and registry_engine:
                engine = registry_engine
        serving = engine in ("llama.cpp", "ollama", "vLLM", "TGI", "SGLang",
                             "strata", "basalt", "tandem",
                             "maya", "polystrata", "xolotl",
                             "ninfer-all", "prism-bonsai",
                             "prism-bonsai-gpu", "prism-bonsai-27b")
        if entry is not None or (serving and (vram is None or vram >= VRAM_OTHER_MIN_MIB)):
            # Registry identity is only expected identity, never proof of residency.
            if entry:
                unit = entry["unit"]
                model = model or ("expected: " + str(entry.get("served_id") or entry.get("alias") or entry.get("id", "UNKNOWN")))
                if not get_arg(cmdline, "--port"):
                    cmdline += " --port " + str(entry.get("port", 18080))
            port = get_arg(cmdline, "--port") or "18080"
            api, status = None, None
            ctx = (get_arg(cmdline, "-c") or get_arg(cmdline, "--max-context")
                   or get_arg(cmdline, "--max-ctx") or get_arg(cmdline, "--ctx"))
            if engine == "basalt":
                key = read_api_key(cmdline)
                api = basalt_models(port, key)
                status = basalt_status(port, key)
            elif engine == "maya":
                health = maya_health(port)
                if health:
                    served = health.get("model")
                    if isinstance(served, str) and served:
                        model = api = served
                    if isinstance(health.get("max_context"), int):
                        ctx = str(health["max_context"])
            elif engine in ("llama.cpp", "strata", "polystrata", "xolotl",
                            "ninfer-all", "prism-bonsai", "prism-bonsai-gpu",
                            "prism-bonsai-27b"):
                api = llama_api_model(cmdline)
            if api is None and engine in ("llama.cpp", "strata", "basalt",
                                          "maya", "polystrata", "xolotl",
                                          "ninfer-all", "prism-bonsai",
                                          "prism-bonsai-gpu", "prism-bonsai-27b"):
                unknown(f"{unit or engine}: API identity unverified")
            if engine == "basalt":
                context = (status or {}).get("context")
                positions = (number(context.get("max_positions"), True)
                             if isinstance(context, dict) else None)
                if positions is not None:
                    ctx = str(positions)
            measured_vram = number(profile.get("vram_mib"), True) if profile else None
            measured_ram = number(profile.get("ram_mib"), True) if profile else None
            argv0, argc = argv_summary(cmdline)
            d["models"].append({
                # No raw argv: a command line may carry --api-key or a token.
                "pid": pid, "argv0": argv0, "argc": argc,
                "engine": engine, "model": model,
                "vram": vram, "rss": rss, "unit": unit,
                "status": ("GPU allocation observed; offload unverified" if vram
                           else "CPU/unverified — no GPU allocation observed"),
                "state": state or "unit state unverified",
                "api": api, "port": port,
                "file": get_arg(cmdline, "--model") or get_arg(cmdline, "-m"),
                "ctx": ctx, "ngl": get_arg(cmdline, "-ngl"),
                "profile": profile_name,
                "profile_engine": (profile or {}).get("engine"),
                "vram_measured": measured_vram, "ram_measured": measured_ram,
                "basalt": status if engine == "basalt" else None,
                "speed": model_speed(pid, unit, engine, port, status,
                                     (entry or {}).get("_invocation", "")),
            })
        else:
            d["others_vram"] += vram or 0
    # ES2: one shared sample identity and process-only unknown clients. A
    # failed discovery probe leaves the existing widget data untouched.
    d["sample_id"] = None
    d["unknown_clients"] = []
    if discovery is not None:
        try:
            snapshot = discovery.sample(probe=None, scan_models=False,
                                        registry=[], memory=False)
            d["sample_id"] = snapshot["sample_id"]
            d["unknown_clients"] = [
                {"pid": row["pid"], "argv0": row.get("argv0") or "",
                 "engine": row.get("engine"), "models": row.get("models") or [],
                 "served": row.get("served") or "", "mib": row.get("mib"),
                 "uuid": row.get("gpu_uuid") or ""}
                for row in snapshot.get("process_only") or []]
        except Exception:
            unknown("discovery sample unavailable")
    return d


def managed_processes():
    """Batch read only the registered units; include CPU-only/loading services."""
    try:
        config = json.loads(pathlib.Path.home().joinpath(
            ".config/local-models/models.json").read_text())
        entries = config["models"]
        if not isinstance(entries, list):
            raise ValueError("models must be a list")
        units = {m["unit"]: m for m in entries if isinstance(m, dict)
                 and isinstance(m.get("unit"), str) and m["unit"].endswith(".service")}
    except (OSError, ValueError, KeyError, TypeError):
        unknown("managed model registry unavailable")
        return []
    if not units:
        return []
    q = run(["systemctl", "--user", "show", "--no-pager",
             "--property=Id,ActiveState,SubState,MainPID,InvocationID", "--", *units])
    if q.returncode:
        return []
    found = []
    seen = set()
    for block in q.stdout.strip().split("\n\n"):
        props = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        unit = props.get("Id")
        if unit not in units:
            continue
        seen.add(unit)
        state = props.get("ActiveState", "")
        if state in ("active", "activating", "reloading", "deactivating"):
            pid = props.get("MainPID", "")
            if not pid.isdigit() or int(pid) == 0:
                unknown(f"{unit}: {state}, process unknown")
                # Synthetic negative PID keeps a loading unit visible.
                pid = -len(found) - 1
            found.append((int(pid), dict(units[unit], _invocation=props.get("InvocationID", "")), state))
        elif state not in ("inactive", "failed"):
            unknown(f"{unit}: state unknown")
    if seen != set(units):
        unknown("incomplete managed unit response")
    return found


def placement_info(model):
    """Live Strata metrics and service-cgroup counters; no log-derived identities."""
    result = {}
    try:
        registry = json.loads(pathlib.Path.home().joinpath(
            '.config/local-models/models.json').read_text())
        entry = next((e for e in registry['models'] if e['unit'] == model['unit']), None)
        profile_name, selected = selected_profile(entry)
        if selected:
            # Measured profile footprints, not the legacy engine's numbers.
            result['profile'] = {
                'name': profile_name, 'engine': selected.get('engine'),
                'vram_mib': number(selected.get('vram_mib'), True),
                'ram_mib': number(selected.get('ram_mib'), True)}
        if entry and entry.get('strata_profile') and not selected:
            profile = json.loads(pathlib.Path(entry['strata_profile']).read_text())
            args = shlex.join(profile['args'])
            spill = get_arg(args, '--conversation-spill-dir')
            if spill:
                # Allocated blocks, not logical snapshot lengths (which may be sparse).
                result['spill_mib'] = sum(p.stat().st_blocks * 512 for p in
                    pathlib.Path(spill).rglob('*') if p.is_file()) / 1048576
                result['spill_limit'] = get_arg(args, '--conversation-spill-mib')
        cgroup = pathlib.Path(f"/proc/{model['pid']}/cgroup").read_text()
        relative = next(line.split(':', 2)[2] for line in cgroup.splitlines()
                        if line.startswith('0::'))
        group = pathlib.Path('/sys/fs/cgroup') / relative.lstrip('/')
        for name, filename in [('memory', 'memory.current'), ('limit', 'memory.max'),
                               ('swap', 'memory.swap.current')]:
            value = (group / filename).read_text().strip()
            result[name] = int(value) / 1048576 if value != 'max' else None
        result['group'] = relative
        result['read_bytes'] = sum(int(value) for line in (group / 'io.stat').read_text().splitlines()
                                  for key, value in (field.split('=') for field in line.split()[1:])
                                  if key == 'rbytes')
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        pass
    if model['engine'] in ('strata', 'xolotl', 'maya', 'polystrata'):
        response = run(['curl', '--noproxy', '*', '--fail', '--silent', '--max-time',
                        str(HTTP_TIMEOUT_S), f"http://127.0.0.1:{model['port']}/metrics"])
        try:
            data = json.loads(response.stdout)
            if data['engine']['model'] == model['api']:
                result['engine'] = data['engine']
                result['live'] = data['live']
        except (ValueError, KeyError, TypeError):
            pass
    # Cgroup identity plus process start time prevents rates spanning model reloads.
    try:
        statefile = pathlib.Path.home() / '.cache/model-vitals-io.json'
        start = pathlib.Path(f"/proc/{model['pid']}/stat").read_text().rsplit(')', 1)[1].split()[19]
        identity = str(model['pid']) + ':' + start
        previous = json.loads(statefile.read_text()) if statefile.exists() else {}
        now = time.monotonic()
        if previous.get('id') == identity and 'read_bytes' in result:
            elapsed = now - previous['time']
            delta = result['read_bytes'] - previous['bytes']
            if 0 < elapsed < 60 and delta >= 0:
                result['read_rate'] = delta / elapsed
        if 'read_bytes' in result:
            statefile.write_text(json.dumps({'id': identity, 'time': now, 'bytes': result['read_bytes']}))
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return result


def plain_compact(d):
    """Five bounded lines (<=40 cols) for a small KDE widget."""
    def clip(text):
        text = " ".join(str(text).split())
        return text if len(text) <= 40 else text[:39] + "…"

    lines = []
    models = [m for m in (d.get("models") or []) if isinstance(m, dict)]
    m = models[0] if models else {}
    name = str(m.get("model") or "none").removeprefix("expected: ").strip()
    try:
        registry = json.loads(pathlib.Path.home().joinpath(
            ".config/local-models/models.json").read_text())
        row = next((e for e in registry.get("models", [])
                    if e.get("unit") and e["unit"] == m.get("unit")), None)
        if row and isinstance(row.get("label"), str):
            name = row["label"].split(",")[0].strip()[:24]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    name = name[:24]
    lines.append(f"{name or 'none'} · {m.get('state') or 'none'}")
    gpu = d.get("gpu")
    try:
        total, used = float(gpu[0]), float(gpu[1])
        lines.append(f"GPU {fmt_mib(total - used).replace(' ', '')}/"
                     f"{fmt_mib(total).replace(' ', '')} free"
                     + (f" · {100 * used / total:.0f}%" if total else ""))
    except (TypeError, ValueError, IndexError):
        lines.append("GPU unavailable")
    mem = d.get("ram")
    if isinstance(mem, dict) and mem.get("total_mib"):
        lines.append(f"RAM {fmt_mib(mem.get('available_mib') or 0)} available")
    if m.get("speed"):
        lines.append(widget_rate(m["speed"]))
    visual = [v for v in (d.get("visual") or []) if isinstance(v, str)]
    if visual:
        lines.append(visual[0])
    metrics = placement_info(m).get("engine", {}) if m else {}
    context = metrics.get("max_context") or m.get("ctx")
    if context:
        lines.append(f"CTX {int(context) // 1024}k" if int(context) >= 1024
                     else f"CTX {context}")
    elif visual:
        pass
    if d.get("errors"):
        lines.append("! " + "; ".join(d["errors"])[:36])
    return [clip(line) for line in lines[:5]]


def widget_rate(speed):
    if not speed or speed.get("kind") == "prefill":
        return speed_text(speed)
    pre = speed.get("prefill_tps", speed.get("prompt_tps"))
    if pre is None or speed.get("tps") is None:
        return speed_text(speed)
    age = max(0, int(time.time() - speed["timestamp"]))
    label = speed["kind"] if speed["kind"] != "last reply" else (
        f"{age}s ago" if age < 60 else f"{age // 60}m ago")
    return f'{speed["tps"]:.1f} decode · {pre:.0f} prefill tok/s · {label}'


def html_widget(d):
    label = lambda s: font(ACCENT, s)
    dim = lambda s: font(DIM, s)
    lines = []

    gpu = d["gpu"]
    for detail in d.get("visual", []):
        lines.append(f'{label("MEDIA ")} {html.escape(detail)}')
    gpu_str = ""
    if gpu is not None:
        total_mib, used_mib, _, gpuinfo = gpu
        bits = []
        if gpuinfo.get("temp") is not None:
            bits.append(f"GPU {gpuinfo['temp']}°C")
        if gpuinfo.get("power") is not None:
            bits.append(f"{gpuinfo['power']:.0f}W")
        gpu_str = " · ".join(bits)

    if gpu is None:
        lines.append(f'{label("GPU   ")} {font(AMBER, "UNKNOWN — telemetry unavailable")}')
    if not d["models"]:
        lines.append(f'{label("MODEL ")} {dim("no model observed; residency unverified")}')
    if gpu is not None and not d["models"]:
        vram_txt = (f"{fmt_mib(used_mib).replace(' ', '')}/"
                    f"{fmt_mib(total_mib).replace(' ', '')} desktop/apps")
        lines.append(f'{label("VRAM  ")} {bar(used_mib / total_mib)} {dim(vram_txt)}')

    for m in d["models"]:
        m = {k: html.escape(v) if isinstance(v, str) else v for k, v in m.items()}
        placement = placement_info(m)
        engine_metrics = placement.get('engine', {})
        live = placement.get('live', {})
        identity = m['model'] or m['api'] or 'UNKNOWN'
        if identity.startswith('expected: ') and m['api'] == identity.removeprefix('expected: '):
            identity = m['api']
        model = f"<b>{identity}</b>"
        extra = []
        quant = quant_of(m["file"])
        if quant:
            extra.append(quant)
        context = engine_metrics.get('max_context') or m['ctx']
        if context:
            extra.append(f"ctx {context}")
        if extra:
            model += " " + dim("(" + " · ".join(extra) + ")")
        lines.append(f'{label("MODEL ")} {model}')
        state = live.get('phase') or live.get('state') or m['state']
        basalt = m.get('basalt') if isinstance(m.get('basalt'), dict) else {}
        if m['engine'] == 'basalt' and basalt:
            if basalt.get('loading'):
                state = 'loading'
            elif basalt.get('loaded') is False:
                state = 'not loaded'
            else:
                state = 'ready'
        if live.get('state') == 'reading' and live.get('prompt_total'):
            read, total = live.get('prompt_read', 0), live['prompt_total']
            lines.append(f'{label("PROMPT")} {bar(read / total)} {read // 1024}K/{total // 1024}K')
        else:
            lines.append(f'{label("STATE ")} {dim(ENGINE_LABELS.get(m["engine"], m["engine"]) + " · " + html.escape(str(state)))}')
        if not m["api"]:
            lines.append(f'{label("API   ")} {dim("UNKNOWN — unreachable/unverified")}')
        speed = html.escape(widget_rate(m.get('speed')))
        rate, separator, detail = speed.partition(' · ')
        lines.append(f'{label("SPEED ")} {font(ACCENT, rate)}{dim(separator + detail)}')

        if gpu is not None:
            vram = fmt_mib(used_mib) + '/' + fmt_mib(total_mib)
            if m.get('vram_measured') is not None:
                vram += ' · model ' + fmt_mib(m['vram_measured'])
            lines.append(f'{label("GPU   ")} {bar(used_mib / total_mib)} {vram}')
        else:
            lines.append(f'{label("GPU   ")} {dim("unavailable")}')
        if m.get('ram_measured') is not None:
            lines.append(f'{label("RAM   ")} {dim("model " + fmt_mib(m["ram_measured"]) + " measured")}')
        elif placement.get('memory') is not None:
            text = 'Model ' + fmt_mib(placement['memory'])
            if placement.get('limit') is not None:
                text += '/' + fmt_mib(placement['limit'])
            if placement.get('swap'):
                text += ' · swap ' + fmt_mib(placement['swap'])
            graph = bar(placement['memory'] / placement['limit']) + ' ' if placement.get('limit') else ''
            lines.append(f'{label("RAM   ")} {graph}{text.removeprefix("Model ")}')
        if engine_metrics.get('expert_cache_mib') is not None:
            text = 'Experts GPU ' + fmt_mib(engine_metrics['expert_cache_mib'])
            if engine_metrics.get('arena_mib') is not None:
                text += ' · RAM ' + fmt_mib(engine_metrics['arena_mib'])
            lines.append(f'{label("TIERS ")} {dim(text)}')
        if 'spill_mib' in placement:
            text = 'Spill ' + fmt_mib(placement['spill_mib'])
            if placement.get('spill_limit'):
                text += '/' + fmt_mib(float(placement['spill_limit']))
            limit = float(placement.get('spill_limit') or 0)
            graph = bar(placement['spill_mib'] / limit) + ' ' if limit > 0 else ''
            lines.append(f'{label("NVMe  ")} {graph}{dim(text.removeprefix("Spill ") + " spill")}')
        if placement.get('read_rate') is not None:
            lines.append(f'{label("READ  ")} {dim(fmt_rate(placement["read_rate"]) + " · model service disk I/O")}')
        elif placement.get('group'):
            lines.append(f'{label("READ  ")} {dim("sampling" if "read_bytes" in placement else "unavailable · no service I/O counters")}')

        expected_model = m["model"].removeprefix("expected: ")
        mismatch = m["api"] and expected_model and m["api"].split(",")[0].strip() != expected_model
        if mismatch:
            lines.append(f'{font(RED, "⚠")} port actually serves: '
                         f'{font(RED, m["api"])}')
    if gpu_str:
        lines.append(dim(gpu_str))

    # System vitals — the same data kvitals showed, read straight from the
    # sources (/proc, lm-sensors) with no dependency on the sensor daemon.
    mem = read_meminfo()
    if mem:
        used_mem, total_mem = mem
        available = total_mem - used_mem
        filled = max(0, min(BAR_SEGMENTS, round(used_mem / total_mem * BAR_SEGMENTS)))
        graph = font(ACCENT, "█" * filled) + font(GREEN, "█" * (BAR_SEGMENTS - filled))
        lines.append(f'{label("SYSTEM")} {graph} {fmt_mib(used_mem)}/{fmt_mib(total_mem)}')
        lines.append(f'{label("FREE  ")} {font(ACCENT, fmt_mib(available) + " RAM available")}')
        if available < 8192:
            lines.append(font(RED, 'WARNING: low system RAM headroom'))
        elif available < 12288:
            lines.append(font(AMBER, 'CAUTION: system RAM headroom below 12 GiB'))
    if ERRORS:
        lines.append(font(AMBER, "UNKNOWN · " + html.escape("; ".join(ERRORS))))
    for row in d.get("unknown_clients") or []:
        identity = (row.get("served") or ", ".join(row.get("models") or [])
                    or row.get("engine") or "process")
        memory = f" · {fmt_mib(row['mib'])}" if row.get("mib") is not None else ""
        detail = "pid {} {}{} · process only".format(row.get("pid"), identity, memory)
        lines.append(f'{label("UNKNOWN")} {dim(detail)}')
    if d.get("sample_id"):
        lines.append(dim("SAMPLE " + str(d["sample_id"])))
    return "<br>".join(lines)


def plain_long(d):
    """Detailed plain-text report for the hover tooltip / CLI use."""
    sample = d.get("sample_id")
    out = [f'SAMPLE {d["timestamp"]}' + (f' · {sample}' if sample else '')]
    out.extend("MEDIA  " + row for row in d.get("visual", []))
    gpuinfo = d["gpu"][3] if d["gpu"] else {}
    gpu = d["gpu"]
    g = []
    if gpuinfo.get("name"):
        g.append(gpuinfo["name"])
    if gpuinfo.get("temp") is not None:
        g.append(f"{gpuinfo['temp']}°C")
    if gpuinfo.get("power") is not None:
        g.append(f"{gpuinfo['power']:.0f} W")
    out.append(f"GPU    {' · '.join(g) or 'UNKNOWN — telemetry unavailable'}")
    mem = read_meminfo()
    if mem:
        out.append(f"RAM    {fmt_mib(mem[0])} / {fmt_mib(mem[1])} used")
    _, fan = read_sensors()
    if fan is not None:
        out.append(f"FAN    {fan} rpm")
    up = read_uptime()
    if up:
        out.append(f"UPTIME {up}")

    if not d["models"]:
        out.append("MODEL  no model observed; residency unverified")
        if gpu:
            out.append(f"VRAM   {fmt_mib(gpu[1])} used by desktop/apps "
                       f"(card {fmt_mib(gpu[0])})")
    for m in d["models"]:
        unit = m["unit"] or "(no systemd unit)"
        out.append(f"ENGINE {ENGINE_LABELS.get(m['engine'], m['engine'])}"
                   + (f"  (selected profile {m['profile']})" if m.get('profile') else ""))
        out.append(f"UNIT   {unit}")
        out.append(f"STATE  {m['state']} · {m['status']}")
        model = m["model"]
        extra = []
        quant = quant_of(m["file"])
        if quant:
            extra.append(quant)
        if m["ctx"]:
            extra.append(f"ctx {m['ctx']}")
        if m["ngl"]:
            extra.append(f"ngl {m['ngl']}")
        if extra:
            model += "  (" + " · ".join(extra) + ")"
        out.append(f"MODEL  {model}")
        out.append(f"FILE   {m['file']}")
        if m.get('vram_measured') is not None:
            out.append(f"VRAM   {fmt_mib(m['vram_measured'])} profile measured"
                       + (f"  (GPU used {fmt_mib(gpu[1])})" if gpu else ""))
        else:
            out.append(f"VRAM   {fmt_mib(m['vram'])}"
                       + (f"  (GPU used {fmt_mib(gpu[1])})" if gpu else ""))
        if m.get('ram_measured') is not None:
            out.append(f"RAM    {fmt_mib(m['ram_measured'])} profile measured"
                       f" · {fmt_mib(m['rss'])} resident")
        else:
            out.append(f"RAM    {fmt_mib(m['rss'])} resident")
        out.append(f"PORT   {m['port']}")
        out.append(f"API     answers as: {m['api'] or 'UNKNOWN — unreachable/unverified'}")
        out.append(f"SPEED  {speed_text(m.get('speed'))}")
        if (m.get("speed") or {}).get("detail"):
            out.append("REPLY  " + m["speed"]["detail"])
        basalt = m.get('basalt') if isinstance(m.get('basalt'), dict) else {}
        if basalt:
            activity = basalt.get('activity') if isinstance(basalt.get('activity'), dict) else {}
            context = basalt.get('context') if isinstance(basalt.get('context'), dict) else {}
            machine = basalt.get('machine') if isinstance(basalt.get('machine'), dict) else {}
            bgpu = machine.get('gpu') if isinstance(machine.get('gpu'), dict) else {}
            conc = basalt.get('concurrency') if isinstance(basalt.get('concurrency'), dict) else {}
            out.append(f"BASALT  loaded {basalt.get('loaded')} · loading {basalt.get('loading')}"
                       f" · in flight {activity.get('in_flight', '?')}"
                       f" · serving {conc.get('serving', '?')}")
            out.append(f"CONTEXT {context.get('max_positions', '?')} tokens"
                       f" · GPU {bgpu.get('used_mib', '?')} MiB")
        placement = placement_info(m)
        if placement.get('memory') is not None:
            out.append(f"SERVICE RAM {fmt_mib(placement['memory'])} / {fmt_mib(placement.get('limit'))}")
        if 'spill_mib' in placement:
            out.append(f"NVMe SPILL {fmt_mib(placement['spill_mib'])} allocated")
        metrics = placement.get('engine', {})
        if metrics:
            out.append(f"EXPERT TIERS GPU {fmt_mib(metrics.get('expert_cache_mib'))}; RAM {fmt_mib(metrics.get('arena_mib'))}")
            out.append(f"CONTEXT {metrics.get('max_context', '?')} tokens; KV {metrics.get('kv', '?')}; GPU-resident cells {metrics.get('kv_resident', '?')}")
    if d["others_vram"] >= VRAM_OTHER_MIN_MIB:
        out.append(f"OTHER  + {fmt_mib(d['others_vram'])} (compositor, browser …)")
    for row in d.get("unknown_clients") or []:
        identity = (row.get("served") or ", ".join(row.get("models") or [])
                    or row.get("engine") or "process")
        memory = f" · {fmt_mib(row['mib'])}" if row.get("mib") is not None else ""
        out.append(f"UNKNOWN CLIENT {row.get('pid')} {row.get('argv0') or ''}"
                   f" · {identity}{memory} · process only")
    switches = last_switches()
    if switches:
        out.append("LAST SWITCHES")
        out.extend("  " + s for s in switches)
    if ERRORS:
        out.append("UNKNOWN " + "; ".join(ERRORS))
    return "\n".join(out)


def watch_speeds():
    """Independent of the tray; no model starts or inference requests."""
    import local_model_speeds as speeds
    while True:
        ERRORS.clear()
        doc = speeds.load(speeds.peak_path())
        changed = False
        for pid, row, state in managed_processes():
            if pid <= 0 or state != "active":
                continue
            mid = row["id"]
            engine = (selected_profile(row)[1] or {}).get("engine") or row["engine"]
            process = read_process(pid)
            if not process or process[2] != row["unit"]:
                continue
            port = get_arg(process[0], "--port") or row.get("port")
            try:
                secondary = json.loads((speeds.sidecar_path().parent / "ports" / f"{mid}.json").read_text())["port"]
                if type(secondary) is int and 18083 <= secondary <= 18099:
                    port = secondary
            except (OSError, KeyError, ValueError, TypeError):
                pass
            replies = []
            status = basalt_status(port, read_api_key(process[0])) if engine == "basalt" else None
            model_speed(pid, row["unit"], engine, port, status, row["_invocation"], replies)
            if speeds.keep_peak(doc, mid, engine, replies):
                changed = True
        if changed and not speeds.save(doc, speeds.peak_path()):
            raise OSError("could not save decode peaks")
        time.sleep(5)


def main():
    def deadline(signum, frame):
        raise SampleDeadline("whole sample deadline exceeded")

    signal.signal(signal.SIGALRM, deadline)
    signal.setitimer(signal.ITIMER_REAL, SAMPLE_TIMEOUT_S)
    d = collect()
    sys.path.insert(0, str(pathlib.Path.home() / ".agents/scripts/adaptive-inference"))
    from visual_activity import descriptions
    d["visual"] = descriptions(d["gpu"][2] if d["gpu"] else {})
    if "--long" in sys.argv:
        print(plain_long(d))
    elif "--compact" in sys.argv:
        mem = read_meminfo()
        if mem:
            d["ram"] = {"total_mib": mem[1], "available_mib": mem[1] - mem[0]}
        d["errors"] = list(ERRORS)
        print("\n".join(plain_compact(d)))
    else:
        print(html_widget(d))


if __name__ == "__main__":
    if "--watch-speeds" in sys.argv:
        sys.exit(watch_speeds())
    try:
        main()
    except Exception as exc:  # never leave the widget blank without a reason
        signal.setitimer(signal.ITIMER_REAL, 0)
        message = f"SAMPLE {timestamp()} · UNKNOWN — model-vitals: {type(exc).__name__}: {exc}"
        print(message if "--long" in sys.argv else html.escape(message))
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)

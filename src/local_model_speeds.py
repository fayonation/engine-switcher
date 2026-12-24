#!/usr/bin/env python3
"""Passive tok/s watcher shared by the tray probe and the Models console.

The engines already compute per-request decode/prefill counters and expose
them at ``/metrics`` (``totals``: decode_ms, output_tokens, prompt_ms,
prompt_tokens, requests).  This module only *reads* those counters: the tray
probe appends one sample per resident engine to a small sidecar document,
keeps a rolling window, and persists the result so the console can show an
observed "what does this model actually do on this machine" speed next to
the registry's prior benchmark.  No inference is ever triggered here and no
admission slot is consumed.

Pure module: no Qt, no systemd, fail-silent on every I/O path.  Installed
beside the scripts as ``local_model_speeds.py`` (a module, like
``local_model_profiles.py``) so both entrypoints import the same code.
"""
from __future__ import annotations

import json
import math
import os
import time
import urllib.request
from pathlib import Path

WINDOW_S = 600.0               # rolling observation window
MIN_WINDOW_DECODE_MS = 1000.0  # below this there is no honest rate
MAX_SAMPLES = 256              # hard cap; WINDOW_S pruning does the work
FETCH_TIMEOUT_S = 2.0
SIDECAR_ENV = "LOCAL_MODEL_SPEEDS"
MODULE_ENV = "LOCAL_MODEL_SPEEDS_MODULE"


def sidecar_path() -> Path:
    """Where the probe persists observations (env override for tests)."""
    override = os.environ.get(SIDECAR_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".local/state/local-model/speeds.json"


def _get(port, path, timeout):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}")
    with opener.open(request, timeout=timeout) as response:
        return response.read(2 * 1024 * 1024)


def parse_prometheus_metrics(text):
    """Normalize llama.cpp/NInfer Prometheus /metrics into the JSON shape.

    Returns {engine: {model: ""}, totals: {requests, output_tokens,
    decode_ms}} or None when the counters are missing.  Model identity is
    filled by the caller from /stats or /v1/models.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, rest = line.partition(" ")
        if not sep:
            continue
        if "{" in name:
            name = name.split("{", 1)[0]
        try:
            values[name] = float(rest.split()[0])
        except (ValueError, IndexError):
            continue
    output = values.get("llamacpp:tokens_predicted_total")
    decode_s = values.get("llamacpp:tokens_predicted_seconds_total")
    if output is None or decode_s is None:
        return None
    requests = values.get("ninfer:requests_total")
    if requests is None:
        requests = values.get("llamacpp:n_decode_total", 0)
    return {
        "engine": {"model": "", "gen": None},
        "totals": {
            "requests": requests,
            "output_tokens": output,
            "decode_ms": decode_s * 1000.0,
        },
    }


def served_model(port, timeout=FETCH_TIMEOUT_S):
    """Engine-served model id from /stats or /v1/models, or None."""
    for path in ("/stats", "/v1/models"):
        try:
            data = json.loads(_get(port, path, timeout))
        except (OSError, ValueError, UnicodeError):
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("model"), str) and data["model"]:
            return data["model"]
        rows = data.get("data")
        if isinstance(rows, list) and rows and isinstance(rows[0], dict):
            model = rows[0].get("id")
            if isinstance(model, str) and model:
                return model
    return None


def fetch_metrics(port, timeout=FETCH_TIMEOUT_S):
    """GET ``http://127.0.0.1:<port>/metrics`` as normalized JSON, or None.

    Supports the legacy JSON /metrics shape (Strata/Xolotl) and the
    Prometheus text shape exposed by NInfer and llama.cpp.  Loopback only, no
    proxy, bounded.  Never raises: the watcher degrades to "no sample" when an
    engine is restarting or unreachable."""
    try:
        raw = _get(port, "/metrics", timeout)
    except (OSError, ValueError, UnicodeError):
        return None
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except (ValueError, UnicodeError):
        pass
    try:
        parsed = parse_prometheus_metrics(raw.decode("utf-8", "replace"))
    except Exception:
        return None
    if not parsed:
        return None
    model = served_model(port, timeout)
    if not model:
        return None
    parsed["engine"]["model"] = model
    return parsed


def totals_sample(metrics, now=None):
    """One watcher sample from an engine's /metrics payload, or None.

    The sample carries the engine's own served model id (``engine.model``),
    the engine generation (restart detection) and the cumulative decode
    counters the rate math differentiates.  Prompt counters are deliberately
    not tracked: the engine's ``prompt_tokens`` mixes cache-reused tokens
    with freshly-prefilled ones, so no honest prefill rate can be derived
    from the lifetime totals (see window_rate)."""
    if not isinstance(metrics, dict):
        return None
    engine = metrics.get("engine")
    totals = metrics.get("totals")
    if not isinstance(engine, dict) or not isinstance(totals, dict):
        return None
    model = engine.get("model")
    if not isinstance(model, str) or not model:
        return None
    sample = {"t": time.time() if now is None else now, "model": model}
    for key in ("requests", "output_tokens", "decode_ms"):
        value = totals.get(key)
        if not isinstance(value, (int, float)) or value < 0:
            return None
        sample[key] = value
    gen = engine.get("gen")
    sample["gen"] = gen if isinstance(gen, int) else None
    return sample


def _restarted(last, sample):
    """True when the engine restarted between two samples.

    A new generation, or any cumulative counter going backwards, means the
    deltas across the gap are nonsense and the chain must start fresh."""
    if (sample.get("gen") is not None and last.get("gen") is not None
            and sample["gen"] != last["gen"]):
        return True
    return (sample["output_tokens"] < last["output_tokens"]
            or sample["decode_ms"] < last["decode_ms"]
            or sample["requests"] < last["requests"])


def window_rate(samples, window_s=WINDOW_S, now=None):
    """Decode tok/s over the span covered by ``samples``.

    The rate is the *delta* of the engine's own cumulative counters across
    the window: the denominator is decode_ms the engine actually spent
    decoding inside the window, so idle gaps and shared-slot traffic are
    reflected honestly.  None when the window holds no decodable work.

    Decode only, on purpose.  ``output_tokens/decode_ms`` is unambiguous and
    is exactly what the ``tok/s`` column and the registry's ``measured_tok_s``
    benchmark mean.  Prefill is *not* reported: ``totals.prompt_tokens``
    counts cache-reused tokens while ``prompt_ms`` measures only the compute
    for the newly-prefilled ones, so their ratio overstates prefill by tens
    of times.  We would rather show no prefill than a wrong one."""
    now = time.time() if now is None else now
    kept = [s for s in samples if s.get("t", 0) >= now - window_s]
    if len(kept) < 2:
        return None
    first, last = kept[0], kept[-1]
    d_decode = last["decode_ms"] - first["decode_ms"]
    d_output = last["output_tokens"] - first["output_tokens"]
    if d_decode < MIN_WINDOW_DECODE_MS or d_output <= 0:
        return None
    return {"decode_tok_s": round(d_output / (d_decode / 1000.0), 1),
            "window_s": round(last["t"] - first["t"], 1),
            "samples": len(kept),
            "at": last["t"]}


def record(doc, sample, window_s=WINDOW_S):
    """Append one sample under its engine model id; return the window rate.

    ``doc`` (the sidecar document) is mutated in place.  Samples older than
    the window are pruned; a restarted engine starts a fresh chain."""
    if (not isinstance(doc, dict) or not isinstance(sample, dict)
            or not sample.get("model")
            or not isinstance(sample.get("t"), (int, float))):
        return None
    models = doc.setdefault("models", {})
    chain = models.setdefault(sample.get("model"), {"samples": []})
    if not isinstance(chain, dict):
        chain = {"samples": []}
        models[sample.get("model")] = chain
    samples = chain.setdefault("samples", [])
    if samples and _restarted(samples[-1], sample):
        samples.clear()
    samples.append(sample)
    cutoff = sample["t"] - window_s
    samples[:] = [s for s in samples if s.get("t", 0) >= cutoff][-MAX_SAMPLES:]
    return window_rate(samples, window_s, sample["t"])


def observed(doc, model_id, window_s=WINDOW_S, now=None):
    """The current window rate for ``model_id``, or None.  Never raises."""
    if not isinstance(doc, dict) or not model_id:
        return None
    chain = (doc.get("models") or {}).get(model_id)
    if not isinstance(chain, dict):
        return None
    samples = chain.get("samples")
    if not isinstance(samples, list):
        return None
    return window_rate(samples, window_s, now)


def load(path=None):
    """The sidecar document, or an empty one on any problem."""
    try:
        data = json.loads(Path(path or sidecar_path()).read_text())
    except (OSError, ValueError, UnicodeError):
        return {"models": {}}
    if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
        return {"models": {}}
    return data


def save(doc, path=None):
    """Atomic write (tmp + rename).  Returns False on any I/O problem."""
    target = Path(path or sidecar_path())
    tmp = target.with_name(target.name + f".tmp.{os.getpid()}")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(doc, separators=(",", ":")))
        os.replace(tmp, target)
    except (OSError, ValueError):
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def peak_path():
    return sidecar_path().with_name("decode-peaks.json")


def keep_peak(doc, model, engine, replies):
    """Only native completed decode clocks, never mixed or partial buckets."""
    models = doc.setdefault("models", {})
    best = models.get(model, {}).get("tps", 0)
    changed = False
    for rate, count in replies:
        if (type(count) is int and count >= 64 and type(rate) in (float, int)
                and math.isfinite(rate) and rate > best):
            best = rate
            models[model] = dict(tps=rate, tokens=count, engine=engine, at=time.time())
            changed = True
    return changed


def display(entry, doc, running, window_s=WINDOW_S, now=None):
    """``(value, estimate, tooltip)`` for the console's tok/s cell.

    Running models with windowed engine counters report the observed speed
    (a measurement, not an estimate); everyone else falls back to the
    registry's prior benchmark.  Never raises."""
    rate = observed(doc, entry.get("id"), window_s, now) if running else None
    decode = (rate or {}).get("decode_tok_s")
    if isinstance(decode, (int, float)) and decode > 0:
        at = time.strftime("%H:%M", time.localtime(rate.get("at") or now or time.time()))
        return (decode, False,
                f"Observed decode under live load · rolling "
                f"{rate.get('window_s', 0):.0f}s window · updated {at}")
    measured = entry.get("measured_tok_s")
    if isinstance(measured, (int, float)) and measured > 0:
        return measured, True, "Prior short-turn benchmark (registry estimate)."
    return None, True, "Not measured."

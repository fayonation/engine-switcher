"""Per-switch context plans. Only reduce existing limits; never relax admission."""
import json
import os
from pathlib import Path
import shlex
import tempfile

from local_model_profiles import resolve_model

FLAGS = {"-c", "--ctx", "--ctx-size", "--max-ctx", "--max-context", "--context-size"}
CONFIG = {"strata": "strata_profile", "polystrata": "engine_config",
          "xolotl": "engine_config", "maya": "maya_config"}
BONSAI = {"prism-bonsai", "prism-bonsai-gpu"}
# Fixed-profile script engines: (maximum context, smallest safe preset,
# override key consumed by local-model-exec as an environment variable).
SCRIPT_CONTEXT = {
    "prism-bonsai-27b": (32768, 32768, "bonsai_ctx"),
    "ninfer-all": (1019904, 16384, "ninfer_ctx"),
}
# Safe default offered first by the Switcher (no --context flag needed).
# NInfer's native 262,144-token window fits entirely in 16 GB VRAM; larger
# load-tested presets switch to rk4v4 + YaRN and spill KV beyond the
# on-device pool (~412K tokens) to pinned host RAM.
SCRIPT_DEFAULT = {
    "prism-bonsai-27b": 32768,
    "ninfer-all": 262144,
}


def index(args):
    positions = [i + 1 for i, flag in enumerate(args[:-1]) if flag in FLAGS]
    if len(positions) != 1:
        raise ValueError("No unique context setting")
    return positions[0]


def source(row):
    model = resolve_model(row)
    engine = model["engine"]
    key = CONFIG.get(engine)
    if key:
        config = json.loads(Path(model[key]).read_text())
        args = config["args"]
    elif engine in BONSAI:
        return model, {}, 131072
    elif engine in SCRIPT_CONTEXT:
        return model, {}, SCRIPT_CONTEXT[engine][0]
    elif engine in {"llama.cpp", "basalt"}:
        config, args = {}, model["args"]
    else:
        raise ValueError("Engine has no context adapter")
    return model, config, int(args[index(args)])


def options(row):
    model, config, maximum = source(row)
    floor = max(4096, int(config.get("reasoning_budget_tokens") or 0) + 1)
    if model["engine"] in SCRIPT_CONTEXT:
        floor = max(floor, SCRIPT_CONTEXT[model["engine"]][1])
    args = config.get("args", [])
    if "--kv-resident" in args:
        floor = max(floor, int(args[args.index("--kv-resident") + 1]))
    slots = int(model.get("slots") or 1)
    args = model.get("args") or []
    if "--parallel" in args:
        slots = int(args[args.index("--parallel") + 1])
    sizes = [k * 1024 for k in (8, 16, 32, 64, 96, 128, 192, 256,
                                384, 512, 768, 1024)]
    if model["engine"] == "llama.cpp" and slots > 1:
        sizes = [k * 1024 * slots for k in (4, 8, 16, 32, 64, 128)]
    default = SCRIPT_DEFAULT.get(model["engine"], maximum) if model["engine"] in SCRIPT_CONTEXT else maximum
    values = [default] + [n for n in sizes if floor <= n < maximum and n != default and
                          (model["engine"] != "llama.cpp" or n % slots == 0)]
    if maximum != default and maximum >= floor:
        values.append(maximum)
    return values


def preview(row, tokens, available=None):
    """GiB. Never extrapolate total memory for unknown or pooled engines."""
    try:
        row = resolve_model(row)
    except (ValueError, KeyError, TypeError):
        return "Profile unavailable"
    ram = row.get("ram_mib")
    vram = row.get("vram_mib")
    parts = []
    args = row.get("args") or []
    if tokens and row["engine"] == "llama.cpp" and "--parallel" in args:
        slots = int(args[args.index("--parallel") + 1])
        if slots > 1:
            parts.append(f"{tokens//slots:,} tokens × {slots} slots")
    # Full-attention layers × KV heads × head width × K+V × fp16.
    # Excludes short windows, recurrent state, scratch and runtime overhead.
    geometry = {"lfm25-24b-a2b-cpu": (10, 8, 64),
                "gpt-oss-20b-mxfp4-cpu": (12, 8, 64)}
    if row["id"] in geometry and tokens:
        layers, heads, width = geometry[row["id"]]
        try:
            size = Path(row["gguf"]).stat().st_size
        except OSError:
            return "Model file unavailable"
        cache = tokens * layers * heads * width * 4
        parts.append(f"Weights + main cache ≈ {(size + cache)/2**30:.1f} GiB RAM before overhead")
    elif row["engine"] in BONSAI and tokens:
        pool = "RAM" if row["engine"] == "prism-bonsai" else "VRAM"
        parts.append(f"Main cache ≈ {tokens * 8192 / 2**30:.2f} GiB {pool} (included in budget)")
    elif row["engine"] == "prism-bonsai-27b" and tokens:
        parts.append(f"Fixed {tokens // 1024}K context (PrismML fork; cache included in budget)")
    elif row["engine"] == "ninfer-all" and tokens:
        # Measured KV/runtime at 262K (rk8v4) 7.41 GiB, 512K (rk4v4) 9.93
        # GiB, 768K 14.6 GiB and 996K 18.7 GiB (overflow sits in pinned host
        # KV); interpolate between those anchors rather than guessing.
        if tokens <= 262144:
            estimate = 7.41 * tokens / 262144
            parts.append(f"KV/state ≈ {estimate:.1f} GiB VRAM (rk8v4)")
        elif tokens <= 524288:
            estimate = 7.41 + (tokens - 262144) * 10250 / 2**30
            parts.append(f"KV/state ≈ {estimate:.1f} GiB (rk4v4 + YaRN)")
        else:
            estimate = 9.93 + (tokens - 524288) * 18600 / 2**30
            parts.append(f"KV/state ≈ {estimate:.1f} GiB incl. pinned host KV (rk4v4 + YaRN)")
    else:
        evidence = row.get("validation")
        if not isinstance(evidence, dict):
            evidence = {}
        peak = evidence.get("cgroup_memory_peak_mib")
        if (peak and evidence.get("status") == "pass" and
                evidence.get("context") == tokens and not evidence.get("concurrent_streams")):
            parts.append(f"Prior peak incl. file cache: {peak/1024:.1f} GiB RAM")
        else:
            parts.append("Context savings unknown")
    if ram is not None and vram is not None:
        parts.append(f"Budget: {ram/1024:.1f} GiB RAM / {vram/1024:.1f} GiB VRAM")
        if available is not None:
            delta = available - ram
            parts.append(f"{abs(delta)/1024:.1f} GiB RAM {'short of' if delta < 0 else 'above'} budget before unloading")
    return "  ·  ".join(parts)


def write_private(path, text, mode):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(text)
    os.chmod(f.name, mode)
    os.replace(f.name, path)


def prepare(row, tokens, root):
    """Prepare a private profile before any unload. Return only launch overrides."""
    if type(tokens) is not int or tokens not in options(row)[1:]:
        raise ValueError("Context is outside this model's supported presets")
    model, config, _ = source(row)
    engine = model["engine"]
    if engine in BONSAI:
        return {"bonsai_ctx": str(tokens)}
    if engine in SCRIPT_CONTEXT:
        return {SCRIPT_CONTEXT[engine][2]: str(tokens)}
    if not config:
        args = list(model["args"])
        args[index(args)] = str(tokens)
        return {"args": args}
    key = CONFIG[engine]
    original = model[key]
    if not Path(original).is_absolute() or Path(model["id"]).name != model["id"] or model["id"] in ("", ".."):
        raise ValueError("Invalid profile path or identifier")
    folder = root / "context-profiles" / model["id"] / str(tokens)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / Path(original).name
    for field in ("args", "args_written", "user_args"):
        args = config.get(field)
        if isinstance(args, list) and any(a in FLAGS for a in args):
            args[index(args)] = str(tokens)
    write_private(path, json.dumps(config, indent=2), 0o600)
    result = {key: str(path)}
    if engine != "strata":
        script_key = "maya_start_script" if engine == "maya" else "start_script"
        script = Path(model[script_key])
        text = script.read_text()
        marker = "--config " + original
        if (not script.is_absolute() or not os.access(script, os.X_OK)
                or text.count(marker) != 1 or "$0" in text):
            raise ValueError("Launcher cannot safely select a private config")
        wrapper = folder / "launch.sh"
        write_private(wrapper, text.replace(marker, "--config " + shlex.quote(str(path))), 0o700)
        result[script_key] = str(wrapper)
    return result

"""Conservative, local-only profiles. Unknown engine interfaces fail closed."""
import os
import subprocess
from pathlib import Path

NEW_ENGINES = {"basalt", "tandem"}
PROFILE_FIELDS = {
    "engine", "executable", "args", "model_file", "gguf", "vram_mib", "ram_mib",
    "backend_auth", "enabled", "notes", "interface_verified", "version",
    "python", "workdir", "ld_library_path",
}
# Canonical order mirrors the leader's runtime-verified Basalt command.
# Source: basalt v0.6.2 engine help and docs/models/qwen38-flash-next.md.
BASALT_OPTIONS = (
    ("--max-context", "positive"),
    ("--fit-max-tokens", "flag"),
    ("--kv", "kv"),
    ("--kv-resident", "positive"),
    ("--resident-experts", "flag"),
    ("--resident-budget-gib", "positive"),
    ("--expert-cache", "cache"),
    ("--prefill", "positive"),
    ("--ram-reserve-mib", "positive"),
    ("--vram-reserve-mib", "positive"),
    ("--spec", "nonnegative"),  # source: 0 turns the draft window off
    ("--expert-profile", "path"),
    ("--ple-io", "ple_io"),
    ("--suffix-draft", "nonnegative"),
    ("--pool-workers", "positive"),
    ("--prompt-cache", "nonnegative"),
    ("--checkpoint-pool-mib", "nonnegative"),
    ("--conversation-cache-mib", "nonnegative"),
    ("--conversation-cache-disk-mib", "nonnegative"),
    ("--reasoning-effort", "reasoning"),
)
KV_FORMATS = {"fp16", "int8", "fp8", "q4_0", "nvfp4", "k8v4", "k8v5"}
ENGINE_OPTIONS = {"basalt": BASALT_OPTIONS, "tandem": ()}

# V3-01 auto-first placement policy (design:
# assets/reports/v3-01-policy-design-20261205/v3-01-policy-design.md).
# P3 placement metadata, written next to "validation"; rows without a
# "placement" block are grandfathered pre-policy rows.
PLACEMENT_FIELDS = {"source", "evidence", "granted", "owner_override"}
PLACEMENT_SOURCES = {"auto-first", "explicit", "measured-override"}
# P2 denylist: flags whose combination measured 6.90 tok/s (8x slower) on the
# same GGUF/build (qwen4 correction 2026-12-04). New MoE rows may not inherit
# them; bypass only via placement.owner_override: true in the row itself.
LLAMA_DENYLIST_FLAGS = ("--n-cpu-moe", "--cpu-moe", "--no-kv-offload")
# llama.cpp flag aliases that reach the same runtime option.
LLAMA_FLAG_ALIASES = {"-ngl": "--n-gpu-layers"}


def text(value, label):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


def absolute(value, label):
    value = text(value, label)
    if not Path(value).is_absolute():
        raise ValueError(f"{label} must be an absolute local path")
    return value


def _integer(value, minimum, label):
    if not isinstance(value, str) or not value.isascii() or not value.isdigit():
        raise ValueError(f"{label} must be an integer")
    number = int(value)
    if number < minimum:
        raise ValueError(f"{label} is out of range")
    return str(number)


def _option_value(kind, value):
    if kind == "positive":
        return _integer(value, 1, "integer option")
    if kind == "nonnegative":
        return _integer(value, 0, "integer option")
    if kind == "kv":
        if value not in KV_FORMATS:
            raise ValueError("unsupported KV format")
        return value
    if kind == "cache":
        return "auto" if value == "auto" else _integer(value, 1, "expert cache")
    if kind == "ple_io":
        if value not in {"direct", "mmap"}:
            raise ValueError("unsupported PLE IO mode")
        return value
    if kind == "reasoning":
        if value not in {"none", "low", "medium", "high"}:
            raise ValueError("unsupported reasoning effort")
        return value
    if kind == "path":
        value = absolute(value, "path option")
        if not Path(value).is_file():
            raise ValueError("path option must point to an existing file")
        return value
    raise ValueError("internal option type")


def tuning_args(engine, args):
    """Validate one occurrence per flag, then emit the documented canonical order."""
    if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
        raise ValueError("profile args must be a string array")
    schema = ENGINE_OPTIONS[engine]
    kinds = dict(schema)
    selected, i = {}, 0
    while i < len(args):
        raw, sep, inline = args[i].partition("=")
        option = raw.replace("_", "-")
        if option not in kinds:
            raise ValueError("profile option is not in the engine allowlist")
        if option in selected:
            raise ValueError("duplicate profile option")
        kind = kinds[option]
        if kind == "flag":
            if sep:
                raise ValueError("boolean engine flags take no value")
            selected[option] = None
        else:
            if sep:
                value = inline
            else:
                i += 1
                if i >= len(args):
                    raise ValueError("missing engine option value")
                value = args[i]
            selected[option] = _option_value(kind, value)
        i += 1
    out = []
    for option, _kind in schema:
        if option in selected:
            out.append(option)
            if selected[option] is not None:
                out.append(selected[option])
    return out


def llama_placement_defaults(model):
    """Rule P1: measured-best argv for a NEW llama.cpp row with no args.

    The exact verified winner for qwen4 (56.04 tok/s @ 131072, correction
    table of assets/reports/qwen4-setup-20261204/RESULT.md); the context comes
    from the row's own measured validation context when present, else a
    conservative 8192. No -ngl on purpose: --fit on lets the runtime pick the
    layer split, and the controller's -ngl override composes on top.
    """
    ctx = 8192
    validation = model.get("validation")
    if isinstance(validation, dict):
        measured = validation.get("context")
        if type(measured) is int and measured > 0:
            ctx = measured
    return ("-c", str(ctx), "--parallel", "1", "--fit", "on", "--fit-target", "512",
            "-fa", "on", "-ctk", "f16", "-ctv", "f16", "--jinja",
            "--reasoning-budget", "0", "-b", "2048", "-ub", "512",
            "--load-mode", "mmap+mlock", "--no-context-shift")


def validate_placement(model):
    """Rule P3: optional placement metadata next to "validation"; fails closed."""
    placement = model.get("placement")
    if placement is None:
        return
    if not isinstance(placement, dict):
        raise ValueError("placement must be an object")
    if set(placement) - PLACEMENT_FIELDS:
        raise ValueError("placement has unknown fields")
    source = placement.get("source")
    if source is not None and (not isinstance(source, str)
                               or source not in PLACEMENT_SOURCES):
        raise ValueError("placement.source is not a known source")
    for field in ("evidence", "granted"):
        if field in placement:
            text(placement[field], f"placement.{field}")
    if "owner_override" in placement and type(placement["owner_override"]) is not bool:
        raise ValueError("placement.owner_override must be a literal boolean")


def placement_owner_override(model):
    """True only for a literal placement.owner_override: true (fail closed)."""
    placement = model.get("placement")
    return isinstance(placement, dict) and placement.get("owner_override") is True


def placement_source(model, injected=False):
    """Rule P3 label for the startup diagnostics line."""
    placement = model.get("placement")
    if isinstance(placement, dict):
        source = placement.get("source")
        if source is not None:
            if source not in PLACEMENT_SOURCES:
                raise ValueError("placement.source is not a known source")
            return source
    return "auto-first" if injected else "explicit"


def _argv_flags(args):
    """Map llama.cpp flags (long/short, =-inline or value form) to raw values."""
    flags = {}
    i = 0
    while i < len(args):
        token = args[i]
        if not isinstance(token, str) or len(token) < 2 or not token.startswith("-"):
            raise ValueError("placement check requires flag/value argv")
        name, sep, inline = token.partition("=")
        name = name.replace("_", "-")
        name = LLAMA_FLAG_ALIASES.get(name, name)
        if sep:
            flags[name] = inline
        elif i + 1 < len(args) and not args[i + 1].startswith("-"):
            flags[name] = args[i + 1]
            i += 1
        else:
            flags[name] = None
        i += 1
    return flags


def llama_placement_check(args, model):
    """Rule P2: refuse the misconfiguration that measured 6.90 tok/s (fail closed).

    Bypassed only by placement.owner_override: true in the row itself.
    """
    if placement_owner_override(model):
        return
    flags = _argv_flags(args)
    for name in LLAMA_DENYLIST_FLAGS:
        if name in flags:
            raise ValueError(
                f"placement denylist: {name} measured 6.90 tok/s (8x slower) on "
                "the same file/build; refused unless placement.owner_override")
    if flags.get("--fit") == "off" and flags.get("--n-gpu-layers") == "99":
        raise ValueError(
            "placement denylist: --fit off with -ngl 99 forced the slow path "
            "(6.90 tok/s); refused unless placement.owner_override")


def llama_launch_args(model):
    """P1/P2 launch args for a llama.cpp row; explicit args are never rewritten.

    Absent or empty args auto-inherit the measured-best placement (P1) and are
    always denylist-checked. Explicit args on a policy-governed row (one with a
    "placement" block) are denylist-checked unless placement.owner_override.
    Rows without a placement block are grandfathered and returned unchanged.
    """
    args = model.get("args")
    if not args:
        injected = list(llama_placement_defaults(model))
        llama_placement_check(injected, model)
        return injected
    if not isinstance(args, list) or any(not isinstance(a, str) for a in args):
        raise ValueError("args must be a string array")
    if model.get("placement") is not None:
        llama_placement_check(args, model)
    return list(args)


def _validate_ld_library_path(value):
    value = absolute(value, "ld_library_path")
    parts = value.split(":")
    if any(not part or not Path(part).is_absolute() or not Path(part).is_dir()
           for part in parts):
        raise ValueError("ld_library_path entries must be existing absolute directories")
    return value


def _validate_runtime(profile, engine):
    python = profile.get("python")
    workdir = profile.get("workdir")
    if engine == "basalt":
        if python is None or workdir is None:
            raise ValueError("basalt profiles require python and workdir")
    if python is not None:
        python = absolute(python, "python")
        if not Path(python).is_file() or not os.access(python, os.X_OK):
            raise ValueError("python must be an executable interpreter file")
    if workdir is not None:
        workdir = absolute(workdir, "workdir")
        if not Path(workdir).is_dir():
            raise ValueError("workdir must be an existing directory")
    ld_library_path = profile.get("ld_library_path")
    if ld_library_path is not None:
        ld_library_path = _validate_ld_library_path(ld_library_path)
    return python, workdir, ld_library_path


def resolve_model(model):
    if not isinstance(model, dict):
        raise ValueError("model must be an object")
    validate_placement(model)
    selected = model.get("selected_profile", "legacy")
    text(selected, "selected_profile")
    if "profiles" in model and not isinstance(model["profiles"], dict):
        raise ValueError("profiles must be an object")
    if selected == "legacy":
        if model.get("engine") in NEW_ENGINES:
            raise ValueError("new engines require a validated selected profile")
        return dict(model)
    profiles = model.get("profiles", {})
    profile = profiles.get(selected)
    if not isinstance(profile, dict):
        raise ValueError("selected profile must name an object")
    if set(profile) - PROFILE_FIELDS:
        raise ValueError("profile cannot override identity or lifecycle fields")
    engine = profile.get("engine")
    if not isinstance(engine, str) or engine not in NEW_ENGINES:
        raise ValueError("new profiles must explicitly name basalt or tandem")
    for value in (model.get("enabled"), profile.get("enabled"), profile.get("interface_verified")):
        if type(value) is not bool:
            raise ValueError("enabled and interface_verified gates must be literal booleans")
    for field in ("id", "unit"):
        text(model.get(field), field)
    for field in ("alias", "served_id"):
        if field in model:
            text(model[field], field)
    if type(model.get("port")) is not int or not 0 < model["port"] < 65536:
        raise ValueError("port must be a valid integer")
    for field in ("vram_mib", "ram_mib"):
        if type(profile.get(field)) is not int or profile[field] <= 0:
            raise ValueError("profile requires explicit positive measured integer budgets")
    absolute(profile.get("executable"), "executable")
    text(profile.get("version"), "version")
    absolute(profile.get("model_file" if engine == "basalt" else "gguf"), "artifact")
    if profile.get("backend_auth") != "key-file":
        raise ValueError("new profiles require key-file authentication")
    python, workdir, ld_library_path = _validate_runtime(profile, engine)
    result = {**model, **profile, "args": tuning_args(engine, profile.get("args", [])),
              "python": python, "workdir": workdir,
              "ld_library_path": ld_library_path}
    result["enabled"] = (model["enabled"] is True and profile["enabled"] is True
                         and profile["interface_verified"] is True and engine != "tandem")
    # Tandem remains disabled until a queue-inclusive drain contract is implemented.
    return result


def validated_key_file(registry):
    path = absolute(registry.get("api_key_file"), "api_key_file")
    try:
        lines = Path(path).read_text().splitlines()
    except (OSError, UnicodeError):
        raise ValueError("backend key file is unreadable") from None
    # One shared key: Basalt reads first line, Tandem skips comments/empty lines.
    if len(lines) != 1 or not lines[0].strip() or lines[0].strip().startswith("#"):
        raise ValueError("backend key file must contain exactly one non-comment key")
    key = lines[0]
    if key != key.strip() or any(c.isspace() or ord(c) < 33 or ord(c) > 126 for c in key):
        raise ValueError("backend key must be a single printable ASCII token")
    return path


def child_environment(model):
    """A private copy; never mutate or print the controller's environment."""
    env = os.environ.copy()
    if model.get("ld_library_path"):
        env["LD_LIBRARY_PATH"] = model["ld_library_path"]
    return env


def basalt_vision_args(model):
    """Use this runtime's container reader; never load the model weights to probe vision."""
    probe = (
        "import sys; sys.path.insert(0, 'tools'); "
        "from model_file import ModelFile; "
        "print(int('vision/mmproj' in ModelFile(sys.argv[1]).sections))"
    )
    result = subprocess.run(
        [model["python"], "-c", probe, model["model_file"]],
        cwd=model["workdir"], env=child_environment(model),
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode != 0 or result.stdout.strip() not in {"0", "1"}:
        raise ValueError("cannot inspect Basalt model for vision support")
    # Dynamic encoding avoids a permanently resident vision sidecar.
    return ["--vision", "dynamic"] if result.stdout.strip() == "1" else []


def profile_argv(registry, model, port_override=None):
    """Revalidate at exec, including actual key content; never print credentials."""
    model = resolve_model(model)
    key = validated_key_file(registry)
    alias = model.get("served_id") or model.get("alias") or model["id"]
    port = int(port_override) if port_override else model["port"]
    common = ["--host", "127.0.0.1", "--port", str(port),
              "--api-key-file", key]
    if model["engine"] == "basalt":
        argv = [model["executable"], "serve", "--model", model["model_file"],
                "--python", model["python"], "--alias", alias, *common,
                "--parallel", "1", *basalt_vision_args(model)]
        return argv + model["args"]
    if model["engine"] == "maya":
        # Maya launches its own generated script; the exec gate revalidates the
        # script, config, workdir and environment before running it.
        return [absolute(model.get("maya_start_script"), "maya_start_script")]
    if model["engine"] == "strata":
        # Mirror the exec gate's strata construction; the gate revalidates.
        argv = [registry.get("strata_bin", str(Path.home() / ".local/bin/strata")),
                "serve", "--profile", model["strata_profile"],
                "--host", "127.0.0.1", "--port", str(port)]
        return argv + list(model.get("args", []))
    if model["engine"] != "llama.cpp":
        raise ValueError(f"engine {model['engine']} is not launchable by profiles")
    # llama.cpp branch: the V3-01 placement policy lives here (P1 defaults for
    # empty args, P2 denylist), so every caller shares one fail-closed contract.
    exe = registry.get("llama_server",
                       str(Path.home() / ".unsloth/llama.cpp/build/bin/llama-server"))
    argv = [exe, "-m", model["gguf"], "-a", alias, "-np", "1", *common]
    return argv + llama_launch_args(model)

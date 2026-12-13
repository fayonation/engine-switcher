#!/usr/bin/env python3
"""Exec helper for systemd: start one registry entry with llama-server.

This runs inside ExecStart, so it is the last gate a direct unit launch
passes: a disabled model or an already-owned port must fail here, not
silently bypass the operator tool's admission rules.
"""
import json
import hashlib
import os as _os
import sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from local_model_profiles import (resolve_model, profile_argv, child_environment,
                                  llama_launch_args, placement_source)
import os
import socket
import sys
import time
from pathlib import Path

REGISTRY = Path(
    os.environ.get("LOCAL_MODELS_JSON", Path.home() / ".config/local-models/models.json")
)
NGLOVERRIDE = Path.home() / ".local/state/local-model/args-override.json"
OVERRIDE_TTL_S = 900


def apply_ngl_override(model_id: str, args: list) -> list:
    """Apply a controller-written -ngl override (the --fit plan).

    Scoped to one model id and 15 minutes, so a crashed controller cannot
    silently change a later, deliberate start.
    """
    try:
        data = json.loads(NGLOVERRIDE.read_text())
        if data.get("model") != model_id:
            return args
        if time.time() - float(data.get("ts", 0)) > OVERRIDE_TTL_S:
            return args
        ngl = int(data["ngl"])
        if ngl < 0:
            return args
    except (OSError, ValueError, KeyError, TypeError):
        return args
    out = list(args)
    try:
        out[out.index("-ngl") + 1] = str(ngl)
    except (ValueError, IndexError):
        out += ["-ngl", str(ngl)]
    print(f"fit override: -ngl {ngl} for {model_id}", file=sys.stderr)
    return out


def placement_diagnostics(model_id: str, registry_bytes: bytes, model: dict) -> str:
    """Rule P3 (V3-01): one parseable provenance line per start.

    placement=<source> registry_sha=<sha256 of the registry file that
    authorized this start>; the digest matches the controller's generation
    stamp, so a launch can always be tied back to the exact registry bytes.
    """
    injected = model.get("engine") == "llama.cpp" and not model.get("args")
    source = placement_source(model, injected)
    digest = hashlib.sha256(registry_bytes).hexdigest()
    return f"placement={source} registry_sha={digest}"


def llama_policy_args(model: dict):
    """P1/P2 gate for the llama.cpp branch; returns (args, None) or (None, why)."""
    try:
        return llama_launch_args(model), None
    except ValueError as exc:
        return None, str(exc)


def effective_port(model_id: str, registry_port: int) -> int:
    """Secondary port assigned by `local-model add` for this session.

    The controller writes ~/.local/state/local-model/ports/<id>.json only for
    a resident added alongside another one; a model started as the only
    resident (and after boot-restore, which clears the directory) serves its
    registry port. Absent or malformed state always means the registry port.
    """
    try:
        value = json.loads((NGLOVERRIDE.parent / "ports" / f"{model_id}.json")
                           .read_text()).get("port")
    except (OSError, ValueError, TypeError, AttributeError):
        return registry_port
    # Only the secondary range the controller assigns to added residents is
    # honored; anything else (stale or corrupt state) means the registry port.
    return value if type(value) is int and 18083 <= value <= 18099 else registry_port


def port_owned(port: int) -> bool:
    """True when some process is already listening on the model port."""
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        with socket.socket() as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(1)
    return False


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: local-model-exec <model-id>", file=sys.stderr)
        return 2
    model_id = sys.argv[1]
    raw = REGISTRY.read_bytes()
    generation = NGLOVERRIDE.parent / "registry-generation.json"
    if generation.exists():
        expected = json.loads(generation.read_text())["sha256"]
        if hashlib.sha256(raw).hexdigest() != expected:
            print("refusing: registry generation changed during switch", file=sys.stderr)
            return 1
    registry = json.loads(raw)
    models = {m["id"]: m for m in registry["models"]}
    model = models.get(model_id)
    if model is None:
        print(f"unknown model id: {model_id}", file=sys.stderr)
        return 2
    model = resolve_model(model)
    if not model.get("enabled"):
        print(
            f"refusing: {model_id} is disabled "
            f"({model.get('notes', 'no reason given')}); "
            "direct unit starts may not bypass the registry",
            file=sys.stderr,
        )
        return 1
    # P3 diagnostics: emitted on every start, before any gate that may refuse.
    print(placement_diagnostics(model_id, raw, model), flush=True)
    port = effective_port(model_id, int(model["port"]))
    if port_owned(port):
        print(
            f"refusing: port {port} is already in use; "
            "a model server is running that this start did not account for",
            file=sys.stderr,
        )
        return 1
    if model.get("engine") in {"basalt", "tandem"}:
        argv = profile_argv(registry, model, port_override=port)
        child_env = child_environment(model)
        os.chdir(model["workdir"])
        os.execve(argv[0], argv, child_env)
        return 0
    if model.get("engine") == "maya":
        # The Maya stack: Maya's own generated start script and its own config
        # drive everything (pack, context, threads, vision, sampling, port).
        # This helper adds no engine flags on purpose: the entry exists to run
        # Maya's default configuration unchanged. Fail closed on every input.
        script = model.get("maya_start_script")
        workdir = model.get("workdir")
        extra_env = model.get("maya_env") or {}
        for label, value in (("maya_start_script", script), ("workdir", workdir)):
            if not isinstance(value, str) or not value or not os.path.isabs(value):
                print(f"refusing: {label} must be an absolute path", file=sys.stderr)
                return 1
        if not os.path.isfile(script) or not os.access(script, os.X_OK):
            print("refusing: maya start script is missing or not executable", file=sys.stderr)
            return 1
        if not os.path.isfile(str(model.get("maya_config", ""))):
            print("refusing: maya config file is missing", file=sys.stderr)
            return 1
        if not os.path.isdir(workdir):
            print("refusing: maya workdir is missing", file=sys.stderr)
            return 1
        if not isinstance(extra_env, dict):
            print("refusing: maya_env must be an object", file=sys.stderr)
            return 1
        env = os.environ.copy()
        for key, value in extra_env.items():
            if not isinstance(key, str) or not isinstance(value, str) or not value:
                print("refusing: maya_env keys and values must be non-empty strings", file=sys.stderr)
                return 1
            if key == "PATH_EXTRA":
                if not value.startswith("/"):
                    print("refusing: maya_env PATH_EXTRA must be absolute", file=sys.stderr)
                    return 1
                env["PATH"] = value + os.pathsep + env.get("PATH", "")
            else:
                if not all(os.path.isabs(p) for p in value.split(":")):
                    print(f"refusing: maya_env {key} must be absolute path(s)", file=sys.stderr)
                    return 1
                env[key] = value
        os.chdir(workdir)
        os.execve(script, [script], env)
        return 0
    if model.get("engine") == "strata":
        exe = registry.get("strata_bin", str(Path.home() / ".local/bin/strata"))
        argv = [
            exe,
            "serve",
            "--profile", model["strata_profile"],
            "--host", "127.0.0.1",
            "--port", str(port),
        ] + list(model.get("args", []))
        os.execv(exe, argv)
    if model.get("start_script"):
        # Generic script-driven engines (xolotl, polystrata, …): the engine's
        # OWN generated run script + config drive everything, exactly like the
        # maya branch. Fail closed on every input; no engine flags from us.
        script = model["start_script"]
        workdir = model.get("workdir")
        engine_config = model.get("engine_config")
        extra_env = model.get("engine_env") or {}
        for label, value in (("start_script", script), ("workdir", workdir)):
            if not isinstance(value, str) or not value or not os.path.isabs(value):
                print(f"refusing: {label} must be an absolute path", file=sys.stderr)
                return 1
        if not os.path.isfile(script) or not os.access(script, os.X_OK):
            print("refusing: engine start script is missing or not executable", file=sys.stderr)
            return 1
        if engine_config is not None and (
                not isinstance(engine_config, str)
                or not engine_config
                or not os.path.isabs(engine_config)
                or not os.path.isfile(engine_config)):
            print("refusing: engine_config must be an absolute path to an existing file", file=sys.stderr)
            return 1
        if not os.path.isdir(workdir):
            print("refusing: engine workdir is missing", file=sys.stderr)
            return 1
        if not isinstance(extra_env, dict):
            print("refusing: engine_env must be an object", file=sys.stderr)
            return 1
        env = os.environ.copy()
        for key, value in extra_env.items():
            if not isinstance(key, str) or not isinstance(value, str) or not value:
                print("refusing: engine_env keys and values must be non-empty strings", file=sys.stderr)
                return 1
            if key == "PATH_EXTRA":
                if not value.startswith("/"):
                    print("refusing: engine_env PATH_EXTRA must be absolute", file=sys.stderr)
                    return 1
                env["PATH"] = value + os.pathsep + env.get("PATH", "")
            else:
                if not all(os.path.isabs(p) for p in value.split(":")):
                    print(f"refusing: engine_env {key} must be absolute path(s)", file=sys.stderr)
                    return 1
                env[key] = value
        os.chdir(workdir)
        os.execve(script, [script], env)
        return 0
    if model.get("engine") != "llama.cpp":
        print(f"engine {model.get('engine')} is not served by this helper", file=sys.stderr)
        return 2
    exe = registry.get("llama_server", str(Path.home() / ".unsloth/llama.cpp/build/bin/llama-server"))
    argv = [
        exe,
        "-m", model["gguf"],
        "-a", model.get("alias", model_id),
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    key_file = registry.get("api_key_file")
    if key_file:
        # Without this, any local process can call the model port directly and
        # skip the gateway's keys, model allowlist and usage records.
        argv += ["--api-key-file", key_file]
    args, why = llama_policy_args(model)
    if args is None:
        # P2 denylist (V3-01): fail closed before any launch is attempted.
        print(f"refusing: {why}", file=sys.stderr)
        return 1
    argv += apply_ngl_override(model_id, args)
    os.execv(exe, argv)


if __name__ == "__main__":
    raise SystemExit(main())

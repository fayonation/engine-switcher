"""Prepare a private single-model llama.cpp registry without starting anything."""
import argparse
import json
import os
from pathlib import Path
import re
import stat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--id", required=True)
    parser.add_argument("--server", required=True, type=Path)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--write", action="store_true", help="create a new registry; default: preview")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", args.id):
        parser.error("use a short lowercase model ID with digits, underscores or hyphens")
    model, server, key = (p.resolve() for p in (args.model, args.server, args.key_file))
    if not server.is_file() or not os.access(server, os.X_OK):
        parser.error("server must be an executable file")
    if not model.is_file() or model.suffix.lower() != ".gguf":
        parser.error("select an existing GGUF file")
    with model.open("rb") as stream:
        if stream.read(4) != b"GGUF":
            parser.error("missing GGUF signature")
    if not key.is_file() or key in (model, server):
        parser.error("provide a dedicated backend key file")
    info = key.stat()
    if (info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077
            or not 1 <= info.st_size <= 4096 or not key.read_bytes().strip()):
        parser.error("use a nonempty private key file owned by you (chmod 600)")
    registry = {"llama_server": str(server), "api_key_file": str(key),
                "models": [{"id": args.id, "engine": "llama.cpp", "enabled": False,
                            "port": 18080, "gguf": str(model), "args": ["-c", "4096"]}]}
    target = Path.home() / ".config/local-models/models.json"
    text = json.dumps(registry, indent=2) + "\n"
    if not args.write:
        print(text, end="")
        return
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        with target.open("x", encoding="utf-8") as output:
            os.fchmod(output.fileno(), 0o600)
            output.write(text)
    except FileExistsError:
        parser.error("registry already exists; preview and merge manually")
    print("Created disabled entry. Configure gateway authentication and memory limits before enabling.")


if __name__ == "__main__":
    main()

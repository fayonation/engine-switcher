#!/usr/bin/env python3
"""Weight-free service preflight: refuse a missing NVIDIA GPU backend."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys


def main():
    try:
        registry = json.loads(Path(os.environ.get(
            "LOCAL_MODELS_JSON",
            Path.home() / ".config/local-models/models.json")).read_text())
        binary = registry["llama_server"]
        result = subprocess.run(
            [binary, "--list-devices"], capture_output=True, text=True,
            timeout=20, check=False)
        output = result.stdout + result.stderr
        if result.returncode or not re.search(
                r"^\s*(?:CUDA|Vulkan)\d+:.*NVIDIA", output, re.MULTILINE):
            print("GPU preflight FAILED: no usable NVIDIA backend; refusing "
                  "silent CPU fallback.", file=sys.stderr)
            print(output[-2000:], file=sys.stderr)
            return 1
        print("GPU preflight passed: NVIDIA backend enumerated (no weights loaded).")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        print(f"GPU preflight FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Run repeated teamflow batches for a wall-clock window.

Example: run five-task batches for 2 hours with a 10 s gap:
    python3 campaign.py --minutes 120 --gap 10
Logs: ~/.local/state/adaptive/teamflow/campaign-<timestamp>/
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import runner

ROOT = Path(__file__).resolve().parent
STATE = Path.home() / ".local/state/adaptive/teamflow"
TASKS = sorted(path.name for path in (ROOT / "tasks").iterdir() if path.is_dir())


def main() -> int:
    minutes = 120.0
    gap = 10.0
    batch_size = 5
    min_available = 12000
    max_opencode = 12000
    args = sys.argv[1:]
    for index, arg in enumerate(args):
        if arg == "--minutes" and index + 1 < len(args):
            minutes = float(args[index + 1])
        elif arg == "--gap" and index + 1 < len(args):
            gap = float(args[index + 1])
        elif arg == "--batch-size" and index + 1 < len(args):
            batch_size = int(args[index + 1])
        elif arg == "--min-available-mb" and index + 1 < len(args):
            min_available = int(args[index + 1])
        elif arg == "--max-opencode-mb" and index + 1 < len(args):
            max_opencode = int(args[index + 1])
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = STATE / f"campaign-{stamp}"
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / "campaign.log"
    summary = {"started": stamp, "minutes": minutes, "gap_s": gap,
               "batch_size": batch_size, "min_available_mb": min_available,
               "max_opencode_mb": max_opencode, "rounds": [],
               "stopped_reason": None}
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        available = runner.memory_mib()
        opencode = runner.opencode_mib()
        if available < min_available:
            summary["stopped_reason"] = f"low_ram:{available}"
            break
        if opencode > max_opencode:
            summary["stopped_reason"] = f"opencode_rss:{opencode}"
            break
        batch = TASKS[:batch_size]
        started = time.time()
        result = subprocess.run(
            [sys.executable, str(ROOT / "batch.py"), *batch],
            capture_output=True, text=True)
        elapsed = round(time.time() - started, 2)
        after_available = runner.memory_mib()
        after_opencode = runner.opencode_mib()
        record = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  "tasks": batch, "rc": result.returncode, "wall_s": elapsed,
                  "ram_before_mib": available, "ram_after_mib": after_available,
                  "opencode_before_mib": opencode,
                  "opencode_after_mib": after_opencode,
                  "stdout": result.stdout[-4000:], "stderr": result.stderr[-2000:]}
        summary["rounds"].append(record)
        with log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        print(json.dumps({"round": len(summary["rounds"]), "rc": result.returncode,
                          "wall_s": elapsed, "ram_after_mib": after_available,
                          "opencode_after_mib": after_opencode}, indent=2))
        if result.returncode != 0:
            summary["stopped_reason"] = f"batch_rc:{result.returncode}"
            break
        if after_available < min_available:
            summary["stopped_reason"] = f"low_ram_after:{after_available}"
            break
        if after_opencode > max_opencode:
            summary["stopped_reason"] = f"opencode_rss_after:{after_opencode}"
            break
        if time.time() + gap >= deadline:
            break
        time.sleep(gap)
    (outdir / "campaign-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"outdir": str(outdir), "rounds": len(summary["rounds"]),
                      "stopped_reason": summary["stopped_reason"]}, indent=2))
    return 0 if summary["stopped_reason"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())

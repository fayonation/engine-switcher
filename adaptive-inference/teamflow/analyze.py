#!/usr/bin/env python3
"""Summarize teamflow runs: pass rate, worker tool success, retries, phase cost."""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS = Path.home() / ".local/state/adaptive/teamflow/runs"


def summarize(run: Path) -> dict:
    events = run / "events.jsonl"
    loads = []
    calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    retries = 0
    no_tool = 0
    skipped = 0
    for line in events.read_text().splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if event.get("event") == "load_phase":
            loads.append((event.get("phase"), event.get("wall_s")))
        elif event.get("event") == "model_call":
            calls += 1
            usage = event.get("usage") or {}
            prompt_tokens += usage.get("prompt_tokens") or 0
            completion_tokens += usage.get("completion_tokens") or 0
        elif event.get("event") == "retry_invalid_tool":
            retries += 1
        elif event.get("event") == "review_skipped":
            skipped += 1
        elif event.get("event") == "worker_done":
            if (event.get("final") or {}).get("kind") == "no_tool":
                no_tool += 1
    summary = json.loads((run / "batch-summary.json").read_text()) if (
        (run / "batch-summary.json").exists()) else {}
    tasks = summary.get("tasks") or {}
    return {
        "run": run.name,
        "tasks": len(tasks),
        "passed": sum(1 for data in tasks.values()
                      if (data.get("final") or {}).get("rc") == 0),
        "workers": sum(len(data.get("workers") or {}) for data in tasks.values()),
        "no_tool_workers": no_tool,
        "retries": retries,
        "review_skipped": skipped,
        "loads": loads,
        "load_s": round(sum(value or 0 for _, value in loads), 2),
        "calls": calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "task_rc": {tid: (data.get("final") or {}).get("rc") for tid, data in tasks.items()},
    }


def main(args: list[str]) -> int:
    runs = [Path(arg) for arg in args] if args else sorted(
        [path for path in RUNS.iterdir() if path.is_dir()], reverse=True)[:8]
    rows = []
    for run in runs:
        if not (run / "events.jsonl").exists():
            continue
        try:
            rows.append(summarize(run))
        except Exception as exc:
            print(f"skip {run}: {exc}")
    print("| run | tasks | passed | workers | no_tool | retries | loads (s) | calls | prompt tok | completion tok |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(f"| {row['run']} | {row['tasks']} | {row['passed']} | {row['workers']} | "
              f"{row['no_tool_workers']} | {row['retries']} | {row['load_s']} | "
              f"{row['calls']} | {row['prompt_tokens']} | {row['completion_tokens']} |")
    print()
    for row in rows:
        print(row["run"], "loads", row["loads"], "rc", row["task_rc"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

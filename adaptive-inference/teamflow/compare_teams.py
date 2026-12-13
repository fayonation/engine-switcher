#!/usr/bin/env python3
"""Run the same task batches under two teams and compare quality/speed.

Usage:
  compare_teams.py --teams development development-fast --reps 3
  compare_teams.py --teams development development-fast --reps 2 --review-all
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = Path.home() / ".local/state/adaptive/teamflow"
TEAMS = Path.home() / ".config/local-models/teams.json"


def metrics(outdir: Path, wall_s: float) -> dict:
    summary = json.loads((outdir / "batch-summary.json").read_text())
    events = [json.loads(line) for line in (outdir / "events.jsonl").read_text().splitlines()
              if line.strip()]
    tasks = summary.get("tasks") or {}
    retries = sum(1 for e in events if e.get("event") == "retry_invalid_tool")
    calls = 0
    prompt = completion = 0
    no_tool = 0
    loads = 0.0
    review_skipped = 0
    for e in events:
        if e.get("event") == "model_call":
            calls += 1
            usage = e.get("usage") or {}
            prompt += usage.get("prompt_tokens") or 0
            completion += usage.get("completion_tokens") or 0
        elif e.get("event") == "worker_done":
            if (e.get("final") or {}).get("kind") == "no_tool":
                no_tool += 1
        elif e.get("event") == "load_phase":
            loads += e.get("wall_s") or 0
        elif e.get("event") == "review_skipped":
            review_skipped += 1
    final_pass = sum(1 for t in tasks.values() if (t.get("final") or {}).get("rc") == 0)
    first_pass = sum(1 for t in tasks.values() if (t.get("after_workers") or {}).get("rc") == 0)
    reviewed = sum(1 for t in tasks.values() if not (t.get("review") or {}).get("skipped"))
    return {
        "outdir": str(outdir),
        "wall_s": round(wall_s, 2),
        "tasks": len(tasks),
        "final_pass": final_pass,
        "first_pass": first_pass,
        "workers": sum(len(t.get("workers") or {}) for t in tasks.values()),
        "retries": retries,
        "no_tool": no_tool,
        "reviewed": reviewed,
        "review_skipped": review_skipped,
        "calls": calls,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "load_s": round(loads, 2),
    }


def gateway_id(model_id: str) -> str:
    """The alias the gateway serves for a registry row (served_id/alias)."""
    try:
        registry = json.loads(
            (Path.home() / ".config/local-models/models.json").read_text())
        for row in registry.get("models") or []:
            if isinstance(row, dict) and row.get("id") == model_id:
                return str(row.get("served_id") or row.get("alias") or model_id)
    except (OSError, ValueError, TypeError):
        pass
    return model_id


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teams", nargs="+", default=["development", "development-fast"])
    ap.add_argument("--tasks", nargs="+", default=["task1", "task2", "task3", "task4", "task5"])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--review-all", action="store_true")
    args = ap.parse_args()

    doc = json.loads(TEAMS.read_text())
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out = STATE / "comparisons" / stamp
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(1, args.reps + 1):
        for team in args.teams:
            team_doc = doc["teams"].get(team)
            if not team_doc:
                raise SystemExit(f"unknown team {team}")
            env = os.environ.copy()
            env["TEAMFLOW_TEAM"] = team
            env["TEAMFLOW_TEAM_MODE"] = (
                "co-resident" if team_doc.get("mode") == "co-resident"
                else "phase")
            env["TEAMFLOW_BRAIN_MODEL"] = "local-llama/" + gateway_id(
                team_doc["brain"])
            cmd = [sys.executable, str(ROOT / "batch.py"), *args.tasks]
            if args.review_all:
                cmd.append("--review-all")
            started = time.time()
            result = subprocess.run(cmd, env=env, capture_output=True, text=True)
            wall = time.time() - started
            if result.returncode != 0:
                # A failed task is a quality result, not a harness crash:
                # batch.py still prints its summary JSON. Record it and go on.
                print(f"warning: {team} rep {rep} finished rc={result.returncode}; "
                      "recording the partial result", file=sys.stderr)
            try:
                run = json.loads(result.stdout)
            except ValueError:
                print(result.stdout[-2000:], file=sys.stderr)
                print(result.stderr[-2000:], file=sys.stderr)
                raise SystemExit(f"{team} rep {rep}: no JSON outdir\n{result.stdout[-1000:]}")
            m = metrics(Path(run["outdir"]), wall)
            m.update({"team": team, "rep": rep, "brain": team_doc["brain"],
                      "review_all": args.review_all})
            rows.append(m)
            print(json.dumps({k: m[k] for k in ("team", "rep", "wall_s", "final_pass",
                                                "first_pass", "retries", "reviewed")}))
    (out / "comparison.json").write_text(json.dumps(rows, indent=1))
    print("\n| team | rep | wall s | final | first-pass | workers | retries | reviewed | calls | prompt tok | completion tok |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in rows:
        print(f"| {m['team']} | {m['rep']} | {m['wall_s']} | {m['final_pass']}/{m['tasks']} | "
              f"{m['first_pass']}/{m['tasks']} | {m['workers']} | {m['retries']} | "
              f"{m['reviewed']} | {m['calls']} | {m['prompt_tokens']} | {m['completion_tokens']} |")
    print(f"\nJSON: {out / 'comparison.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

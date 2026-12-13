#!/usr/bin/env python3
"""Batch the team phases across several tasks: one brain load, one pool load,
one brain reload, instead of reloading per task."""
from __future__ import annotations

import concurrent.futures
import json
import shutil
import sys
import time
from pathlib import Path

import runner


def prepare(task_id: str, outdir: Path) -> dict:
    source = runner.TASKS / task_id
    if not source.is_dir():
        raise SystemExit(f"unknown task {task_id}")
    task_dir = outdir / "tasks" / task_id
    repo = task_dir / "repo"
    baseline = task_dir / "baseline"
    shutil.copytree(source, repo)
    shutil.copytree(source, baseline)
    meta = json.loads((source / "task.json").read_text())
    task_text = (source / "TASK.md").read_text()
    rc, output = runner.run_tests(repo)
    runner.log_event(outdir / "events.jsonl",
                     {"event": "baseline_tests", "task": task_id, "rc": rc,
                      "output": output})
    return {"id": task_id, "repo": repo, "baseline": baseline,
            "meta": meta, "task_text": task_text,
            "baseline_rc": rc, "baseline_output": output}


def plan(task: dict, log: Path) -> dict:
    prompt = ("You are the lead. Read the task and the failing tests, then give a "
              "short 3-worker plan: which file each worker owns, the acceptance "
              "test, and one risk. No tools now.\n\n" + task["task_text"] +
              "\n\nTEST OUTPUT:\n" + task["baseline_output"][-3000:])
    response = runner.call_model(runner.BRAIN_MODEL, [
        {"role": "system", "content": "You are a concise lead engineer."},
        {"role": "user", "content": prompt}], max_tokens=2500)
    content = runner.content_of(response)
    runner.log_event(log, {"event": "plan", "task": task["id"],
                           "wall_s": response.get("_wall_s"),
                           "usage": runner.usage_of(response),
                           "content": content[:2000]})
    return {"wall_s": response.get("_wall_s"),
            "usage": runner.usage_of(response), "content": content}


def workers(task: dict, log: Path) -> dict:
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {}
        for name, path in task["meta"]["workers"].items():
            prompt = (task["task_text"] + "\n\nYou own " + path + ". " +
                      task["meta"]["worker_tasks"][name] +
                      "\nUse tools; run tests; finish when your test passes.")
            role = f"{task['id']}/{name}"
            futures[executor.submit(runner.tool_loop, role, task["repo"],
                                    {path}, prompt, log, runner.POOL_MODEL,
                                    7, 900, 0.6)] = name
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"role": name, "error": repr(exc)}
            results[name] = result
            runner.log_event(log, {"event": "worker_done", "task": task["id"],
                                   "worker": name, **result})
    return results


def review(task: dict, log: Path) -> dict:
    code, output = runner.run_tests(task["repo"])
    prompt = (task["task_text"] + "\n\nThe workers edited their files. Current tests:\n"
              + output[-5000:] + "\n\nDiff:\n" +
              runner.diff(task["repo"], task["baseline"]) +
              "\n\nFix any remaining failures. You may edit any file. Use tools; "
              "run tests before finishing.")
    result = runner.tool_loop(f"{task['id']}/review", task["repo"],
                              set(task["meta"]["workers"].values()), prompt, log,
                              runner.BRAIN_MODEL, 7, 2200, 0.0)
    code, output = runner.run_tests(task["repo"])
    final = {"rc": code, "output": output[-5000:],
             "diff": runner.diff(task["repo"], task["baseline"])}
    runner.log_event(log, {"event": "final_tests", "task": task["id"],
                           "rc": code, "output": output})
    (task["repo"].parent / "final.diff").write_text(final["diff"])
    return {"review": result, "final": final}


def main(task_ids: list[str], review_all: bool = False) -> int:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = runner.RUNS / f"{stamp}-batch-{'-'.join(task_ids)}"
    outdir.mkdir(parents=True, exist_ok=True)
    log = outdir / "events.jsonl"
    tasks = [prepare(task_id, outdir) for task_id in task_ids]
    summary = {"tasks": {t["id"]: {"baseline_rc": t["baseline_rc"]} for t in tasks}}

    if runner.TEAM_MODE == "co-resident":
        runner.load_team(log)
    else:
        runner.load_phase("brain", log)
    for task in tasks:
        summary["tasks"][task["id"]]["plan"] = plan(task, log)

    if runner.TEAM_MODE != "co-resident":
        runner.load_phase("pool", log)
    for task in tasks:
        summary["tasks"][task["id"]]["workers"] = workers(task, log)
        code, output = runner.run_tests(task["repo"])
        summary["tasks"][task["id"]]["after_workers"] = {"rc": code,
                                                        "output": output[-3000:]}

    failed = [task for task in tasks
              if summary["tasks"][task["id"]]["after_workers"]["rc"] != 0]
    if failed or review_all:
        if runner.TEAM_MODE != "co-resident":
            runner.load_phase("brain", log)
        for task in tasks:
            if task in failed or review_all:
                summary["tasks"][task["id"]].update(review(task, log))
            else:
                code, output = runner.run_tests(task["repo"])
                final = {"rc": code, "output": output[-5000:],
                         "diff": runner.diff(task["repo"], task["baseline"])}
                summary["tasks"][task["id"]]["review"] = {"skipped": "tests_pass"}
                summary["tasks"][task["id"]]["final"] = final
                (task["repo"].parent / "final.diff").write_text(final["diff"])
    else:
        runner.log_event(log, {"event": "review_skipped", "reason": "all_tests_pass"})
        for task in tasks:
            code, output = runner.run_tests(task["repo"])
            final = {"rc": code, "output": output[-5000:],
                     "diff": runner.diff(task["repo"], task["baseline"])}
            summary["tasks"][task["id"]]["review"] = {"skipped": "tests_pass"}
            summary["tasks"][task["id"]]["final"] = final
            (task["repo"].parent / "final.diff").write_text(final["diff"])

    (outdir / "batch-summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({
        "outdir": str(outdir),
        "tasks": {tid: data["final"]["rc"] for tid, data in summary["tasks"].items()},
        "workers": {tid: {name: r.get("final", {}).get("kind")
                          for name, r in data.get("workers", {}).items()}
                    for tid, data in summary["tasks"].items()},
    }, indent=2))
    return 0 if all(data["final"]["rc"] == 0 for data in summary["tasks"].values()) else 1


if __name__ == "__main__":
    args = sys.argv[1:] or ["task1", "task2", "task3"]
    review_all = "--review-all" in args
    task_ids = [arg for arg in args if arg != "--review-all"]
    raise SystemExit(main(task_ids, review_all=review_all))

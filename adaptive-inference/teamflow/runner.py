#!/usr/bin/env python3
"""Teamflow: run a bounded coding task through the local team phases.

Phases: brain plan -> pool workers -> brain review.
Every model call, tool call, token count and test result is logged as JSONL.
The models use a tiny JSON tool protocol; the harness executes only
read_file/write_file/run_tests/list_files/finish inside the task repo.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
ROOT = Path(__file__).resolve().parent
TASKS = ROOT / "tasks"
RUNS = HOME / ".local/state/adaptive/teamflow/runs"
GATE = "http://127.0.0.1:18081"
LOCAL_MODEL = str(HOME / ".local/bin/local-model")
APP_KEY = (HOME / ".local/share/bifrost-local/app-keys/"
           "opencode-local-llama.key").read_text().strip()
BRAIN_MODEL = os.environ.get("TEAMFLOW_BRAIN_MODEL",
                             "local-llama/glm-4.7-flash")
TEAM = os.environ.get("TEAMFLOW_TEAM", "independent-engineering")
TEAMS_FILE = HOME / ".config/local-models/teams.json"
PORTS_DIR = HOME / ".local/state/local-model/ports"


def team_document() -> dict:
    try:
        data = json.loads(TEAMS_FILE.read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def team_mode() -> str:
    env = os.environ.get("TEAMFLOW_TEAM_MODE")
    if env:
        return env
    team = (team_document().get("teams") or {}).get(TEAM) or {}
    return "co-resident" if team.get("mode") == "co-resident" else "phase"


def team_pool_model() -> str:
    """Gateway id of the team's pool: secondary provider when it is added
    beside the brain, primary name for the old phase-loaded pool."""
    env = os.environ.get("TEAMFLOW_POOL_MODEL")
    if env:
        return env
    document = team_document()
    team = (document.get("teams") or {}).get(TEAM) or {}
    pool_id = team.get("pool")
    pool = (document.get("pools") or {}).get(pool_id) or {}
    model = pool.get("model")
    if not isinstance(model, str) or not model:
        return "local-llama/inkling-2-mini-unbound-v3-fast-pi-final-q3mix"
    try:
        port = int(json.loads((PORTS_DIR / f"{model}.json").read_text())["port"])
        return f"local-llama-{port}/{model}"
    except (OSError, ValueError, KeyError, TypeError):
        return f"local-llama/{model}"


POOL_MODEL = team_pool_model()
TEAM_MODE = team_mode()
MIN_AVAILABLE_MB = int(os.environ.get("TEAMFLOW_MIN_AVAILABLE_MB", "12000"))
LOAD_WAIT_S = int(os.environ.get("TEAMFLOW_LOAD_WAIT_S", "300"))
LOAD_POLL_S = float(os.environ.get("TEAMFLOW_LOAD_POLL_S", "5"))
CAPACITY_TIMEOUT_S = float(os.environ.get("TEAMFLOW_CAPACITY_TIMEOUT_S", "20"))
OPCODE_SERVICE = "opencode-server.service"
MAX_STEPS = 7

# A "not now" answer from local-model: the CPU/GPU is occupied but nothing
# failed. These are waited out (bounded), never retried blindly.
DEFERRED_MARKERS = (
    "another local-model command is in progress",
    "Load deferred:",
    "Switch deferred:",
    "GPU busy:",
    "Cannot reserve the switch window",
    "waiting for inference",
    "Admission changed",
)


def memory_mib() -> int:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except (OSError, ValueError):
        pass
    return 0


def opencode_mib() -> int:
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", OPCODE_SERVICE, "-p", "MemoryCurrent"],
            capture_output=True, text=True, timeout=5)
        value = result.stdout.strip().split("=", 1)[1]
        return int(value) // (1024 * 1024) if value.isdigit() else 0
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return 0


def deferred_output(text: str) -> bool:
    """True when local-model said "not now" instead of failing."""
    if not isinstance(text, str):
        return False
    # A partial failure may quote a previous busy message. Only retry
    # the controller's top-level refusal, never an embedded diagnostic.
    lowered = text.strip().lower()
    return any(lowered.startswith(marker.lower()) for marker in DEFERRED_MARKERS)


def capacity_snapshot() -> dict:
    """Read-only capacity decision from local-model; {} when unavailable."""
    try:
        result = subprocess.run(
            [LOCAL_MODEL, "capacity", "--json"],
            capture_output=True, text=True, timeout=CAPACITY_TIMEOUT_S)
        data = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def capacity_mib(snapshot: dict | None = None) -> tuple[int | None, str]:
    """Reservation-aware RAM headroom, falling back to raw meminfo.

    ``effective_available_mib`` already subtracts the owner's active
    reservations, so this precheck agrees with the load local-model will make
    under its own lock. The precheck stays advisory: local-model re-checks.
    """
    if snapshot is None:
        snapshot = capacity_snapshot()
    value = snapshot.get("effective_available_mib")
    if isinstance(value, int) and not isinstance(value, bool):
        return value, "capacity"
    fallback = memory_mib()
    return (fallback or None), ("capacity-unavailable" if fallback else "unknown")


def resident_ids(snapshot: dict | None = None) -> list[str]:
    """Models resident before a load, for an accurate partial-state report."""
    if snapshot is None:
        snapshot = capacity_snapshot()
    rows = snapshot.get("residents")
    if not isinstance(rows, list):
        return []
    return [str(row["id"]) for row in rows
            if isinstance(row, dict) and row.get("id")]


def partial_failure(message: str, residents: list[str]) -> str:
    """Name the team's partial state instead of a bare load error."""
    prior = ", ".join(residents) or "none"
    return (f"{message}. Team state is partial; previous residents: {prior}. "
            "Inspect with `local-model team status` before retrying.")


def load_command(argv: list[str], log: Path, label: str, available: int | None,
                 source: str, residents: list[str]) -> dict:
    """Run one gated load, waiting out a bounded not-started deferral.

    A deferral is the only retry reason. Any other non-zero result is final,
    and a deferral that outlives LOAD_WAIT_S raises instead of spinning.
    """
    started = time.time()
    deadline = started + max(0, LOAD_WAIT_S)
    waits = 0
    while True:
        result = subprocess.run(argv, capture_output=True, text=True,
                                timeout=300)
        merged = (result.stdout + result.stderr).strip()
        if result.returncode == 0 or not deferred_output(merged):
            break
        if time.time() >= deadline:
            break
        waits += 1
        log_event(log, {"event": "load_deferred", "label": label,
                        "wait": waits, "output": merged[-600:]})
        time.sleep(LOAD_POLL_S)
    return {"rc": result.returncode, "output": merged, "waits": waits,
            "wall_s": round(time.time() - started, 2),
            "available_mib": available, "available_source": source,
            "residents_before": residents}

SYSTEM = """You are a bounded Python engineer in a small repository.
Use tools by returning exactly one tool call, nothing else after it.

For a file write, use a fenced block whose info line is `write <path>`:

```write mathops/add.py
<the complete file content here>
```

For read/list/tests/finish, use one fenced JSON block:

```json
{"tool":"read_file","args":{"path":"mathops/add.py"}}
```

Tools:
- read_file {path}
- write_file {path, content}  (the write-block form is preferred)
- run_tests {}
- list_files {}
- finish {summary}

Rules: edit only allowed files; do not invent files; run tests before finishing;
if a tool fails, read the error and adapt. Keep the response small. Do not use
native `<|...|>` tool tokens; use only the fenced forms above."""


def log_event(path: Path, event: dict) -> None:
    event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with path.open("a") as handle:
        handle.write(json.dumps(event, ensure_ascii=False) + "\n")


def call_model(model: str, messages: list[dict], max_tokens: int = 1200,
               temperature: float = 0.0, timeout: int = 180) -> dict:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens,
            "temperature": temperature, "stream": False}
    request = urllib.request.Request(
        GATE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + APP_KEY}, method="POST")
    started = time.time()
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    data["_wall_s"] = round(time.time() - started, 2)
    return data


def content_of(response: dict) -> str:
    try:
        return response["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return ""


def usage_of(response: dict) -> dict:
    usage = response.get("usage") or {}
    return {"prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens")}


def load_phase(phase: str, log: Path) -> dict:
    snapshot = capacity_snapshot()
    available, source = capacity_mib(snapshot)
    residents = resident_ids(snapshot)
    opencode = opencode_mib()
    log_event(log, {"event": "memory", "where": f"before_{phase}",
                    "available_mib": available, "available_source": source,
                    "residents_before": residents,
                    "opencode_mib": opencode,
                    "min_available_mib": MIN_AVAILABLE_MB})
    if available and available < MIN_AVAILABLE_MB:
        raise RuntimeError(
            f"refusing {phase} load: only {available} MiB RAM available "
            f"({source}); reserve is {MIN_AVAILABLE_MB} MiB")
    outcome = load_command(
        [LOCAL_MODEL, "team", "load", TEAM, "--phase", phase, "--yes"],
        log, f"phase:{phase}", available, source, residents)
    event = {"event": "load_phase", "phase": phase, "team": TEAM,
             "wall_s": outcome["wall_s"],
             "rc": outcome["rc"],
             "available_mib": available,
             "available_source": source,
             "residents_before": residents,
             "opencode_mib": opencode,
             "lock_waits": outcome["waits"],
             "output": outcome["output"][-1200:]}
    log_event(log, event)
    if outcome["rc"] != 0:
        raise RuntimeError(partial_failure(
            f"phase load failed: {outcome['output'][-600:]}", residents))
    return event


def load_team(log: Path) -> dict:
    """Load a co-resident team in one batch and verify every member."""
    snapshot = capacity_snapshot()
    available, source = capacity_mib(snapshot)
    residents = resident_ids(snapshot)
    opencode = opencode_mib()
    log_event(log, {"event": "memory", "where": "before_team",
                    "available_mib": available, "available_source": source,
                    "residents_before": residents,
                    "opencode_mib": opencode,
                    "min_available_mib": MIN_AVAILABLE_MB})
    if available and available < MIN_AVAILABLE_MB:
        raise RuntimeError(
            f"refusing team load: only {available} MiB RAM available "
            f"({source}); reserve is {MIN_AVAILABLE_MB} MiB")
    outcome = load_command(
        [LOCAL_MODEL, "team", "up", TEAM, "--yes"],
        log, "team:up", available, source, residents)
    event = {"event": "load_team", "team": TEAM, "mode": "co-resident",
             "wall_s": outcome["wall_s"],
             "rc": outcome["rc"],
             "available_mib": available,
             "available_source": source,
             "residents_before": residents,
             "opencode_mib": opencode,
             "lock_waits": outcome["waits"],
             "output": outcome["output"][-1200:]}
    log_event(log, event)
    if outcome["rc"] != 0:
        raise RuntimeError(partial_failure(
            f"team load failed: {outcome['output'][-600:]}", residents))
    # `add` may have assigned a new secondary port; recompute the gateway id
    # before the workers are scheduled.
    global POOL_MODEL
    POOL_MODEL = team_pool_model()
    event["pool_model"] = POOL_MODEL
    log_event(log, {"event": "pool_model", "model": POOL_MODEL})
    return event


def run_tests(repo: Path) -> tuple[int, str]:
    result = subprocess.run(
        [sys.executable, "-m", "unittest", "-v"],
        cwd=repo, capture_output=True, text=True, timeout=60)
    return result.returncode, (result.stdout + result.stderr)[-8000:]


def safe_path(repo: Path, value: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("path is required")
    candidate = (repo / value).resolve()
    if repo.resolve() not in candidate.parents and candidate != repo.resolve():
        raise ValueError("path escapes the repository")
    return candidate


def execute_tool(repo: Path, allowed: set[str], name: str,
                 args: dict) -> tuple[str, bool]:
    if name == "finish":
        return ("finished: " + str(args.get("summary", ""))[:500], True)
    if name == "list_files":
        files = []
        for path in sorted(repo.rglob("*")):
            if path.is_file() and ".git" not in path.parts:
                files.append(str(path.relative_to(repo)))
        return ("\n".join(files[:80]), False)
    if name == "run_tests":
        code, output = run_tests(repo)
        return (f"exit {code}\n{output}", False)
    if name == "read_file":
        path = safe_path(repo, args.get("path"))
        try:
            text = path.read_text()
        except OSError as exc:
            return (f"read failed: {exc}", False)
        return (text[:24000], False)
    if name == "write_file":
        path = safe_path(repo, args.get("path"))
        rel = str(path.relative_to(repo))
        if rel not in allowed:
            return (f"write refused: {rel} is not in allowed {sorted(allowed)}", False)
        text = args.get("content")
        if not isinstance(text, str):
            return ("write failed: content must be a string", False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return (f"wrote {rel} ({len(text)} chars)", False)
    return (f"unknown tool {name!r}", False)


def repair_json(text: str) -> str:
    """Escape raw newlines inside JSON strings (the common model mistake)."""
    out = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                out.append(char)
                escaped = False
            elif char == "\\":
                out.append(char)
                escaped = True
            elif char == '"':
                out.append(char)
                in_string = False
            elif char == "\n":
                out.append("\\n")
            elif char == "\r":
                out.append("\\r")
            else:
                out.append(char)
        else:
            if char == '"':
                in_string = True
            out.append(char)
    return "".join(out)


def normalize_tool(value) -> dict | None:
    if not isinstance(value, dict):
        return None
    if isinstance(value.get("tool"), str):
        return value
    if isinstance(value.get("name"), str):
        args = value.get("args")
        return {"tool": value["name"], "args": args if isinstance(args, dict) else {}}
    return None


TOOL_ALIASES = {"read": "read_file", "readfile": "read_file",
                "write": "write_file", "writefile": "write_file",
                "tests": "run_tests", "runtests": "run_tests",
                "ls": "list_files", "list": "list_files",
                "done": "finish", "finish": "finish"}


def extract_xml_tool_call(text: str) -> dict | None:
    """Parse Qwen/Liquid's native <tool_call><function=...> form.

    The worker system prompt prefers fenced JSON, but small pools emit the
    model's native template. Accept one call at a time; the loop feeds the
    result back and the model can continue."""
    match = re.search(
        r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>",
        text, re.S)
    if not match:
        return None
    name = match.group(1).strip()
    name = TOOL_ALIASES.get(name.lower(), name)
    args = {}
    for key, raw in re.findall(
            r"<parameter=([^>\s]+)>(.*?)</parameter>", match.group(2), re.S):
        value = raw
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[key.strip()] = value
    if name == "run_tests" or name == "list_files":
        args = {}
    return {"tool": name, "args": args}


def extract_tool(text: str) -> dict | None:
    xml = extract_xml_tool_call(text)
    if xml:
        return xml
    write = re.search(r"```write\s+([^\n`]+)\n(.*?)```", text, re.S)
    if write:
        return {"tool": "write_file",
                "args": {"path": write.group(1).strip(),
                         "content": write.group(2)}}
    native = re.search(r"<\|content_invoke_tool_json\|>\s*", text)
    if native:
        try:
            value, _ = json.JSONDecoder().raw_decode(text[native.end():])
        except ValueError:
            value = None
        tool = normalize_tool(value)
        if tool:
            return tool
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = blocks + [text.strip()]
    unterminated = re.search(r"```(?:json)?\s*(\{.*\})\s*$", text, re.S)
    if unterminated:
        candidates.append(unterminated.group(1))
    for candidate in reversed(candidates):
        for attempt in (candidate, repair_json(candidate)):
            try:
                value = json.loads(attempt)
            except (ValueError, TypeError):
                continue
            tool = normalize_tool(value)
            if tool:
                return tool
    # Last resort: salvage the common malformed native wrapper
    # <|content_invoke_tool_json|>{"name""""args":{"tool":"read_file",...}}
    name_match = re.search(r'"tool"\s*:\s*"([a-z_]+)"', text)
    if name_match:
        name = name_match.group(1)
        if name in ("run_tests", "list_files"):
            return {"tool": name, "args": {}}
        if name == "read_file":
            path_match = re.search(r'"path"\s*:\s*"([^"]+)"', text)
            if path_match:
                try:
                    path = json.loads('"' + path_match.group(1) + '"')
                except ValueError:
                    path = path_match.group(1)
                return {"tool": "read_file", "args": {"path": path}}
    return None


def tool_loop(role: str, repo: Path, allowed: set[str], task: str,
              out_log: Path, model: str, max_steps: int = MAX_STEPS,
              max_tokens: int = 1200, temperature: float = 0.0) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": task +
         f"\n\nAllowed write files: {sorted(allowed)}\n"
         "Start by reading the relevant file and running the tests. Return one JSON tool block at a time."},
    ]
    transcript = []
    final = None
    for step in range(1, max_steps + 1):
        response = call_model(model, messages, max_tokens=max_tokens,
                              temperature=temperature)
        text = content_of(response)
        tool = extract_tool(text)
        event = {"event": "model_call", "role": role, "step": step,
                 "model": model, "wall_s": response.get("_wall_s"),
                 "usage": usage_of(response), "content": text[:1800],
                 "tool": tool}
        log_event(out_log, event)
        transcript.append(event)
        if not tool:
            if step <= 2:
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content":
                                 "That was not a valid tool call. Use a fenced "
                                 "`write <path>` block for a file write, or one JSON "
                                 "tool block for read/run_tests/finish. Retry now."})
                log_event(out_log, {"event": "retry_invalid_tool", "role": role,
                                    "step": step})
                continue
            final = {"kind": "no_tool", "content": text}
            log_event(out_log, {"event": "stop", "role": role,
                                "reason": "no_tool", "step": step})
            break
        name = tool.get("tool")
        args = tool.get("args") if isinstance(tool.get("args"), dict) else {}
        result, done = execute_tool(repo, allowed, name, args)
        log_event(out_log, {"event": "tool_result", "role": role, "step": step,
                            "tool": name, "args": {k: (v[:200] if isinstance(v, str) else v)
                                                   for k, v in args.items() if k != "content"},
                            "result": result[:1800], "done": done})
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": "TOOL RESULT:\n" + result})
        if done:
            final = {"kind": "finish", "content": result}
            break
    if final is None:
        final = {"kind": "max_steps", "content": ""}
    return {"role": role, "final": final, "steps": len(transcript)}


def diff(repo: Path, baseline: Path) -> str:
    result = subprocess.run(["diff", "-ru", str(baseline), str(repo)],
                            capture_output=True, text=True, timeout=60)
    return (result.stdout + result.stderr)[-12000:]


def run_task(task_id: str, outdir: Path) -> dict:
    source = TASKS / task_id
    if not source.is_dir():
        raise SystemExit(f"unknown task {task_id}")
    repo = outdir / "repo"
    shutil.copytree(source, repo)
    baseline = outdir / "baseline"
    shutil.copytree(source, baseline)
    log = outdir / "events.jsonl"
    task_text = (source / "TASK.md").read_text()
    meta = json.loads((source / "task.json").read_text())
    summary = {"task": task_id, "phases": {}, "workers": {},
               "baseline": None, "final": None}

    code, output = run_tests(repo)
    summary["baseline"] = {"rc": code, "output": output[-4000:]}
    log_event(log, {"event": "baseline_tests", "rc": code, "output": output})

    load_phase("brain", log)
    plan_prompt = ("You are the lead. Read the task and the current test failure, "
                   "then give a short 3-worker plan: which file each worker owns, "
                   "the acceptance test, and one risk. No tools now.\n\n"
                   + task_text + "\n\nTEST OUTPUT:\n" + output[-3000:])
    plan = call_model(BRAIN_MODEL, [
        {"role": "system", "content": "You are a concise lead engineer."},
        {"role": "user", "content": plan_prompt}], max_tokens=2500)
    summary["phases"]["plan"] = {"wall_s": plan.get("_wall_s"),
                                 "usage": usage_of(plan),
                                 "content": content_of(plan)[:2000]}
    log_event(log, {"event": "plan", **summary["phases"]["plan"]})

    load_phase("pool", log)
    worker_files = meta["workers"]
    worker_tasks = meta["worker_tasks"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = {}
        for name, path in worker_files.items():
            prompt = (task_text + "\n\nYou own " + path + ". " + worker_tasks[name] +
                      "\nUse tools; run tests; finish when your test passes.")
            futures[executor.submit(tool_loop, name, repo, {path}, prompt, log,
                                    POOL_MODEL, 7, 900, 0.6)] = name
        for future in concurrent.futures.as_completed(futures):
            name = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"role": name, "error": repr(exc)}
            summary["workers"][name] = result
            log_event(log, {"event": "worker_done", "worker": name, **result})

    load_phase("brain", log)
    code, output = run_tests(repo)
    review_prompt = (task_text + "\n\nThe workers edited their files. Current tests:\n"
                     + output[-5000:] + "\n\nDiff:\n" + diff(repo, baseline) +
                     "\n\nFix any remaining failures. You may edit any file. Use tools; "
                     "run tests before finishing.")
    review = tool_loop("review", repo, set(worker_files.values()), review_prompt,
                       log, BRAIN_MODEL, 7, 2200, 0.0)
    summary["phases"]["review"] = review

    code, output = run_tests(repo)
    summary["final"] = {"rc": code, "output": output[-5000:],
                        "diff": diff(repo, baseline)}
    log_event(log, {"event": "final_tests", "rc": code, "output": output})
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1))
    (outdir / "final.diff").write_text(summary["final"]["diff"])
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", help="task directory name under tasks/")
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    outdir = RUNS / f"{stamp}-{args.task}{('-' + args.label) if args.label else ''}"
    outdir.mkdir(parents=True, exist_ok=True)
    summary = run_task(args.task, outdir)
    print(json.dumps({"outdir": str(outdir), "task": args.task,
                      "final_rc": summary["final"]["rc"],
                      "workers": {k: v.get("final", {}).get("kind")
                                  for k, v in summary["workers"].items()}},
                     indent=2))
    return 0 if summary["final"]["rc"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

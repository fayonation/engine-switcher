#!/usr/bin/env python3
"""Client for the local-admit control API.

Examples:
  local-admit-client capacity
  local-admit-client status
  local-admit-client pause --reason "maintenance"
  local-admit-client resume
  local-admit-client admit --request-id job-1 --model glm-4.7-flash --priority fast
  local-admit-client release --lease-id <id>
  local-admit-client cancel --request-id job-1
  local-admit-client queue

``status`` is the pause/floor admission status (``GET /status``); ``metrics``
keeps the old stream/counter view (``GET /metrics``).  The control token is read
from ~/.local/state/adaptive/admit.token (0600).  The control URL defaults to
http://127.0.0.1:18091 and can be overridden with LOCAL_ADMIT_CONTROL.  No
prompt or token is printed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CONTROL = os.environ.get("LOCAL_ADMIT_CONTROL", "http://127.0.0.1:18091")
DEFAULT_TOKEN = Path.home() / ".local/state/adaptive/admit.token"


def token_value() -> str | None:
    path = Path(os.environ.get("LOCAL_ADMIT_TOKEN", DEFAULT_TOKEN)).expanduser()
    try:
        value = path.read_text().strip()
    except OSError:
        return None
    return value or None


def call(method: str, path: str, body: dict | None = None,
         timeout: float = 10.0) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    headers = {"Content-Type": "application/json"}
    token = token_value()
    if token:
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(DEFAULT_CONTROL + path, data=data,
                                     headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return response.status, json.loads(raw or b"{}")
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            payload = json.loads(raw or b"{}")
        except ValueError:
            payload = {"error": raw.decode("utf-8", "replace")[:400]}
        return exc.code, payload
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, {"error": f"control unreachable: {exc}"}


def emit(status: int, payload: dict, ok_codes=(200,)) -> int:
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if status in ok_codes else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="local-admit-client")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("health")
    sub.add_parser("capacity")
    sub.add_parser("status")
    sub.add_parser("metrics")
    sub.add_parser("queue")
    sub.add_parser("resume")

    pause = sub.add_parser("pause")
    pause.add_argument("--reason", default=None)

    lease = sub.add_parser("lease")
    lease.add_argument("lease_id")

    admit = sub.add_parser("admit")
    admit.add_argument("--request-id", default=None)
    admit.add_argument("--model", required=True)
    admit.add_argument("--priority", default="fast",
                       choices=("lead", "fast", "bulk", "slow"))
    admit.add_argument("--client", default="cli")
    admit.add_argument("--deadline", type=float, default=None)
    admit.add_argument("--context-tokens", type=int, default=None)
    admit.add_argument("--max-tokens", type=int, default=None)

    release = sub.add_parser("release")
    release.add_argument("--lease-id", required=True)
    release.add_argument("--outcome", default="completed")

    cancel = sub.add_parser("cancel")
    group = cancel.add_mutually_exclusive_group(required=True)
    group.add_argument("--lease-id")
    group.add_argument("--request-id")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    command = args.command or "capacity"
    if command in {"health", "capacity", "status", "metrics", "queue", "lease"}:
        if command == "health":
            path = "/health"
        elif command == "capacity":
            path = "/capacity"
        elif command == "status":
            path = "/status"
        elif command == "metrics":
            path = "/metrics"
        elif command == "queue":
            path = "/queue"
        else:
            path = f"/leases/{args.lease_id}"
        status, payload = call("GET", path)
        return emit(status, payload)
    if command == "pause":
        body = {"reason": args.reason} if args.reason is not None else {}
        status, payload = call("POST", "/pause", body)
        return emit(status, payload)
    if command == "resume":
        status, payload = call("POST", "/resume", {})
        return emit(status, payload)
    if command == "admit":
        request_id = args.request_id or f"cli-{int(time.time())}-{os.getpid()}"
        body = {"request_id": request_id, "model": args.model,
                "priority": args.priority, "client": args.client}
        if args.deadline is not None:
            body["deadline_s"] = args.deadline
        if args.context_tokens is not None:
            body["context_tokens"] = args.context_tokens
        if args.max_tokens is not None:
            body["max_tokens"] = args.max_tokens
        status, payload = call("POST", "/admit", body)
        return emit(status, payload, ok_codes=(200, 202))
    if command == "release":
        status, payload = call("POST", "/release",
                               {"lease_id": args.lease_id, "outcome": args.outcome})
        return emit(status, payload)
    if command == "cancel":
        body = {"lease_id": args.lease_id} if args.lease_id else \
            {"request_id": args.request_id}
        status, payload = call("POST", "/cancel", body)
        return emit(status, payload)
    print("unknown command", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

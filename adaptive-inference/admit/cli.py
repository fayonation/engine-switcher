"""Command-line entry point for local-admit (no systemd install in this task)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading

from . import VERSION
from .server import (
    DEFAULT_TOKEN_FILE,
    ConfigError,
    LocalAdmitService,
    ServiceConfig,
    load_control_token,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-admit",
        description="Loopback admission sidecar for the local inference stack.",
    )
    parser.add_argument("--inference-host", default="127.0.0.1")
    parser.add_argument("--inference-port", type=int, default=18090)
    parser.add_argument("--control-host", default="127.0.0.1")
    parser.add_argument("--control-port", type=int, default=18091)
    parser.add_argument("--upstream", default="http://127.0.0.1:18081")

    parser.add_argument("--max-slots", type=int, default=1)
    parser.add_argument("--max-queue", type=int, default=32)
    parser.add_argument("--max-queued-per-client", type=int, default=8)
    parser.add_argument("--slow-active-limit", type=int, default=1)
    parser.add_argument("--aging-rate", type=float, default=2.0)
    parser.add_argument("--lease-grace-s", type=float, default=30.0)
    parser.add_argument("--max-lease-ttl-s", type=float, default=900.0)

    parser.add_argument("--token-file", default=DEFAULT_TOKEN_FILE)
    parser.add_argument(
        "--local-model-cmd",
        default=os.environ.get("LOCAL_ADMIT_LOCAL_MODEL", "local-model"),
    )
    parser.add_argument("--capacity-cache-s", type=float, default=1.0)
    parser.add_argument("--capacity-stale-s", type=float, default=5.0)
    parser.add_argument("--capacity-timeout-s", type=float, default=5.0)
    parser.add_argument("--no-capacity-watchdog", action="store_true")

    parser.add_argument("--metrics-window-s", type=float, default=10.0)
    parser.add_argument("--connect-timeout-s", type=float, default=5.0)
    parser.add_argument("--stream-idle-timeout-s", type=float, default=300.0)
    parser.add_argument("--max-connections", type=int, default=32)
    parser.add_argument("--require-resident-model", action="store_true")
    parser.add_argument("--no-upstream-retry", action="store_true")
    parser.add_argument(
        "--log-level",
        default="info",
        choices=("debug", "info", "warning", "error"),
    )
    parser.add_argument("--check", action="store_true", help="validate config and exit")
    parser.add_argument("--version", action="version", version=VERSION)
    return parser


def _config_from_args(args) -> ServiceConfig:
    return ServiceConfig(
        inference_host=args.inference_host,
        inference_port=args.inference_port,
        control_host=args.control_host,
        control_port=args.control_port,
        upstream_url=args.upstream,
        max_slots=args.max_slots,
        max_queue=args.max_queue,
        max_queued_per_client=args.max_queued_per_client,
        slow_active_limit=args.slow_active_limit,
        aging_rate=args.aging_rate,
        lease_grace_s=args.lease_grace_s,
        max_lease_ttl_s=args.max_lease_ttl_s,
        token_file=args.token_file,
        local_model_cmd=args.local_model_cmd,
        capacity_cache_s=args.capacity_cache_s,
        capacity_stale_s=args.capacity_stale_s,
        capacity_timeout_s=args.capacity_timeout_s,
        capacity_watchdog=not args.no_capacity_watchdog,
        metrics_window_s=args.metrics_window_s,
        connect_timeout_s=args.connect_timeout_s,
        stream_idle_timeout_s=args.stream_idle_timeout_s,
        max_connections=args.max_connections,
        require_resident_model=args.require_resident_model,
        retry_upstream_once=not args.no_upstream_retry,
    )


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper()),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stderr,
    )
    try:
        config = _config_from_args(args)
        token = load_control_token(config.token_file)
    except ConfigError as exc:
        print(f"local-admit: {exc}", file=sys.stderr)
        return 2
    if args.check:
        payload = {
            "ok": True,
            "version": VERSION,
            "inference": f"{config.inference_host}:{config.inference_port}",
            "control": f"{config.control_host}:{config.control_port}",
            "upstream": config.upstream_url,
            "auth": "token" if token else "none",
            "max_slots": config.max_slots,
            "max_queue": config.max_queue,
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 0

    try:
        service = LocalAdmitService(config)
    except ConfigError as exc:
        print(f"local-admit: {exc}", file=sys.stderr)
        return 2
    stop_event = threading.Event()
    def _stop(signum, frame):  # noqa: ARG001
        stop_event.set()

    for signame in ("SIGINT", "SIGTERM"):
        if hasattr(signal, signame):
            try:
                signal.signal(getattr(signal, signame), _stop)
            except (ValueError, OSError):
                pass
    try:
        service.start()
    except (ConfigError, OSError) as exc:
        print(f"local-admit: {exc}", file=sys.stderr)
        return 1
    try:
        while not stop_event.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

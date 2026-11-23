"""ForceVLA-owned lifecycle for a complete Quest teleoperation session."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from embodied_ops.teleop.managed_session import ManagedSessionRequest
from embodied_ops.teleop.managed_session import show_logs
from embodied_ops.teleop.managed_session import show_status
from embodied_ops.teleop.managed_session import start_session
from embodied_ops.teleop.managed_session import stop_session

LABEL = "ForceVLA"
BACKEND_ID = "forcevla_mujoco"
INITIAL_GRIPPER = "open"
BACKEND_MODULE = "forcevla_connector.quest_teleop"
FOXGLOVE_LAYOUT_ID = "lay_0eaTLQSSPmExnWfB"
DEFAULT_TARGET_ENDPOINT = "tcp://127.0.0.1:8130"
DEFAULT_FEEDBACK_ENDPOINT = "tcp://127.0.0.1:8131"
DEFAULT_COMMAND_ENDPOINT = "tcp://127.0.0.1:8132"

_RESERVED_BACKEND_OPTIONS = {
    "--target-endpoint",
    "--feedback-endpoint",
    "--command-endpoint",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    start = subparsers.add_parser("start")
    start.add_argument("--task", choices=("connector", "pouring"), default="connector")
    start.add_argument(
        "--layout-id", default=None, help="Override the remote Foxglove layout; pouring uses a local import by default."
    )
    start.add_argument("--profile", default="lab")
    start.add_argument("--synthetic", action="store_true")
    start.add_argument("--synthetic-pattern", choices=("hold", "circle", "axes"), default="circle")
    start.add_argument("--target-endpoint", default=DEFAULT_TARGET_ENDPOINT)
    start.add_argument("--feedback-endpoint", default=DEFAULT_FEEDBACK_ENDPOINT)
    start.add_argument("--command-endpoint", default=DEFAULT_COMMAND_ENDPOINT)
    start.add_argument("--foxglove-port", type=int, default=8765)
    start.add_argument("--adb-wait-seconds", type=float, default=120.0)
    start.add_argument("--wait-seconds", type=float, default=180.0)
    start.add_argument("--no-open-foxglove", action="store_true")

    status = subparsers.add_parser("status")
    status.add_argument("--json", action="store_true", dest="as_json")
    status.add_argument("--probe-timeout", type=float, default=0.6)

    stop = subparsers.add_parser("stop")
    stop.add_argument("--wait-seconds", type=float, default=12.0)

    logs = subparsers.add_parser("logs")
    logs.add_argument("--lines", type=int, default=80)
    return parser


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    parser = _parser()
    args, backend_args = parser.parse_known_args(argv)
    if args.command != "start" and backend_args:
        parser.error(f"unrecognized arguments: {' '.join(backend_args)}")
    if backend_args[:1] == ["--"]:
        backend_args = backend_args[1:]
    for option in backend_args:
        if option.split("=", 1)[0] in _RESERVED_BACKEND_OPTIONS:
            parser.error(f"{option} is owned by the ForceVLA session launcher")
    return args, backend_args


def _source_command(args: argparse.Namespace) -> tuple[str, ...]:
    initial_gripper = "closed" if args.task == "pouring" else INITIAL_GRIPPER
    if args.synthetic:
        return (
            sys.executable,
            "-m",
            "quest_trajectory_recorder.synthetic_target",
            "--bind",
            args.target_endpoint,
            "--pattern",
            args.synthetic_pattern,
            "--amplitude-m",
            "0.015",
            "--gripper",
            initial_gripper,
        )
    return (
        sys.executable,
        "-m",
        "quest_trajectory_recorder.source_cli",
        "--profile",
        args.profile,
        "--target-bind",
        args.target_endpoint,
        "--initial-gripper",
        initial_gripper,
        "--adb-wait-seconds",
        str(args.adb_wait_seconds),
    )


def build_request(args: argparse.Namespace, backend_args: list[str]) -> ManagedSessionRequest:
    observer = [
        sys.executable,
        "-m",
        "forcevla_connector.foxglove_bridge",
        "--target-endpoint",
        args.target_endpoint,
        "--feedback-endpoint",
        args.feedback_endpoint,
        "--command-endpoint",
        args.command_endpoint,
        "--port",
        str(args.foxglove_port),
        "--layout-id",
        args.layout_id if args.layout_id is not None else ("" if args.task == "pouring" else FOXGLOVE_LAYOUT_ID),
    ]
    # The process supervisor rejects empty argv entries; argparse accepts this form.
    if observer[-1] == "":
        observer[-2:] = ["--layout-id="]
    if not args.no_open_foxglove:
        observer.append("--open-foxglove")
    backend = [
        sys.executable,
        "-m",
        "forcevla_pouring.quest_teleop" if args.task == "pouring" else BACKEND_MODULE,
        *backend_args,
        "--target-endpoint",
        args.target_endpoint,
        "--feedback-endpoint",
        args.feedback_endpoint,
        "--command-endpoint",
        args.command_endpoint,
    ]
    return ManagedSessionRequest(
        label=LABEL,
        backend_id="forcevla_pouring" if args.task == "pouring" else BACKEND_ID,
        profile="synthetic" if args.synthetic else args.profile,
        synthetic=args.synthetic,
        source_command=_source_command(args),
        observer_command=tuple(observer),
        backend_command=tuple(backend),
        feedback_endpoint=args.feedback_endpoint,
        service_url=f"ws://127.0.0.1:{args.foxglove_port}",
        working_directory=Path.cwd(),
    )


def main(argv: list[str] | None = None) -> int:
    args, backend_args = parse_args(argv)
    if args.command == "status":
        return show_status(as_json=args.as_json, probe_timeout=args.probe_timeout)
    if args.command == "stop":
        return stop_session(wait_seconds=args.wait_seconds)
    if args.command == "logs":
        return show_logs(lines=args.lines)
    return start_session(build_request(args, backend_args), wait_seconds=args.wait_seconds)


if __name__ == "__main__":
    raise SystemExit(main())

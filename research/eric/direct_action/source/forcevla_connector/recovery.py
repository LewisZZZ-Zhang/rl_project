"""Durable, operator-requested restart of the current ForceVLA session."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import uuid

from embodied_ops.teleop import TeleopCommand
from embodied_ops.teleop import atomic_write_json
from embodied_ops.teleop.managed_session import ManagedSessionRequest
from embodied_ops.teleop.managed_session import runtime_dir
from embodied_ops.teleop.managed_session import start_session
from embodied_ops.teleop.managed_session import stop_session
from embodied_ops.teleop.zmq_transport import TeleopFeedbackReceiver
import zmq


def read_session() -> dict[str, Any]:
    state = json.loads((runtime_dir() / "session.json").read_text())
    if state.get("backend") != "forcevla_mujoco":
        raise ValueError("Recovery requires the managed ForceVLA session")
    return state


def replace_option(command: list[str], option: str, value: str) -> list[str]:
    result = []
    index = 0
    while index < len(command):
        if command[index] == option:
            index += 2
        elif command[index].startswith(option + "="):
            index += 1
        else:
            result.append(command[index])
            index += 1
    return [*result, option, value]


def recovery_request(state: dict[str, Any], *, scene_seed: int, recovery_id: str) -> ManagedSessionRequest:
    supervisor = state["command"]

    def child(name: str) -> list[str]:
        value = json.loads(supervisor[supervisor.index(f"--{name}-command") + 1])
        if not isinstance(value, list) or not value or not all(isinstance(arg, str) for arg in value):
            raise ValueError("Invalid managed command")
        return value

    backend = [arg for arg in child("backend") if arg != "--record"]
    backend = replace_option(backend, "--scene-seed", str(scene_seed))
    backend = replace_option(backend, "--recovery-id", recovery_id)
    return ManagedSessionRequest(
        label=state["label"],
        backend_id=state["backend"],
        profile=state["profile"],
        synthetic=state["synthetic"],
        source_command=tuple(child("source")),
        observer_command=tuple(child("observer")),
        backend_command=tuple(backend),
        feedback_endpoint=state["feedback_endpoint"],
        service_url=state["service_url"],
        working_directory=Path(state["working_directory"]),
    )


def current_scene_seed(endpoint: str) -> int:
    with zmq.Context() as context:
        receiver = TeleopFeedbackReceiver(context, endpoint)
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                sample = receiver.newest()
                if sample is not None:
                    feedback = sample[0]
                    seed = feedback.diagnostics.get("scene_seed")
                    if feedback.backend != "forcevla_mujoco" or not isinstance(seed, int):
                        raise ValueError("ForceVLA scene is unavailable")
                    return seed
                time.sleep(0.02)
        finally:
            receiver.close()
    raise TimeoutError("Backend did not report its current scene; nothing was reset")


def queue_recovery(router: Any) -> dict[str, Any]:
    """Acknowledge a queued restart only after the current take is finalized."""
    folder = runtime_dir()
    lock = (folder / "forcevla-recovery.lock").open("a+")
    try:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"accepted": False, "applied": False, "message": "Recovery already in progress"}
        state = read_session()
        seed = current_scene_seed(state["feedback_endpoint"])
        identifier = str(uuid.uuid4())
        # Validate the restart before changing the live take.
        recovery_request(state, scene_seed=seed, recovery_id=identifier)
        result = router.request(
            TeleopCommand(
                command="hold",
                request_id=identifier,
                arguments={"prepare_recovery": True},
            )
        )
        if not result.accepted or not result.applied:
            return {"accepted": False, "applied": False, "message": result.message}
        seed = current_scene_seed(state["feedback_endpoint"])
        job = {
            "recovery_id": identifier,
            "session": state,
            "scene_seed": seed,
            "status": "queued",
        }
        path = folder / f"recovery-{identifier}.json"
        atomic_write_json(path, job)
        with (folder / f"recovery-{identifier}.log").open("w") as log:
            subprocess.Popen(
                [sys.executable, "-m", "forcevla_connector.recovery", str(path), "--lock-fd", str(lock.fileno())],
                cwd=state["working_directory"],
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=(lock.fileno(),),
            )
        return {
            "accepted": True,
            "applied": False,
            "status": "restarting",
            "recovery_id": identifier,
            "message": "Take preserved. Reconnecting; wait for Ready.",
        }
    except (OSError, ValueError, KeyError, TimeoutError, RuntimeError) as exc:
        return {"accepted": False, "applied": False, "message": str(exc)}
    finally:
        lock.close()  # A scheduled worker holds the inherited lock until completion.


def run_recovery(path: Path) -> int:
    job = json.loads(path.read_text())
    try:
        state = job["session"]
        current = read_session()
        if current.get("session_id") != state["session_id"]:
            raise RuntimeError("Session changed; refused to stop a different session")
        request = recovery_request(state, scene_seed=job["scene_seed"], recovery_id=job["recovery_id"])
        job["status"] = "restarting"
        atomic_write_json(path, job)
        # Preserve the diagnostic evidence before start_session replaces its log.
        old_log = Path(state["log_path"])
        if old_log.exists():
            path.with_suffix(".previous.log").write_bytes(old_log.read_bytes())
        if stop_session(wait_seconds=12.0) != 0:
            raise RuntimeError("Could not stop the previous session")
        if start_session(request, wait_seconds=45.0) != 0:
            raise RuntimeError("Restart did not become ready; see recovery log")
        job["status"] = "ready"
        atomic_write_json(path, job)
        return 0
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        job.update(status="failed", message=str(exc))
        atomic_write_json(path, job)
        print(f"Recovery failed: {exc}", flush=True)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--lock-fd", type=int, required=True)
    args = parser.parse_args()
    try:
        # Let the WebSocket service deliver its queued acknowledgement first.
        time.sleep(1.0)
        return run_recovery(args.job)
    finally:
        os.close(args.lock_fd)


if __name__ == "__main__":
    raise SystemExit(main())

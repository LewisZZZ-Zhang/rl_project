"""Adopt existing workers and increase independent-run concurrency by one."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def process_identity(pid):
    """Read Linux process state and start ticks, including zombie detection."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[0], fields[19]
    except FileNotFoundError:
        return None


def still_running(pid, identity):
    """Avoid treating a recycled PID or an exited zombie as a live job."""
    current = process_identity(pid)
    return current is not None and current[1] == identity[1] and current[0] != "Z"


def live_children(pid):
    """Read direct non-zombie children to detect a scheduler snapshot race."""
    children = set()
    for path in Path("/proc").glob("[0-9]*"):
        try:
            fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
            if int(fields[1]) == pid and fields[0] != "Z":
                children.add(int(path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
    return children


def main():
    """Keep current training workers alive while adding one concurrency slot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--jobs", type=int, choices=(3, 4), default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    status = json.loads((args.runs / "status.json").read_text())
    study = json.loads(args.study.read_text())
    old_identity = process_identity(args.runner_pid)
    command = Path(f"/proc/{args.runner_pid}/cmdline").read_bytes().split(b"\0")
    is_coordinator = (b"rl_project.run_study" in command or any(
        item.endswith(b"/expand_study_parallelism.py") for item in command))
    if not is_coordinator or str(args.runs).encode() not in command:
        raise ValueError("PID is not the expected study scheduler")
    if not old_identity or old_identity[0] in ("Z", "T") or len(status["active"]) != args.jobs - 1 or not status["pending"]:
        raise ValueError("Expected a live scheduler with one fewer active run than the target")
    active = {name: (pid, process_identity(pid)) for name, pid in status["active"].items()}
    if any(identity is None or not still_running(pid, identity) for pid, identity in active.values()):
        raise ValueError("Active process changed; recheck status before handoff")
    if live_children(args.runner_pid) != set(status["active"].values()):
        raise ValueError("Wait for the previous adoption to finish; workers must belong to this scheduler")
    name = status["pending"][0]
    candidates = {f"{c['name']}_seed{seed}": (c, seed) for c in study["configurations"] for seed in study["seeds"]}
    config, seed = candidates[name]
    if (args.runs / name).exists():
        raise FileExistsError("The additional run already exists; do not overwrite it")
    plan = {"old_runner_pid": args.runner_pid, "old_runner_start_ticks": old_identity[1],
            "existing_workers": status["active"], "additional_run": name, "target_jobs": args.jobs}
    print(json.dumps(plan), flush=True)
    if args.dry_run:
        return
    os.kill(args.runner_pid, signal.SIGSTOP)
    # Confirm the scheduler is stopped before claiming its next pending run.
    for _ in range(100):
        current = process_identity(args.runner_pid)
        if current and current[0] == "T":
            break
        time.sleep(0.01)
    else:
        os.kill(args.runner_pid, signal.SIGCONT)
        raise RuntimeError("Could not suspend the old scheduler")
    frozen_status = json.loads((args.runs / "status.json").read_text())
    if (frozen_status["active"] != status["active"] or frozen_status["pending"] != status["pending"]
            or live_children(args.runner_pid) != set(status["active"].values())):
        os.kill(args.runner_pid, signal.SIGCONT)
        raise RuntimeError("Scheduler changed during handoff; resumed it without launching a new job")
    def launch(run_name):
        """Start one untouched frozen run with exactly the original arguments."""
        config, seed = candidates[run_name]
        if (args.runs / run_name).exists():
            raise FileExistsError(f"Refusing to overwrite {run_name}")
        run_command = [sys.executable, "-m", "rl_project.train", "--output", str(args.runs / run_name),
                       "--study-config", str(args.study), "--eval-split", "test", "--protocol", study["protocol"],
                       "--seed", str(seed), "--learning-rate", str(config["learning_rate"]),
                       "--steps", str(study["steps"]), "--envs", str(study["envs"]),
                       "--horizon", str(study["horizon"]), "--eval-every", str(study["eval_every"]),
                       "--eval-episodes", str(study["eval_episodes"])]
        log = (args.runs / f"{run_name}.log").open("x")
        environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        process = subprocess.Popen(run_command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        print(f"START {run_name} pid={process.pid}", flush=True)
        return process, log

    def completed(run_name):
        """Require final artifacts and the full budget after a process exits."""
        run = args.runs / run_name
        try:
            return (json.loads((run / "complete.json").read_text())["timesteps"] == study["steps"]
                    and (run / "final_model.zip").is_file() and (run / "final_vecnormalize.pkl").is_file())
        except (FileNotFoundError, KeyError, json.JSONDecodeError):
            return False

    try:
        first = launch(name)
    except BaseException:
        os.kill(args.runner_pid, signal.SIGCONT)
        raise
    owned = {name: first}
    pending = list(status["pending"][1:])
    finished, failed = list(status["finished"]), list(status["failed"])
    control_file = args.runs / "parallelism.json"
    control_file.write_text(json.dumps({"jobs": args.jobs}) + "\n")
    plan.update(handoff_pid=os.getpid(), additional_pid=first[0].pid, state=f"{args.jobs}_job_scheduler_active")
    (args.runs / "handoff.json").write_text(json.dumps(plan, indent=2))
    (args.runs / "runner.pid").write_text(str(os.getpid()) + "\n")
    lock = None
    while active or owned or (pending and not failed):
        for run_name, (pid, identity) in list(active.items()):
            if not still_running(pid, identity):
                ok = completed(run_name)
                (finished if ok else failed).append(run_name)
                del active[run_name]
                print(f"ADOPTED_EXIT {run_name} full_budget_artifacts={ok}; original exit code unavailable", flush=True)
        # Retire only the stopped scheduler after its original workers exit.
        if not active and lock is None:
            if still_running(args.runner_pid, old_identity):
                os.kill(args.runner_pid, signal.SIGKILL)
            lock = (args.runs / "runner.lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX)
        for run_name, (process, log) in list(owned.items()):
            code = process.poll()
            if code is not None:
                log.close()
                (finished if code == 0 and completed(run_name) else failed).append(run_name)
                del owned[run_name]
                print(f"EXIT {run_name} code={code}", flush=True)
        try:
            target_jobs = max(1, min(args.jobs, int(json.loads(control_file.read_text())["jobs"])))
        except (FileNotFoundError, KeyError, ValueError, TypeError):
            target_jobs = args.jobs
        while pending and len(active) + len(owned) < target_jobs and not failed:
            run_name = pending.pop(0)
            owned[run_name] = launch(run_name)
        current = {"study_sha256": status["study_sha256"],
                   "active": {**{key: value[0] for key, value in active.items()},
                              **{key: value[0].pid for key, value in owned.items()}},
                   "pending": pending, "finished": finished, "failed": failed,
                   "jobs": target_jobs, "maximum_jobs": args.jobs, "coordinator_pid": os.getpid()}
        temporary = args.runs / "status.tmp"
        temporary.write_text(json.dumps(current, indent=2))
        temporary.replace(args.runs / "status.json")
        if active or owned or (pending and not failed):
            time.sleep(2)
    if lock is not None:
        lock.close()
    if failed:
        raise RuntimeError(f"Study stopped after failed jobs: {failed}")
    print(f"All frozen study runs finished with {args.jobs}-job scheduling", flush=True)


if __name__ == "__main__":
    main()

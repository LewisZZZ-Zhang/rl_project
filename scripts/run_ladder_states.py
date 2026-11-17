"""Run the frozen state-only ladder and stop at the first visual-comparison gate.

Can adopt the already-running microwave pilot without restarting it. Never
overwrites a run, silently resumes a failed run, or starts visual research.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time



TASK_STAGES = [
    ("close_microwave", "microwave"),
    ("open_drawer", "open-drawer"),
    ("place_bowl", "place-bowl"),
]


def coordinator_alive(pid, runs):
    """A PID alone is insufficient: verify this coordinator's command line."""
    try:
        command = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except FileNotFoundError:
        return False
    if not any(part.endswith("scripts/run_bowl_pilots.py") for part in command):
        # A dead zombie has an empty cmdline; a reused PID must not be adopted.
        if command == [""]:
            return False
        raise RuntimeError("Coordinator PID belongs to another process")
    position = command.index("--runs")
    if Path(command[position + 1]).resolve() != runs.resolve():
        raise RuntimeError("Coordinator belongs to another run directory")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adopt-microwave", type=Path)
    parser.add_argument("--start-task", choices=[task for task, _ in TASK_STAGES], default="close_microwave")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.start_task == "close_microwave" and args.adopt_microwave is None:
        parser.error("The first task must adopt the existing microwave pilot")
    args.output.mkdir(parents=True, exist_ok=False)
    history = []

    def record(phase, **details):
        content = {"supervisor_pid": os.getpid(), "phase": phase,
                   "history": history, **details}
        temp = args.output / "status.tmp"
        temp.write_text(json.dumps(content, indent=2))
        temp.replace(args.output / "status.json")

    def run_command(command, log):
        with log.open("x") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       env=dict(os.environ, OMP_NUM_THREADS="1",
                                                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            code = process.wait()
        if code:
            raise RuntimeError(f"Child exited {code}; inspect {log}")

    try:
        start = [task for task, _ in TASK_STAGES].index(args.start_task)
        for task, label in TASK_STAGES[start:]:
            for extended in (False, True):
                suffix = "-long" if extended else ""
                config = Path(f"configs/ladder-{label}-proprio{suffix}.json")
                stage = f"{label}-proprio{suffix}"
                runs = (args.adopt_microwave if task == "close_microwave" and not extended
                        else args.output / stage)
                record("training", task=task, stage=stage, config=str(config), runs=str(runs))
                if runs == args.adopt_microwave:
                    status = json.loads((runs / "status.json").read_text())
                    pid = status["coordinator_pid"]
                    while coordinator_alive(pid, runs):
                        time.sleep(10)
                    # If the parent vanished with orphan children, audit rejects active status.
                else:
                    if not extended:
                        record("preflight", task=task, stage=stage)
                        run_command([sys.executable, "scripts/check_ladder_env.py", "--task", task,
                            "--output", str(args.output / f"{task}_preflight.json")],
                            args.output / f"{task}_preflight.log")
                    record("training", task=task, stage=stage, config=str(config), runs=str(runs))
                    run_command([sys.executable, "scripts/run_bowl_pilots.py", "--module",
                        "rl_project.ladder_train", "--config", str(config), "--runs", str(runs)],
                        args.output / f"{stage}_coordinator.log")
                record("auditing", task=task, stage=stage)
                result_dir = args.output / "results" / stage
                run_command([sys.executable, "scripts/summarize_ladder.py", "--runs", str(runs),
                    "--config", str(config), "--output", str(result_dir)],
                    args.output / f"{stage}_audit.log")
                # Read only an audit produced by the successful command just above.
                summary = json.loads((result_dir / "summary.json").read_text())
                history.append({"task": task, "stage": stage, "runs": str(runs),
                    "config": str(config), "summary": str(result_dir / "summary.json"),
                    "success_rates": [s["success_rate"] for s in summary["seeds"]],
                    "stable_pass": summary["stable_pass"], "observed_feasible": summary["observed_feasible"]})
                if summary["observed_feasible"]:
                    break
                if extended:
                    record("visual_comparison_required", task=task, state_runs=str(runs),
                           state_config=str(config), visual_budget=summary["config"]["steps"],
                           seeds=summary["config"]["seeds"])
                    return
        record("all_state_tasks_passed_need_harder_task")
    except Exception as error:
        record("error", error=str(error))
        raise


if __name__ == "__main__":
    main()

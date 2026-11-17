"""Run bounded fresh bowl or drawer pilots and record actual child exit codes."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    """Launch at most three independent seeds; never resume or overwrite runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/bowl-proprio-pilot.json"))
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--module", choices=("rl_project.bowl_pilot", "rl_project.drawer_proprio", "rl_project.ladder_train"),
                        default="rl_project.bowl_pilot")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if not 1 <= len(config["seeds"]) <= 3 or len(set(config["seeds"])) != len(config["seeds"]):
        parser.error("Require one to three unique seeds")
    args.runs.mkdir(parents=True, exist_ok=False)
    processes, handles, exits = {}, {}, {}
    child_env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        for seed in config["seeds"]:
            name = f"seed{seed}"
            handles[name] = (args.runs / f"{name}.log").open("w")
            processes[name] = subprocess.Popen([
                sys.executable, "-m", args.module, "--config", str(args.config),
                "--seed", str(seed), "--output", str(args.runs / name)],
                stdout=handles[name], stderr=subprocess.STDOUT, env=child_env)
        while True:
            active = {}
            for name, process in processes.items():
                code = process.poll()
                if code is None:
                    active[name] = process.pid
                else:
                    exits[name] = code
            status = {"coordinator_pid": os.getpid(), "active": active, "exit_codes": exits}
            temporary = args.runs / "status.tmp"
            temporary.write_text(json.dumps(status, indent=2))
            temporary.replace(args.runs / "status.json")
            if not active:
                break
            time.sleep(2)
    finally:
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
        for process in processes.values():
            process.wait()
        for handle in handles.values():
            handle.close()
    if any(exits.values()):
        raise RuntimeError(f"Pilot failures retained for inspection: {exits}")
    for seed in config["seeds"]:
        complete = json.loads((args.runs / f"seed{seed}" / "complete.json").read_text())
        if complete["timesteps"] != config["steps"]:
            raise RuntimeError("Completed budget differs from pilot plan")
    print("All exploratory pilots completed at the planned budget", flush=True)


if __name__ == "__main__":
    main()

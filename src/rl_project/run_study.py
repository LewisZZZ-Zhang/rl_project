"""Run a frozen two-configuration study without overwriting partial runs."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    """Schedule independent runs and track real process exit status."""
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs not in (1, 2, 3, 4):
        parser.error("Use one to four concurrent runs; check CPU and memory before increasing")
    study = json.loads(args.study.read_text())
    digest = hashlib.sha256(args.study.read_bytes()).hexdigest()
    if study["phase"] != "confirmatory":
        parser.error("Only frozen confirmatory specifications are accepted")
    args.runs.mkdir(parents=True, exist_ok=True)
    lock = (args.runs / "runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    jobs = []
    finished, failed = [], []
    for seed in study["seeds"]:
        for config in study["configurations"]:
            name = f"{config['name']}_seed{seed}"
            output = args.runs / name
            if output.exists():
                if not (output / "complete.json").exists():
                    raise RuntimeError(f"Partial run exists; inspect it before restarting: {output}")
                manifest = json.loads((output / "manifest.json").read_text())
                complete = json.loads((output / "complete.json").read_text())
                if manifest.get("study_sha256") != digest or complete["timesteps"] != study["steps"]:
                    raise RuntimeError(f"Existing run does not match this study: {output}")
                finished.append(name)
                continue
            jobs.append((name, seed, config["learning_rate"]))
    active = {}
    environment = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    try:
        while jobs or active:
            while jobs and len(active) < args.jobs and not failed:
                name, seed, learning_rate = jobs.pop(0)
                command = [sys.executable, "-m", "rl_project.train", "--output", str(args.runs / name),
                           "--study-config", str(args.study), "--eval-split", "test", "--protocol", study["protocol"],
                           "--seed", str(seed), "--learning-rate", str(learning_rate),
                           "--steps", str(study["steps"]), "--envs", str(study["envs"]),
                           "--horizon", str(study["horizon"]), "--eval-every", str(study["eval_every"]),
                           "--eval-episodes", str(study["eval_episodes"])]
                log = (args.runs / f"{name}.log").open("w")
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
                active[name] = (process, log)
                print(f"START {name} pid={process.pid}", flush=True)
            for name, (process, log) in list(active.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    del active[name]
                    (finished if code == 0 else failed).append(name)
                    print(f"EXIT {name} code={code}", flush=True)
            status = {"study_sha256": digest, "active": {name: proc.pid for name, (proc, _) in active.items()},
                      "pending": [x[0] for x in jobs], "finished": finished, "failed": failed}
            temporary = args.runs / "status.tmp"
            temporary.write_text(json.dumps(status, indent=2))
            temporary.replace(args.runs / "status.json")
            if failed and not active:
                raise RuntimeError(f"Study stopped after failed jobs: {failed}")
            if jobs or active:
                time.sleep(2)
    finally:
        for process, log in active.values():
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()
        lock.close()
    print("All frozen study runs finished", flush=True)


if __name__ == "__main__":
    main()

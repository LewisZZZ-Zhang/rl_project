"""Execute every frozen native replication stage, including audits and fixed videos."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from rl_project.paths import ROOT, implementation_fingerprint


def commands(stage, directory):
    python = sys.executable
    runs, audit, replay = directory / "runs", directory / "audit", directory / "replay"
    kind = stage["kind"]
    if kind == "pilot":
        return [
            [python, "-m", "rl_project.train", "--output", str(runs), "--protocol", "v2",
             "--steps", str(stage["steps"]), "--envs", "4", "--horizon", "250",
             "--eval-every", "20480", "--seed", str(stage["seed"]),
             "--learning-rate", str(stage["learning_rate"])],
            [python, "-m", "rl_project.summarize", str(runs), "--output", str(audit)],
        ]
    config = stage["config"]
    if kind == "study":
        return [
            [python, "-m", "rl_project.run_study", config, "--runs", str(runs), "--jobs", "3"],
            [python, "-m", "rl_project.aggregate", config, "--runs", str(runs), "--output", str(audit)],
            [python, "-m", "rl_project.archive_study", config, "--runs", str(runs),
             "--output", str(audit / "evidence.zip")],
            [python, "-m", "rl_project.evaluate", str(runs / "A_seed101"),
             "--output", str(replay / "A_seed101"), "--video"],
            [python, "-m", "rl_project.evaluate", str(runs / "B_seed101"),
             "--output", str(replay / "B_seed101"), "--video"],
        ]
    config_data = json.loads((ROOT / config).read_text())
    seed = config_data["seeds"][0]
    first = runs / f"seed{seed}"
    if kind in ("bowl", "drawer"):
        module = "rl_project.bowl_pilot" if kind == "bowl" else "rl_project.drawer_proprio"
        summary = "scripts/summarize_bowl_pilots.py" if kind == "bowl" else "scripts/summarize_drawer_proprio.py"
        record = ([python, "scripts/replay_bowl_proprio.py", "--run", str(first), "--output", str(replay)]
                  if kind == "bowl" else
                  [python, "-m", "rl_project.evaluate", str(first), "--output", str(replay), "--video"])
        return [
            [python, "scripts/run_bowl_pilots.py", "--module", module, "--config", config, "--runs", str(runs)],
            [python, summary, "--config", config, "--runs", str(runs), "--output", str(audit)],
            record,
        ]
    train = ([python, "scripts/run_visual_pilots.py", "--config", config, "--runs", str(runs)]
             if config_data["observation_mode"] == "proprio8_rgb" else
             [python, str(Path(__file__)), "--native-stage", config, "--output", str(runs)])
    result = [
        train,
        [python, "scripts/summarize_ladder.py", "--config", config, "--runs", str(runs), "--output", str(audit)],
        [python, "scripts/replay_ladder.py", "--run", str(first), "--output", str(replay), "--video"],
    ]
    for step in config_data["retained_steps"]:
        for sampled in (False, True):
            command = [python, "scripts/replay_ladder.py", "--run",
                       str(first / "checkpoints" / f"step{step}"), "--intermediate-step", str(step),
                       "--output", str(directory / "rollouts" / f"step{step}_{'sampled' if sampled else 'deterministic'}"),
                       "--video"]
            if sampled:
                command += ["--action-seed", "20261119"]
            result.append(command)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=ROOT / "configs/native-5090/rebaseline.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-stage", type=Path)
    args = parser.parse_args()
    if args.native_stage:
        from run_visual_pilots import run_seed_jobs
        config = json.loads(args.native_stage.read_text())
        args.output.mkdir(parents=True, exist_ok=False)
        run_seed_jobs(config, args.output, 3, lambda seed: [
            sys.executable, "-m", "rl_project.native_train", "--config", str(args.native_stage),
            "--seed", str(seed), "--output", str(args.output / f"seed{seed}")])
        return
    plan = json.loads(args.plan.read_text())
    if plan["runtime"] != implementation_fingerprint():
        parser.error("Replication runtime differs from frozen plan")
    if hashlib.sha256(Path(__file__).read_bytes()).hexdigest() != plan["scheduler_sha256"]:
        parser.error("Replication scheduler differs from frozen plan")
    for stage in plan["stages"]:
        if "config" in stage:
            if hashlib.sha256((ROOT / stage["config"]).read_bytes()).hexdigest() != stage["config_sha256"]:
                parser.error("Stage configuration changed after freezing")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "runner.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = dict(coordinator_pid=os.getpid(), plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
                 phase="running", completed=[])
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl")

    def record():
        path = args.output / "status.tmp"
        path.write_text(json.dumps(state, indent=2) + "\n")
        path.replace(args.output / "status.json")

    record()
    try:
        for stage in plan["stages"]:
            directory = args.output / stage["name"]
            directory.mkdir(parents=True, exist_ok=True)
            for index, command in enumerate(commands(stage, directory)):
                marker = directory / f"phase_{index}_complete.json"
                expected = dict(command=command, plan_sha256=state["plan_sha256"])
                if marker.exists():
                    if json.loads(marker.read_text()) != expected:
                        raise ValueError("Completed command differs from frozen plan")
                    continue
                state.update(stage=stage["name"], command_index=index, command=command)
                with (directory / f"phase_{index}.log").open("a") as log:
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    state["active_pid"] = process.pid
                    record()
                    code = process.wait()
                if code:
                    raise RuntimeError(f"{stage['name']} command {index} failed with exit {code}")
                marker.write_text(json.dumps(expected, indent=2) + "\n")
            state["completed"].append(stage["name"])
            state["active_pid"] = None
            record()
        state["phase"] = "complete"
        record()
    except BaseException as error:
        state.update(phase="error", error=str(error))
        record()
        raise
    finally:
        lock.close()


if __name__ == "__main__":
    main()

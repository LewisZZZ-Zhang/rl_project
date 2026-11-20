"""Run matched visual PPO seeds with bounded concurrency, retaining all results."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

def probe_runtime(config, runs, parallel_seeds):
    """Use a short-lived child so the coordinator retains no CUDA/GL context."""
    from rl_project.ladder_env import LadderEnv
    if config.get("experiment") == "bowl_native224_siglip_target_kl_v1":
        from rl_project.siglip_resolution import Native224LadderEnv as LadderEnv
    from rl_project.ladder_train import fingerprint
    import torch
    if config["fingerprint"] != fingerprint() or not torch.cuda.is_available():
        raise RuntimeError("Visual CUDA config differs from actual runtime")
    probe = LadderEnv(config["task"], "validation", config["horizon"], vision=True)
    try:
        probe.reset(seed=10000, options={"initial_state_id": 30})
        from OpenGL import GL
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        if "NVIDIA" not in renderer or "llvmpipe" in renderer.lower():
            raise RuntimeError(f"Unexpected renderer: {renderer}")
        tensor = torch.ones((64, 64), device="cuda")
        assert float((tensor @ tensor)[0, 0]) == 64
        hardware = {"render_backend": os.environ["MUJOCO_GL"], "renderer": renderer,
                    "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
                    "cuda": torch.version.cuda, "parallel_seeds": parallel_seeds,
                    "environment": {key: os.environ.get(key) for key in (
                        "MUJOCO_GL", "PYOPENGL_PLATFORM", "DISPLAY", "GALLIUM_DRIVER",
                        "MESA_D3D12_DEFAULT_ADAPTER_NAME", "LD_LIBRARY_PATH")}}
        (runs / "hardware.json").write_text(json.dumps(hardware, indent=2))
    finally:
        probe.close()


def run_seed_jobs(config, runs, jobs, command_for_seed):
    """Keep each seed isolated; never retry, overwrite, or silently drop one."""
    if not 1 <= jobs <= len(config["seeds"]):
        raise ValueError("Concurrency must be between one and the number of seeds")
    pending = list(config["seeds"])
    running, exits = {}, {}

    def record(phase, error=None):
        content = {"coordinator_pid": os.getpid(), "phase": phase,
                   "active": {name: process.pid for name, (process, _) in running.items()},
                   "exit_codes": exits, "pending": [f"seed{s}" for s in pending],
                   "parallel_seeds": jobs}
        if error is not None:
            content["error"] = error
        temp = runs / "status.tmp"
        temp.write_text(json.dumps(content, indent=2))
        temp.replace(runs / "status.json")

    record("training")
    try:
        while pending or running:
            while pending and len(running) < jobs:
                seed = pending.pop(0)
                name = f"seed{seed}"
                log = (runs / f"{name}.log").open("x")
                try:
                    process = subprocess.Popen(command_for_seed(seed), stdout=log, stderr=subprocess.STDOUT,
                        start_new_session=True,
                        env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
                except BaseException:
                    log.close()
                    raise
                running[name] = (process, log)
                record("training")
            for name, (process, log) in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                exits[name] = code
                if code:
                    raise RuntimeError(f"{name} failed with exit {code}; outputs retained")
                if json.loads((runs / name / "complete.json").read_text())["timesteps"] != config["steps"]:
                    raise RuntimeError(f"{name} did not complete its budget")
                log.close()
                running.pop(name)
                record("training")
            if running:
                time.sleep(0.5)
        record("complete")
    except BaseException as error:
        for name, (process, log) in list(running.items()):
            # Include a failed parent: its simulator workers may still be alive.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            exits[name] = process.returncode
            log.close()
            running.pop(name)
        record("error", str(error))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=[1, 2, 3], default=3,
                        help="Independent seeds on the GPU; default 3 measured on this workstation")
    parser.add_argument("--probe-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["observation_mode"] != "proprio8_rgb" or config["device"] != "cuda":
        parser.error("Require a visual CUDA protocol")
    if len(config["seeds"]) != 3 or len(set(config["seeds"])) != 3:
        parser.error("Require all three matched seeds")
    if os.environ.get("MUJOCO_GL") not in ("glx", "egl"):
        parser.error("Use verified GLX on WSL or native NVIDIA EGL; hardware probe must pass")
    if args.probe_only:
        probe_runtime(config, args.runs, args.jobs)
        return
    args.runs.mkdir(parents=True, exist_ok=False)
    (args.runs / "status.json").write_text(json.dumps({"coordinator_pid": os.getpid(),
        "phase": "hardware_probe", "active": {}, "exit_codes": {},
        "pending": [f"seed{s}" for s in config["seeds"]], "parallel_seeds": args.jobs}, indent=2))
    with (args.runs / "hardware_probe.log").open("x") as log:
        subprocess.run([sys.executable, __file__, "--config", str(args.config),
                        "--runs", str(args.runs), "--jobs", str(args.jobs), "--probe-only"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    module = {"original_sparse": "rl_project.ladder_train",
              "drawer_reach_pull_potential_v1": "rl_project.reward_train",
              "bowl_reach_place_potential_v1": "rl_project.bowl_reward_train",
              "bowl_grasp_clearance_potential_v2": "rl_project.grasp_clearance_train",
              "bowl_edge_grasp_pose_potential_v3": "rl_project.grasp_pose_train"}[config["reward"]]
    if "native_source_sha256" in config:
        module = "rl_project.native_train"
    if config.get("experiment") == "drawer_visual_sparse_target_kl_v1":
        module = "rl_project.sparse_kl_train"
    elif config.get("experiment") == "drawer_visual_shaped_target_kl_v1":
        module = "rl_project.kl_train"
    elif config.get("experiment") == "bowl_visual_shaped_target_kl_v1":
        module = "rl_project.kl_bowl_train"
    elif config.get("experiment") == "bowl_grasp_clearance_target_kl_v1":
        module = "rl_project.grasp_clearance_train"
    elif config.get("experiment") == "bowl_auxiliary_bc_double_budget_v1":
        module = "rl_project.budget_train"
    elif config.get("experiment") == "bowl_ppo_auxiliary_bc_v1":
        module = "rl_project.aux_bc_train"
    elif config.get("experiment") == "bowl_bc_reuse_low_learning_rate_v1":
        module = "rl_project.bc_lr_train"
    elif config.get("experiment") == "bowl_bc_initialized_ppo_v1":
        module = "rl_project.bc_train"
    elif config.get("experiment") == "bowl_prefix_curriculum_target_kl_v1":
        module = "rl_project.curriculum_train"
    elif config.get("experiment") == "bowl_edge_grasp_pose_target_kl_v1":
        module = "rl_project.grasp_pose_train"
    elif config.get("experiment") == "bowl_native224_siglip_target_kl_v1":
        module = "rl_project.siglip_resolution_train"
    elif config.get("experiment") == "bowl_frozen_siglip_target_kl_v1":
        module = "rl_project.siglip_train"
    elif config.get("experiment") == "bowl_squashed_gsde_target_kl_v1":
        module = "rl_project.squashed_gsde_train"
    elif config.get("experiment") == "bowl_gsde_target_kl_v1":
        module = "rl_project.gsde_train"
    run_seed_jobs(config, args.runs, args.jobs, lambda seed: [sys.executable, "-m", module,
        "--config", str(args.config), "--seed", str(seed), "--output", str(args.runs / f"seed{seed}")])
    print("All matched visual seeds completed", flush=True)


if __name__ == "__main__":
    main()

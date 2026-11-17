"""Run matched visual PPO seeds sequentially on one GPU, retaining all results."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

def probe_runtime(config, runs):
    """Use a short-lived child so the coordinator retains no CUDA/GL context."""
    from rl_project.ladder_env import LadderEnv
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
                    "cuda": torch.version.cuda, "parallel_seeds": 1,
                    "environment": {key: os.environ.get(key) for key in (
                        "MUJOCO_GL", "PYOPENGL_PLATFORM", "DISPLAY", "GALLIUM_DRIVER",
                        "MESA_D3D12_DEFAULT_ADAPTER_NAME", "LD_LIBRARY_PATH")}}
        (runs / "hardware.json").write_text(json.dumps(hardware, indent=2))
    finally:
        probe.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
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
        probe_runtime(config, args.runs)
        return
    args.runs.mkdir(parents=True, exist_ok=False)
    exits, active = {}, {}

    def record():
        content = {"coordinator_pid": os.getpid(), "active": active, "exit_codes": exits,
                   "pending": [f"seed{s}" for s in config["seeds"]
                               if f"seed{s}" not in exits and f"seed{s}" not in active],
                   "parallel_seeds": 1}
        temp = args.runs / "status.tmp"
        temp.write_text(json.dumps(content, indent=2))
        temp.replace(args.runs / "status.json")

    record()
    with (args.runs / "hardware_probe.log").open("x") as log:
        subprocess.run([sys.executable, __file__, "--config", str(args.config),
                        "--runs", str(args.runs), "--probe-only"], check=True,
                       stdout=log, stderr=subprocess.STDOUT)
    for seed in config["seeds"]:
        name = f"seed{seed}"
        with (args.runs / f"{name}.log").open("x") as log:
            process = subprocess.Popen([sys.executable, "-m", "rl_project.ladder_train",
                "--config", str(args.config), "--seed", str(seed), "--output", str(args.runs / name)],
                stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            active[name] = process.pid
            record()
            try:
                code = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                raise
            finally:
                active.pop(name, None)
                exits[name] = process.returncode
                record()
        if code:
            raise RuntimeError(f"{name} failed with exit {code}; run retained")
        if json.loads((args.runs / name / "complete.json").read_text())["timesteps"] != config["steps"]:
            raise RuntimeError(f"{name} did not complete its budget")
    print("All matched visual seeds completed", flush=True)


if __name__ == "__main__":
    main()

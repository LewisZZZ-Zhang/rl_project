"""Compare selected visual PPO concurrency after the state ladder releases RAM.

Only short engineering probes are launched; this never changes research runs.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import time


def resources(native=False):
    memory = {line.split(":")[0]: int(line.split()[1])
              for line in Path("/proc/meminfo").read_text().splitlines()}
    gpu = subprocess.check_output([
        shutil.which("nvidia-smi") if native else "/usr/lib/wsl/lib/nvidia-smi",
        "--query-gpu=memory.used,utilization.gpu,memory.total",
        "--format=csv,noheader,nounits"], text=True).strip().split(",")
    return {"time": time.time(), "available_ram_mib": memory["MemAvailable"] / 1024,
            "gpu_memory_mib": float(gpu[0]), "gpu_utilization_percent": float(gpu[1]),
            "gpu_total_mib": float(gpu[2])}


def measure(jobs, args):
    root = args.output / f"jobs{jobs}"
    root.mkdir()
    processes, logs, samples = [], [], []
    completed = False
    try:
        for index in range(jobs):
            log = (root / f"worker{index}.log").open("x")
            logs.append(log)
            # Use the same engineering seed in each independent process to
            # compare the same rollout workload, not different policies.
            rendering = "scripts/with_native_gpu_rendering.sh" if args.native else "scripts/with_wsl_gpu_rendering.sh"
            context = "native migration benchmark" if args.native else "state ladder finished; visual research held"
            command = ["bash", rendering, str(args.vision_python),
                       "scripts/benchmark_visual_ppo.py", "--task", args.task,
                       "--steps", str(args.steps), "--seed", "997",
                       "--output", str(root / f"worker{index}.json"), "--context",
                       f"{jobs} concurrent engineering jobs; {context}"]
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                               start_new_session=True))
        while any(p.poll() is None for p in processes):
            sample = resources(args.native)
            samples.append(sample)
            gpu_limit = sample["gpu_total_mib"] * 0.9 if args.native else 7680
            if sample["available_ram_mib"] < 1536 or sample["gpu_memory_mib"] > gpu_limit:
                raise RuntimeError("Insufficient resource headroom; stop only these engineering probes")
            if any(p.poll() not in (None, 0) for p in processes):
                raise RuntimeError("A benchmark process failed; retain logs")
            time.sleep(5)
        if any(p.returncode != 0 for p in processes):
            raise RuntimeError("A benchmark process failed; retain logs")
        data = [json.loads((root / f"worker{i}.json").read_text()) for i in range(jobs)]
        start = min(d["training_wall_start"] for d in data)
        end = max(d["training_wall_end"] for d in data)
        overlap = max(0, min(d["training_wall_end"] for d in data)
                      - max(d["training_wall_start"] for d in data))
        result = {"jobs": jobs, "workers": data,
                  "aggregate_training_steps_per_second": sum(d["steps"] for d in data) / (end - start),
                  "training_window_seconds": end - start, "full_overlap_fraction": overlap / (end - start),
                  "minimum_available_ram_mib": min(s["available_ram_mib"] for s in samples),
                  "maximum_gpu_memory_mib": max(s["gpu_memory_mib"] for s in samples),
                  "samples": samples}
        (root / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k not in ("workers", "samples")}), flush=True)
        completed = True
        return result
    finally:
        for process in processes:
            if not completed:
                # Clean the process group even if its parent already failed,
                # since spawned simulator workers may otherwise survive.
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
        for log in logs:
            log.close()
        (root / "resource_samples.json").write_text(json.dumps(samples, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path)
    parser.add_argument("--native", action="store_true", help="Native EGL migration benchmark")
    parser.add_argument("--task", choices=["open_drawer", "place_bowl"], required=True)
    parser.add_argument("--vision-python", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--jobs", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0 or args.steps % 1024:
        parser.error("Steps must be a positive multiple of 1024")
    if len(set(args.jobs)) != len(args.jobs):
        parser.error("Do not repeat a concurrency level")
    if not args.native:
        if args.campaign is None:
            parser.error("WSL benchmark requires the state campaign")
        gate = json.loads((args.campaign / "status.json").read_text())
        if gate["phase"] != "visual_comparison_required" or gate["task"] != args.task:
            parser.error("Wait for the state ladder to finish and require this visual comparison")
        status = json.loads((Path(gate["state_runs"]) / "status.json").read_text())
        if status["active"] or len(status["exit_codes"]) != 3 or any(status["exit_codes"].values()):
            parser.error("State runs have not all completed successfully")
    args.output.mkdir(parents=True, exist_ok=False)
    results = [measure(jobs, args) for jobs in args.jobs]
    comparison = {"measurements": results,
                  "ratios_relative_to_first": {str(r["jobs"]): r["aggregate_training_steps_per_second"] /
                                                results[0]["aggregate_training_steps_per_second"] for r in results},
                  "limits": "Short same-seed engineering workload; timing excludes startup and validation. "
                            "Inspect overlap and memory headroom; not a research score or sustained-speed guarantee."}
    (args.output / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    print("Ratios relative to first:", comparison["ratios_relative_to_first"], flush=True)


if __name__ == "__main__":
    main()

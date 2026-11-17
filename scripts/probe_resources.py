"""Sample host utilization and aggregate logged training throughput."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import time


def cpu_ticks():
    """Read aggregate host CPU counters, excluding double-counted guest time."""
    return list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))


def progress(runs):
    """Read the latest logged step for each run, excluding non-run artifacts."""
    result = {}
    for path in runs.glob("*/progress.csv"):
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        values = [int(float(row["time/total_timesteps"])) for row in rows if row.get("time/total_timesteps")]
        if values:
            result[path.parent.name] = values[-1]
    return result


def memory():
    """Report available memory and actual swap use, not summed process RSS."""
    fields = {line.split(":")[0]: int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()}
    return {"total_mib": fields["MemTotal"] / 1024, "available_mib": fields["MemAvailable"] / 1024,
            "swap_used_mib": (fields["SwapTotal"] - fields["SwapFree"]) / 1024}


def main():
    """Measure a bounded time window; throughput includes evaluation pauses."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path("outputs/study_v2_lr"))
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("Use a sample between 1 and 60 seconds")
    before, before_steps, before_memory = cpu_ticks(), progress(args.runs), memory()
    start = time.monotonic()
    time.sleep(args.seconds)
    elapsed = time.monotonic() - start
    after, after_steps = cpu_ticks(), progress(args.runs)
    delta = [end - begin for begin, end in zip(before, after)]
    increments = {name: steps - before_steps.get(name, 0) for name, steps in after_steps.items()
                  if steps > before_steps.get(name, 0)}
    result = {"sample_seconds": elapsed, "logical_cpus": os.cpu_count(),
              "cpu_busy_percent": 100 * (sum(delta) - delta[3] - delta[4]) / sum(delta),
              "logged_step_increments": increments,
              "aggregate_logged_steps_per_second": sum(increments.values()) / elapsed,
              "memory_before": before_memory, "memory_after": memory(),
              "limitations": "Short-window CPU and logged-step throughput. Includes evaluation pauses and rollout logging quantization; not a controlled speedup benchmark."}
    gpu = Path("/usr/lib/wsl/lib/nvidia-smi")
    if gpu.exists():
        result["gpu_end_snapshot"] = subprocess.check_output([str(gpu),
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw", "--format=csv"], text=True).strip()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

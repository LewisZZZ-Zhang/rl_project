"""Execute a frozen paired-seed experiment list within one assigned Slurm GPU."""

import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from run_report_ppo import write, sha


def seconds_remaining():
    """Read the current allocation's authoritative end time before starting a run."""
    job_id = os.environ.get("SLURM_JOB_ID")
    if not job_id or not job_id.isdigit():
        raise RuntimeError("An active Slurm allocation is required")
    text = subprocess.check_output(["scontrol", "show", "job", job_id, "--oneliner"], text=True)
    match = re.search(r"\bEndTime=(\S+)", text)
    if match is None:
        raise RuntimeError("Cannot establish the allocation end time")
    return (datetime.fromisoformat(match.group(1)) - datetime.now()).total_seconds()


def run_grid(manifest_path, min_remaining):
    """Run each preregistered configuration once; refuse partial or concurrent retries."""
    manifest = json.loads(manifest_path.read_text())
    root = Path(manifest["output_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "grid.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        snapshot = root / "grid_manifest.json"
        if snapshot.exists():
            if json.loads(snapshot.read_text()) != manifest:
                raise RuntimeError("Grid manifest changed after its first execution")
        else:
            write(snapshot, manifest)
        completed = []
        for entry in manifest["runs"]:
            for source, digest in manifest.get("source_sha256", {}).items():
                if sha(source) != digest:
                    raise RuntimeError(f"Registered source changed: {source}")
            name, config_path = entry["name"], Path(entry["config"])
            if not re.fullmatch(r"F0[12]_seed110[1-5]", name):
                raise ValueError("This grid is scoped to F01/F02 seeds 1101-1105")
            if sha(config_path) != entry["config_sha256"]:
                raise RuntimeError(f"Configuration changed: {config_path}")
            config = json.loads(config_path.read_text())
            output = root / name
            if output.exists():
                result_path = output / "result.json"
                if not result_path.exists() or not json.loads(result_path.read_text()).get("complete"):
                    raise RuntimeError(f"Incomplete prior run requires explicit diagnosis: {output}")
                protocol = json.loads((output / "protocol.json").read_text())
                if any(protocol.get(k) != v for k, v in config.items()):
                    raise RuntimeError(f"Completed run protocol mismatch: {output}")
                subprocess.run([sys.executable, "scripts/audit_report_development.py", "--run", str(output)], check=True)
                completed.append(name)
                continue
            remaining = seconds_remaining()
            if remaining < min_remaining:
                write(root / "grid_status.json", dict(stage="awaiting_allocation", running=False,
                      completed=completed, next_run=name, allocation_seconds_remaining=remaining,
                      min_required_seconds=min_remaining, job_id=os.environ["SLURM_JOB_ID"]))
                return
            with (root / f"{name}.log").open("x") as log:
                process = subprocess.Popen([sys.executable, "-u", "scripts/run_report_ppo.py",
                    "--config", str(config_path), "--output", str(output)], stdout=log, stderr=subprocess.STDOUT)
                write(root / "grid_status.json", dict(stage="running", running=True, current_run=name,
                      pid=process.pid, grid_pid=os.getpid(), completed=completed,
                      job_id=os.environ["SLURM_JOB_ID"], config_sha256=entry["config_sha256"]))
                code = process.wait()
            if code:
                write(root / "grid_status.json", dict(stage="failed", running=False, current_run=name,
                      exit_code=code, completed=completed, job_id=os.environ["SLURM_JOB_ID"]))
                raise RuntimeError(f"Run failed; no automatic restart: {name}")
            subprocess.run([sys.executable, "scripts/audit_report_development.py", "--run", str(output)], check=True)
            completed.append(name)
            write(root / "grid_status.json", dict(stage="between_runs", running=True, completed=completed,
                  grid_pid=os.getpid(), job_id=os.environ["SLURM_JOB_ID"]))
        write(root / "grid_status.json", dict(stage="complete", running=False, completed=completed,
              job_id=os.environ["SLURM_JOB_ID"]))


def main():
    """Require a frozen manifest and at least three hours before a fresh seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--min-remaining-seconds", type=int, default=10800)
    args = parser.parse_args()
    if args.min_remaining_seconds < 10800:
        raise ValueError("Formal evaluation budget requires a three-hour scheduling margin")
    run_grid(args.manifest, args.min_remaining_seconds)


if __name__ == "__main__":
    main()

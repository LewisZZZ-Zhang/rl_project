"""Wait for the state ladder, re-audit its gate, then run the matched visual stage.

This WSL workstation entry point never restarts state runs or overwrites outputs.
It stops for human/agent review if all state tasks pass or any operation fails.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


LABELS = {"open_drawer": "open-drawer", "place_bowl": "place-bowl"}


def validate_gate(summary, state, visual):
    if (summary["config"] != state or summary["observed_feasible"]
            or summary["feasibility_evidence"]):
        raise ValueError("State audit does not establish the visual comparison gate")
    if (state["task"] not in LABELS or state["steps"] != 1003520
            or state["observation_mode"] != "proprio8"
            or visual["observation_mode"] != "proprio8_rgb" or visual["device"] != "cuda"):
        raise ValueError("Require a completed long state protocol and a visual CUDA protocol")
    if {k: v for k, v in state.items() if k not in ("observation_mode", "device", "fingerprint")} != {
            k: v for k, v in visual.items() if k not in ("observation_mode", "device", "fingerprint")}:
        raise ValueError("Visual protocol is not matched to the state protocol")
    for key in ("implementation_sha256", "extension_sha256", "libero_commit"):
        if state["fingerprint"][key] != visual["fingerprint"][key]:
            raise ValueError("Visual implementation differs from the frozen state implementation")


def supervisor_alive(pid, campaign):
    try:
        parts = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    except FileNotFoundError:
        return False
    if parts == [""]:
        return False
    if (not any(p.endswith("scripts/run_ladder_states.py") for p in parts)
            or "--output" not in parts
            or Path(parts[parts.index("--output") + 1]).resolve() != campaign.resolve()):
        raise RuntimeError("State supervisor PID identity changed")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision-python", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    initial = json.loads((args.campaign / "status.json").read_text())
    pid = initial["supervisor_pid"]
    configs = {}
    for label in LABELS.values():
        for mode in ("proprio", "visual"):
            path = Path(f"configs/ladder-{label}-{mode}-long.json")
            configs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / "frozen_configs.json").write_text(json.dumps(configs, indent=2))

    def record(phase, **details):
        data = dict(coordinator_pid=os.getpid(), state_supervisor_pid=pid,
                    campaign=str(args.campaign), phase=phase, updated_at=time.time(), **details)
        temp = args.output / "status.tmp"
        temp.write_text(json.dumps(data, indent=2))
        temp.replace(args.output / "status.json")

    def run(command, label):
        with (args.output / f"{label}.log").open("x") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            record(label, child_pid=process.pid, command=command)
            code = process.wait()
        if code:
            raise RuntimeError(f"{label} exited {code}; retained logs and outputs")

    try:
        while supervisor_alive(pid, args.campaign):
            record("waiting_for_state")
            time.sleep(10)
        gate = json.loads((args.campaign / "status.json").read_text())
        if gate["phase"] == "all_state_tasks_passed_need_harder_task":
            record("harder_state_task_required")
            return
        if gate["phase"] != "visual_comparison_required" or gate["task"] not in LABELS:
            raise RuntimeError(f"State ladder did not reach an eligible gate: {gate['phase']}")
        label = LABELS[gate["task"]]
        state_path = Path(f"configs/ladder-{label}-proprio-long.json")
        visual_path = Path(f"configs/ladder-{label}-visual-long.json")
        if Path(gate["state_config"]).resolve() != state_path.resolve():
            raise ValueError("Gate refers to an unexpected state configuration")
        for path, digest in configs.items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Configuration changed while waiting: {path}")
        audit_dir = args.output / "state_gate_audit"
        run([sys.executable, "scripts/summarize_ladder.py", "--runs", gate["state_runs"],
             "--config", str(state_path), "--output", str(audit_dir)], "auditing_state_gate")
        summary = json.loads((audit_dir / "summary.json").read_text())
        validate_gate(summary, json.loads(state_path.read_text()), json.loads(visual_path.read_text()))
        runs = args.output / f"{label}-visual-long"
        run(["bash", "scripts/with_wsl_gpu_rendering.sh", str(args.vision_python),
             "scripts/run_visual_pilots.py", "--config", str(visual_path), "--runs", str(runs)],
            "training_visual")
        result = args.output / "visual_results"
        run([str(args.vision_python), "scripts/summarize_ladder.py", "--runs", str(runs),
             "--config", str(visual_path), "--output", str(result)], "auditing_visual")
        record("visual_complete_needs_replay_and_report", task=gate["task"], runs=str(runs),
               summary=str(result / "summary.json"), state_summary=str(audit_dir / "summary.json"))
    except Exception as error:
        record("error", error=str(error))
        raise


if __name__ == "__main__":
    main()

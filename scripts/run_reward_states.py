"""Run the three matched state-only shaping seeds with bounded concurrency."""
import argparse
import json
from pathlib import Path
import sys

from run_visual_pilots import run_seed_jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if (config["observation_mode"] != "proprio8" or config["device"] != "cpu"
            or config["reward"] != "drawer_reach_pull_potential_v1"
            or config["seeds"] != [601, 602, 603]):
        parser.error("Expected the matched state-only shaping protocol")
    args.runs.mkdir(parents=True, exist_ok=False)
    run_seed_jobs(config, args.runs, args.jobs, lambda seed: [
        sys.executable, "-m", "rl_project.reward_state_train", "--config", str(args.config),
        "--seed", str(seed), "--output", str(args.runs / f"seed{seed}")])


if __name__ == "__main__":
    main()

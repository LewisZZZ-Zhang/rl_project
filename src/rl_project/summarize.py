"""Summarize a completed pilot without treating one seed as robust evidence."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    """Write single-run validation metrics and exploratory learning curves."""
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.run / "complete.json").exists():
        raise RuntimeError("Refusing to summarize an unfinished run as complete")
    validation = pd.read_csv(args.run / "validation.csv")
    # The last evaluation at a step is after the final optimizer update.
    last = validation.groupby("step")["evaluation"].max()
    validation = validation[validation["evaluation"] == validation["step"].map(last)]
    grouped = validation.groupby("step").agg(
        mean_return=("return", "mean"), success_rate=("success", "mean"),
        closure_distance=("closure_distance", "mean"))
    train = pd.read_csv(args.run / "progress.csv")
    manifest = json.loads((args.run / "manifest.json").read_text())
    protocol = manifest.get("environment_protocol", "v1")
    episodes = pd.concat([pd.read_csv(p, comment="#") for p in args.run.glob("train_*.monitor.csv")], ignore_index=True)
    summary = {
        "run": str(args.run), "scope": "single-seed pilot; validation only",
        "environment_protocol": protocol,
        "limitations": ("Legacy v1 has cross-episode gripper command leakage; diagnostic only"
                        if protocol == "v1" else "One training seed; no robustness or final test claim"),
        "completed": json.loads((args.run / "complete.json").read_text()),
        "training_episodes": len(episodes),
        "training_successes": int(episodes["is_success"].sum()),
        "final_validation": grouped.iloc[-1].to_dict(),
        "best_validation_success_rate": float(grouped.success_rate.max()),
        "manifest": manifest,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    grouped.to_csv(args.output / "validation_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(train["time/total_timesteps"], train["rollout/ep_rew_mean"], label="Train rolling mean")
    axes[0].plot(grouped.index, grouped.mean_return, marker="o", label="Validation")
    axes[0].set_ylabel("Episode return (original sparse reward)")
    axes[0].legend()
    axes[1].plot(grouped.index, grouped.success_rate, marker="o")
    axes[1].set_ylabel("Validation success rate")
    axes[1].set_ylim(-0.02, 1.02)
    axes[2].plot(grouped.index, grouped.closure_distance, marker="o")
    axes[2].set_ylabel("Final distance to closure threshold (m)")
    for ax in axes:
        ax.set_xlabel("Training environment steps")
        ax.grid(alpha=0.25)
    fig.suptitle(f"Exploratory PPO pilot ({protocol}) — one seed, no across-run uncertainty estimate"
                 + ("\nLegacy reset defect: diagnostic results only" if protocol == "v1" else ""))
    fig.tight_layout()
    fig.savefig(args.output / "pilot_curves.png", dpi=160)
    plt.close(fig)
    print(json.dumps({k: v for k, v in summary.items() if k != "manifest"}, indent=2))


if __name__ == "__main__":
    main()

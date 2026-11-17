"""Compare optimizer diagnostics from completed validation pilots."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


METRICS = {
    "train/approx_kl": "Approximate KL (logged estimate)",
    "train/clip_fraction": "Fraction outside PPO clip interval",
    "train/std": "Mean policy standard deviation",
    "train/explained_variance": "Value explained variance",
}


def main():
    """Export full traces and a fixed last-20-update descriptive summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    traces, summaries = [], []
    for run in args.runs:
        done = json.loads((run / "complete.json").read_text())
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest.get("environment_protocol") != "v2" or manifest["args"].get("eval_split", "validation") != "validation":
            raise ValueError("This exploratory comparison accepts only v2 validation pilots")
        frame = pd.read_csv(run / "progress.csv")
        frame = frame[["time/total_timesteps", "train/n_updates", *METRICS]].dropna()
        frame = frame.drop_duplicates("train/n_updates", keep="last").copy()
        if frame.empty:
            raise ValueError(f"No optimizer diagnostics: {run}")
        frame["run"] = run.name
        frame["learning_rate"] = manifest["ppo"]["learning_rate"]
        frame["seed"] = manifest["args"]["seed"]
        frame["completed_steps"] = done["timesteps"]
        traces.append(frame)
        tail = frame.tail(20)
        row = {"run": run.name, "learning_rate": manifest["ppo"]["learning_rate"],
               "seed": manifest["args"]["seed"], "completed_steps": done["timesteps"],
               "logged_updates": len(frame), "tail_logged_updates": len(tail)}
        for metric in METRICS:
            row[f"{metric}_tail_median"] = float(tail[metric].median())
            row[f"{metric}_tail_min"] = float(tail[metric].min())
            row[f"{metric}_tail_max"] = float(tail[metric].max())
        summaries.append(row)
    if len({row["completed_steps"] for row in summaries}) != 1:
        raise ValueError("Compare pilots at the same completed budget")
    args.output.mkdir(parents=True, exist_ok=False)
    pd.concat(traces, ignore_index=True).to_csv(args.output / "optimizer_traces.csv", index=False)
    pd.DataFrame(summaries).to_csv(args.output / "optimizer_summary.csv", index=False)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, label) in zip(axes.flat, METRICS.items()):
        for trace in traces:
            ax.plot(trace["time/total_timesteps"], trace[metric], linewidth=1,
                    label=f"lr={trace.learning_rate.iloc[0]:g}, seed={trace.seed.iloc[0]}")
        ax.set(xlabel="Logged environment steps", ylabel=label)
        ax.grid(alpha=0.25)
    axes.flat[0].legend()
    axes.flat[0].set_yscale("log")
    fig.suptitle("Completed validation pilots: descriptive diagnostics, not a causal test")
    fig.tight_layout()
    fig.savefig(args.output / "optimizer_diagnostics.png", dpi=160)
    plt.close(fig)
    (args.output / "scope.json").write_text(json.dumps({
        "runs": [str(run) for run in args.runs],
        "scope": "Exploratory validation pilots; no across-training confidence claim",
        "tail_rule": "Last 20 distinct logged optimizer update counters; chosen before generating this table",
        "limitations": "SB3 diagnostics summarize different minibatch/epoch sets; logged steps can follow the measured optimizer update. Associations do not establish failure causality.",
    }, indent=2))
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()

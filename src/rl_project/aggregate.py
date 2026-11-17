"""Produce course-required mean/std plots from a completed frozen study."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summarize_seeds(frame, metric):
    """Aggregate one value per training seed at each shared step (sample std)."""
    return frame.groupby("step")[metric].agg(["mean", "std", "count"])


def plot_band(ax, table, label):
    """Draw across-seed mean and one standard deviation, not confidence limits."""
    ax.plot(table.index, table["mean"], label=label)
    ax.fill_between(table.index, table["mean"] - table["std"], table["mean"] + table["std"], alpha=0.2)


def main():
    """Audit complete runs before generating six figures and per-seed tables."""
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study_bytes = args.study.read_bytes()
    study = json.loads(study_bytes)
    expected_hash = hashlib.sha256(study_bytes).hexdigest()
    if (study["phase"] != "confirmatory" or len(set(study["seeds"])) < 5
            or len(set(study["seeds"])) != len(study["seeds"])):
        raise ValueError("Require a frozen confirmatory study with at least five independent seeds")
    if len(study["configurations"]) != 2 or len({c["name"] for c in study["configurations"]}) != 2:
        raise ValueError("The course study requires exactly two distinct configurations")
    expected_steps = set(range(0, study["steps"] + 1, study["eval_every"])) | {study["steps"]}
    collected = {}
    for config in study["configurations"]:
        test_rows, train_rows = [], []
        for seed in study["seeds"]:
            run = args.runs / f"{config['name']}_seed{seed}"
            done = json.loads((run / "complete.json").read_text())
            manifest = json.loads((run / "manifest.json").read_text())
            if manifest.get("study_sha256") != expected_hash or "resume" in manifest:
                raise ValueError(f"Study mismatch or non-independent run: {run}")
            if manifest["args"]["seed"] != seed or manifest["ppo"]["learning_rate"] != config["learning_rate"]:
                raise ValueError(f"Seed/config mismatch: {run}")
            if done["timesteps"] != study["steps"]:
                raise ValueError(f"Incomplete or unequal budget: {run}")
            raw = pd.read_csv(run / "test.csv")
            latest = raw.groupby("step")["evaluation"].max()
            raw = raw[raw.evaluation == raw.step.map(latest)]
            sizes = raw.groupby("step").size()
            if not sizes.eq(study["eval_episodes"]).all():
                raise ValueError(f"Incomplete test checkpoint: {run}")
            if set(sizes.index) != expected_steps:
                raise ValueError(f"Missing or unexpected test checkpoint: {run}")
            for _, checkpoint in raw.groupby("step"):
                if sorted(checkpoint.initial_state_id) != study["test_state_ids"]:
                    raise ValueError(f"Test initial-state coverage mismatch: {run}")
            per_seed = raw.groupby("step", as_index=False).agg(
                test_return=("return", "mean"), success_rate=("success", "mean"),
                closure_distance=("closure_distance", "mean"))
            per_seed["seed"] = seed
            test_rows.append(per_seed)
            progress = pd.read_csv(run / "progress.csv")
            training = progress[["time/total_timesteps", "rollout/ep_rew_mean"]].dropna().copy()
            training.columns = ["step", "training_return"]
            training = training.drop_duplicates("step", keep="last")
            training["seed"] = seed
            train_rows.append(training)
        tests, trains = pd.concat(test_rows), pd.concat(train_rows)
        if not tests.groupby("step").seed.nunique().eq(len(study["seeds"])).all():
            raise ValueError("Test checkpoints do not align across seeds")
        shared = trains.groupby("step").seed.nunique()
        trains = trains[trains.step.isin(shared[shared == len(study["seeds"])].index)]
        collected[config["name"]] = (tests, trains)
    args.output.mkdir(parents=True, exist_ok=True)
    final_rows = []
    for name, (tests, trains) in collected.items():
        tests.to_csv(args.output / f"{name}_per_seed_test.csv", index=False)
        trains.to_csv(args.output / f"{name}_per_seed_train.csv", index=False)
        final = tests[tests.step == study["steps"]].copy()
        final["configuration"] = name
        final_rows.append(final)
        for metric, ylabel in (("reward", "Episode return"), ("success_rate", "Test success rate"),
                               ("closure_distance", "Final distance to closure threshold (m)")):
            fig, ax = plt.subplots(figsize=(7, 4.5))
            if metric == "reward":
                plot_band(ax, summarize_seeds(trains, "training_return"), "Training rolling mean")
                plot_band(ax, summarize_seeds(tests, "test_return"), "Held-out test")
                ax.legend()
            else:
                plot_band(ax, summarize_seeds(tests, metric), "Held-out test")
            ax.set(xlabel="Environment steps", ylabel=ylabel,
                   title=f"{name}: mean ± sample SD over {len(study['seeds'])} training seeds")
            ax.grid(alpha=0.25)
            fig.tight_layout()
            fig.savefig(args.output / f"{name}_{metric}.png", dpi=180)
            plt.close(fig)
    finals = pd.concat(final_rows)
    finals.to_csv(args.output / "final_per_seed.csv", index=False)
    finals.groupby("configuration")[["test_return", "success_rate", "closure_distance"]].agg(["mean", "std"]).to_csv(args.output / "final_mean_std.csv")
    (args.output / "study.json").write_bytes(study_bytes)
    print(f"Saved six figures and seed-level evidence to {args.output}")


if __name__ == "__main__":
    main()

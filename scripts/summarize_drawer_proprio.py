"""Audit and summarize completed robot-only drawer pilots on validation states."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from rl_project.paths import ROOT, TASK
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd


def summarize(config_path, runs, output):
    """Require every planned run and report final checkpoints, never validation peaks."""
    content = config_path.read_bytes()
    config = json.loads(content)
    if config["task"] != TASK or config["observation_mode"] != "proprio8":
        raise ValueError("Require the robot-only drawer task")
    status = json.loads((runs / "status.json").read_text())
    if status["active"] or status["exit_codes"] != {f"seed{s}": 0 for s in config["seeds"]}:
        raise ValueError("All planned runs must complete with successful exit codes")
    finals, curves, evidence, audits = [], [], [], []
    for seed in config["seeds"]:
        run = runs / f"seed{seed}"
        manifest = json.loads((run / "manifest.json").read_text())
        complete = json.loads((run / "complete.json").read_text())
        if (manifest["config"] != config or manifest["config_sha256"] != hashlib.sha256(content).hexdigest()
                or manifest["seed"] != seed or manifest["observation_dim"] != 8 or manifest["test_evaluated"]
                or complete["timesteps"] != config["steps"] or manifest["ppo"]["seed"] != seed
                or manifest["ppo"]["learning_rate"] != config["learning_rate"]):
            raise ValueError(f"Run does not match the frozen pilot: {run}")
        inherited = hashlib.sha256()
        for name in ("__init__.py", "paths.py", "env.py", "train.py"):
            inherited.update(name.encode() + b"\0")
            inherited.update((run / "source" / name).read_bytes())
        if inherited.hexdigest() != config["fingerprint"]["implementation_sha256"]:
            raise ValueError("Inherited source mismatch")
        for name, digest in config["fingerprint"]["extension_sha256"].items():
            if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Extension source mismatch: {name}")
        validation = pd.read_csv(run / "validation.csv")
        for _, episodes in validation.groupby("evaluation"):
            if (len(episodes) != 10 or sorted(episodes.initial_state_id.tolist()) != config["eval_state_ids"]
                    or episodes.step.nunique() != 1):
                raise ValueError("Missing or duplicated evaluation states")
        expected = {0, config["steps"], *range(config["eval_every"], config["steps"] + 1, config["eval_every"])}
        if set(validation.step) != expected or validation.isna().any().any():
            raise ValueError("Incomplete validation checkpoints")
        if not ((validation["return"] == validation.success) & validation.success.isin([0, 1])).all():
            raise ValueError("Sparse reward and success disagree")
        latest = validation.groupby("step").evaluation.max()
        validation = validation[validation.evaluation == validation.step.map(latest)]
        curve = validation.groupby("step").agg(success_rate=("success", "mean"),
                                                mean_return=("return", "mean"),
                                                closure_distance=("closure_distance", "mean"))
        curve["seed"] = seed
        curves.append(curve.reset_index())
        train_files = [run / f"train_{i}.monitor.csv" for i in range(config["envs"])]
        train = pd.concat([pd.read_csv(p, comment="#") for p in train_files], ignore_index=True)
        progress = pd.read_csv(run / "progress.csv")
        positive = progress.loc[progress.get("rollout/success_rate", pd.Series(dtype=float)) > 0,
                                "time/total_timesteps"].dropna()
        final = curve.loc[config["steps"]].to_dict()
        final.update(seed=seed, steps=config["steps"], training_episodes=len(train),
                     training_successes=int(train.is_success.sum()),
                     first_positive_training_log_step=int(positive.iloc[0]) if len(positive) else None)
        finals.append(final)
        raw_files = [run / name for name in ("manifest.json", "complete.json", "progress.csv", "validation.csv")]
        raw_files += train_files + sorted((run / "source").glob("*.py"))
        audits.append({"seed": seed,
                       "evidence_sha256": {str(p.relative_to(run)): hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_files},
                       "local_checkpoint_sha256": {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                                                   for name in ("final_model.zip", "final_vecnormalize.pkl")}})
        evidence.extend((p, str(p.relative_to(runs))) for p in raw_files)
    output.mkdir(parents=True, exist_ok=False)
    finals = pd.DataFrame(finals)
    curves = pd.concat(curves, ignore_index=True)
    finals.to_csv(output / "final_per_seed.csv", index=False)
    curves.to_csv(output / "validation_curves.csv", index=False)
    summary = {"scope": "exploratory robot-only drawer pilots; validation only; no test selection",
               "seeds": config["seeds"], "steps_per_seed": config["steps"],
               "final_success_mean": float(finals.success_rate.mean()),
               "final_success_sample_sd": float(finals.success_rate.std(ddof=1)),
               "final_closure_distance_mean": float(finals.closure_distance.mean()),
               "final_closure_distance_sample_sd": float(finals.closure_distance.std(ddof=1)),
               "training_episodes": int(finals.training_episodes.sum()),
               "training_successes": int(finals.training_successes.sum()),
               "limitations": "Three seeds, fixed scene, partial observability; no visual perception or generalization claim. First positive log step is an upper bound, not the exact first successful transition."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "config.json").write_bytes(content)
    with zipfile.ZipFile(output / "evidence.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audit.json", json.dumps(audits, indent=2))
        archive.writestr("config.json", content)
        archive.write(runs / "status.json", "status.json")
        for path, name in evidence:
            archive.write(path, name)
    plot_curves(curves, output / "pilot_curves.png")
    print(json.dumps(summary, indent=2))


def plot_curves(curves, output):
    """Render per-seed curves with readable ticks at the full 200k-step budget."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, label in zip(axes, ("success_rate", "closure_distance"),
                                 ("Validation success rate", "Final distance to closure threshold (m)")):
        for seed, rows in curves.groupby("seed"):
            ax.plot(rows.step, rows[metric], marker="o", label=f"seed {seed}", alpha=0.8)
        ax.set(xlabel="Training environment steps", ylabel=label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(alpha=0.25)
        ax.legend()
    axes[0].set_ylim(-0.02, 1.02)
    fig.suptitle("Simple drawer closing: PPO with 8D robot state only")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    """Export an audited result directory without overwriting previous evidence."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/drawer-proprio-pilot.json")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.config, args.runs, args.output)


if __name__ == "__main__":
    main()

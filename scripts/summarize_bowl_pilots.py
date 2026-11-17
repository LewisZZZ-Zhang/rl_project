"""Audit completed robot-only pilots and export validation-only evidence."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from rl_project.paths import ROOT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def summarize(config_path, runs, output):
    """Reject incomplete/mismatched runs before computing across-seed statistics."""
    content = config_path.read_bytes()
    config = json.loads(content)
    if config["observation_mode"] != "proprio8" or config["observation_dim"] != 8:
        raise ValueError("This summary is for the robot-only baseline")
    status = json.loads((runs / "status.json").read_text())
    expected_runs = {f"seed{seed}" for seed in config["seeds"]}
    if status["active"] or status["exit_codes"] != {name: 0 for name in expected_runs}:
        raise ValueError("Every planned child must exit successfully")
    finals, curves, evidence, audits = [], [], [], []
    for seed in config["seeds"]:
        run = runs / f"seed{seed}"
        manifest = json.loads((run / "manifest.json").read_text())
        complete = json.loads((run / "complete.json").read_text())
        if (manifest["config"] != config or manifest["config_sha256"] != hashlib.sha256(content).hexdigest()
                or manifest["seed"] != seed or manifest["test_evaluated"]
                or manifest["observation_dim"] != 8 or complete["timesteps"] != config["steps"]):
            raise ValueError(f"Run/config mismatch: {run}")
        for key, value in {"seed": seed, "device": "cpu", "learning_rate": config["learning_rate"],
                           "n_steps": 256, "batch_size": 256, "n_epochs": 10}.items():
            if manifest["ppo"][key] != value:
                raise ValueError(f"PPO parameter mismatch: {key}")
        inherited = hashlib.sha256()
        for name in ("__init__.py", "paths.py", "env.py", "train.py"):
            inherited.update(name.encode() + b"\0")
            inherited.update((run / "source" / name).read_bytes())
        if inherited.hexdigest() != config["fingerprint"]["implementation_sha256"]:
            raise ValueError("Inherited source fingerprint mismatch")
        for name, expected in config["fingerprint"]["extension_sha256"].items():
            if hashlib.sha256((run / "source" / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Extension source fingerprint mismatch: {name}")
        validation = pd.read_csv(run / "validation.csv")
        for evaluation, episodes in validation.groupby("evaluation"):
            if (len(episodes) != 10 or sorted(episodes.initial_state_id.tolist()) != config["eval_state_ids"]
                    or episodes.step.nunique() != 1):
                raise ValueError(f"Incomplete validation states: {run}, {evaluation}")
        if not ((validation["return"] == validation.success) & validation.success.isin([0, 1])).all():
            raise ValueError("Sparse reward semantics violated")
        final_step = config["steps"]
        expected_steps = {0, final_step, *range(config["eval_every"], final_step + 1, config["eval_every"])}
        if set(validation.step) != expected_steps:
            raise ValueError("Missing or unexpected validation checkpoints")
        # Keep the evaluation after the final optimizer update, not before it.
        evaluation_ids = validation.groupby("step").evaluation.max()
        validation = validation[validation.evaluation == validation.step.map(evaluation_ids)].copy()
        validation["ever_grasped"] = validation.ever_grasped.astype(str).str.lower().map({"true": 1, "false": 0})
        if validation.isna().any().any():
            raise ValueError("Missing validation fields")
        curve = validation.groupby("step").agg(
            success_rate=("success", "mean"), mean_return=("return", "mean"),
            mean_length=("length", "mean"), bowl_target_distance=("bowl_target_distance", "mean"),
            max_bowl_lift=("max_bowl_lift", "mean"), grasp_rate=("ever_grasped", "mean"))
        curve["seed"] = seed
        curves.append(curve.reset_index())
        train_files = [run / f"train_{i}.monitor.csv" for i in range(config["envs"])]
        train = pd.concat([pd.read_csv(path, comment="#") for path in train_files], ignore_index=True)
        final = curve.loc[final_step].to_dict()
        final.update(seed=seed, steps=final_step, training_episodes=len(train),
                     training_successes=int(train.is_success.sum()),
                     training_grasp_episodes=int(train.ever_grasped.sum()),
                     training_lift_over_2cm_episodes=int((train.max_bowl_lift > 0.02).sum()))
        finals.append(final)
        raw_files = [run / name for name in ("manifest.json", "complete.json", "validation.csv", "progress.csv")]
        raw_files += train_files + sorted((run / "source").glob("*.py"))
        model_hashes = {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                        for name in ("final_model.zip", "final_vecnormalize.pkl")}
        hashes = {str(path.relative_to(run)): hashlib.sha256(path.read_bytes()).hexdigest() for path in raw_files}
        audits.append({"seed": seed, "evidence_sha256": hashes, "local_model_sha256": model_hashes})
        evidence.extend((path, str(path.relative_to(runs))) for path in raw_files)
    output.mkdir(parents=True, exist_ok=False)
    final_frame = pd.DataFrame(finals)
    curve_frame = pd.concat(curves, ignore_index=True)
    final_frame.to_csv(output / "final_per_seed.csv", index=False)
    curve_frame.to_csv(output / "validation_curves.csv", index=False)
    metrics = ["success_rate", "bowl_target_distance", "max_bowl_lift", "grasp_rate"]
    summary = {"scope": "three training seeds; exploratory validation only; no test evaluation",
               "steps_per_seed": config["steps"], "observation_mode": "proprio8",
               "final_across_seeds": {key: {"mean": float(final_frame[key].mean()),
                                            "sample_sd": float(final_frame[key].std(ddof=1))} for key in metrics},
               "training_episodes": int(final_frame.training_episodes.sum()),
               "training_successes": int(final_frame.training_successes.sum()),
               "training_grasp_episodes": int(final_frame.training_grasp_episodes.sum()),
               "training_lift_over_2cm_episodes": int(final_frame.training_lift_over_2cm_episodes.sum()),
               "limitations": "Short budget, sparse rewards and partial observability are confounded; no causal claim that vision alone fixes failure. Diagnostics use completed episodes only."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (output / "config.json").write_bytes(content)
    with zipfile.ZipFile(output / "evidence.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audit.json", json.dumps(audits, indent=2))
        archive.writestr("config.json", content)
        archive.write(runs / "status.json", "status.json")
        for path, name in evidence:
            archive.write(path, name)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    labels = ["Validation success rate", "Final bowl-to-region-center distance (m)",
              "Episode maximum lift, mean over validation (m)", "Validation episodes with two-finger contact"]
    for ax, metric, label in zip(axes.flat, metrics, labels):
        for seed, rows in curve_frame.groupby("seed"):
            ax.plot(rows.step, rows[metric], marker="o", label=f"seed {seed}", alpha=0.8)
        ax.set(xlabel="Training environment steps", ylabel=label)
        if metric in ("success_rate", "grasp_rate"):
            ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Robot-only 8D PPO: sparse bowl placement, validation pilots")
    fig.tight_layout()
    fig.savefig(output / "pilot_curves.png", dpi=160)
    plt.close(fig)
    print(json.dumps(summary, indent=2))


def main():
    """Read frozen pilot settings and write a new, independently auditable summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/bowl-proprio-pilot.json")
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.config, args.runs, args.output)


if __name__ == "__main__":
    main()

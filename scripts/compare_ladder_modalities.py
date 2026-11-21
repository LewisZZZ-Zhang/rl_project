"""Audit and compare all matched final state/visual policies, never best seeds."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics


def validate_pair(state, visual):
    """Require matched task, seeds, budget, and runtime provenance while allowing the declared state/vision differences."""
    if len(state["seeds"]) != 3 or len(set(state["seeds"])) != 3:
        raise ValueError("Require all three unique paired seeds")
    if (state["observation_mode"] != "proprio8" or visual["observation_mode"] != "proprio8_rgb"
            or state["observation_dim"] != 8 or visual["observation_dim"] != 8):
        raise ValueError("Require eight robot sensors in both modalities")
    exceptions = {"observation_mode", "device", "fingerprint",
                  "source_config", "source_config_sha256", "source_fingerprint"}
    if {k: v for k, v in state.items() if k not in exceptions} != {
            k: v for k, v in visual.items() if k not in exceptions}:
        raise ValueError("Task, seeds, budget, reward or other protocol fields are not matched")
    a, b = state["fingerprint"], visual["fingerprint"]
    for key in ("implementation_sha256", "extension_sha256", "libero_commit"):
        if a[key] != b[key]:
            raise ValueError("Implementation fingerprints differ")
    versions_a, versions_b = dict(a["runtime_versions"]), dict(b["runtime_versions"])
    torch_a, torch_b = versions_a.pop("torch"), versions_b.pop("torch")
    if versions_a != versions_b or torch_a.split("+")[0] != torch_b.split("+")[0]:
        raise ValueError("Runtime versions differ beyond CPU/CUDA torch builds")


def collapse_curves(curves):
    """At a shared step, retain the latest evaluation, not the highest score."""
    latest = {}
    for row in curves:
        key = row["seed"], row["step"]
        if key not in latest or row["evaluation"] > latest[key]["evaluation"]:
            latest[key] = row
    return latest


def pair_outcomes(state, visual):
    """Join identical seed/state keys with binary successes and return per-state visual-minus-state differences."""
    if state.keys() != visual.keys():
        raise ValueError("Final seed/initial-state pairs differ")
    if any(v not in (0.0, 1.0) for v in [*state.values(), *visual.values()]):
        raise ValueError("Success must be binary")
    return [{"seed": seed, "initial_state_id": initial, "state_success": state[(seed, initial)],
             "visual_success": visual[(seed, initial)],
             "visual_minus_state": visual[(seed, initial)] - state[(seed, initial)]}
            for seed, initial in sorted(state)]


def final_outcomes(runs, seeds):
    """Read each seed last validation evaluation and return unique seed/state success outcomes."""
    outcomes = {}
    for seed in seeds:
        rows = list(csv.DictReader((runs / f"seed{seed}" / "validation.csv").open()))
        last = max(int(r["evaluation"]) for r in rows)
        for row in rows:
            if int(row["evaluation"]) == last:
                key = seed, int(row["initial_state_id"])
                if key in outcomes:
                    raise ValueError("Duplicate final seed/state pair")
                outcomes[key] = float(row["success"])
    return outcomes


def plot_comparison(summaries, curves, output):
    """Save state-versus-visual learning curves and paired final scores for the audited task."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    seeds = summaries["state"]["config"]["seeds"]
    for mode, style in (("state", "--"), ("visual", "-")):
        points = collapse_curves(curves[mode])
        steps = sorted({step for _, step in points})
        rates = [[100 * points[(seed, step)]["success_rate"] for seed in seeds] for step in steps]
        means, deviations = [statistics.mean(r) for r in rates], [statistics.stdev(r) for r in rates]
        line, = axes[0].plot(steps, means, style, label=mode + " mean")
        axes[0].fill_between(steps, [m - d for m, d in zip(means, deviations)],
                            [m + d for m, d in zip(means, deviations)], color=line.get_color(), alpha=.15)
    for index, seed in enumerate(seeds):
        rates = [100 * next(s["success_rate"] for s in summaries[mode]["seeds"] if s["seed"] == seed)
                 for mode in ("state", "visual")]
        offset = (index - (len(seeds) - 1) / 2) * .04
        axes[1].plot([offset, 1 + offset], rates, "o-", label=f"seed {seed}")
    axes[0].set_xlabel("Training transitions")
    axes[0].set_title("Scheduled validation; mean +/- sample SD")
    axes[0].xaxis.set_major_locator(MaxNLocator(4))
    axes[1].set_xticks([0, 1], ["8D state", "8D state + RGB"])
    axes[1].set_title("All matched final checkpoints")
    for axis in axes:
        axis.set_ylim(-3, 103)
        axis.set_ylabel("Validation success (%)")
        axis.grid(alpha=.2)
        axis.legend(fontsize=8)
    fig.suptitle(summaries["state"]["config"]["task"])
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    """Audit matched final state/visual runs and save aggregate results, all paired episodes, and comparison plots."""
    parser = argparse.ArgumentParser()
    for mode in ("state", "visual"):
        parser.add_argument(f"--{mode}-runs", type=Path, required=True)
        parser.add_argument(f"--{mode}-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    configs = {mode: json.loads(getattr(args, f"{mode}_config").read_text()) for mode in ("state", "visual")}
    validate_pair(configs["state"], configs["visual"])
    for mode in configs:
        status = json.loads((getattr(args, f"{mode}_runs") / "status.json").read_text())
        if (status["active"] or set(status["exit_codes"]) != {f"seed{s}" for s in configs[mode]["seeds"]}
                or any(status["exit_codes"].values())):
            raise ValueError(f"{mode} runs have not all completed successfully")
    # Import the established audit only after rejecting unfinished experiments.
    from summarize_ladder import audit
    summaries, curves, provenance = {}, {}, {}
    for mode in configs:
        runs, config_path = getattr(args, f"{mode}_runs"), getattr(args, f"{mode}_config")
        summaries[mode], curves[mode], artifacts = audit(runs, config_path)
        provenance[mode] = {"runs": str(runs), "config_path": str(config_path),
            "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
            "files": {str(p.relative_to(runs)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in [runs / "status.json", *artifacts]}}
    seeds = configs["state"]["seeds"]
    paired = pair_outcomes(final_outcomes(args.state_runs, seeds), final_outcomes(args.visual_runs, seeds))
    per_seed = []
    for seed in seeds:
        group = [r for r in paired if r["seed"] == seed]
        per_seed.append({"seed": seed, "state_success_rate": statistics.mean(r["state_success"] for r in group),
                         "visual_success_rate": statistics.mean(r["visual_success"] for r in group),
                         "difference_percentage_points": 100 * statistics.mean(r["visual_minus_state"] for r in group)})
    differences = [s["difference_percentage_points"] for s in per_seed]
    comparison = {"task": configs["state"]["task"], "steps_per_seed": configs["state"]["steps"],
        "paired_seeds": per_seed, "mean_difference_percentage_points": statistics.mean(differences),
        "sample_std_difference_percentage_points": statistics.stdev(differences),
        "selection": "all fixed-budget final checkpoints", "test_evaluated": False,
        "limits": "Three exploratory matched seeds and ten validation states each. Images, encoder capacity "
                  "and CPU/CUDA execution differ; this is not a proof of observability limits or a pure dimension ablation."}
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, value in [("comparison.json", comparison), ("provenance.json", provenance),
                            *[(f"{mode}_summary.json", summary) for mode, summary in summaries.items()]]:
        (args.output / filename).write_text(json.dumps(value, indent=2) + "\n")
    with (args.output / "paired_episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0])); writer.writeheader(); writer.writerows(paired)
    plot_comparison(summaries, curves, args.output / "comparison.png")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()

"""Plot only complete, audited five-seed conditions from the frozen protocol."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows, metric):
    """Equal seed weight; leave missing bins blank instead of pooling episodes."""
    result = []
    for steps in sorted({r["steps"] for r in rows}):
        samples = [r for r in rows if r["steps"] == steps]
        values = [r[metric] for r in samples if r[metric] is not None]
        assert len(samples) == 5 and len({r["seed"] for r in samples}) == 5
        result.append(dict(steps=steps, n=len(values),
                           mean=float(np.mean(values)) if len(values) == 5 else None,
                           std=float(np.std(values, ddof=1)) if len(values) == 5 else None))
    return result


def csvfile(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(condition, protocol, config_dir="formal", output_dir="formal_v1"):
    group, task = condition.split("-")
    spec = protocol["tasks"][task]
    endpoint = spec["total_timesteps"]
    width = protocol["figure_training_bin_steps"]
    edges = list(range(width, endpoint, width)) + [endpoint]
    training, updates, evaluation, sources = [], [], [], []
    for seed in protocol["seeds"]:
        folder = ROOT / "outputs" / output_dir / f"{group.lower()}_{task}_seed{seed}"
        audit = load(folder / "artifact_audit.json")
        assert audit["passed"] and audit["protocol_sha256"] == digest(ROOT / "configs" / config_dir / "protocol.json")
        assert audit["training_steps"] == endpoint and audit["evaluation_episodes"] == 200
        files = [folder / x for x in ["manifest.json", "artifact_audit.json", "episodes.jsonl", "optimizer_updates.jsonl"]]
        episodes = [json.loads(line) for line in files[2].read_text().splitlines()]
        assert all(0 < e["steps"] <= endpoint and e["initial_state_id"] in range(30) for e in episodes)
        left = 0
        for right in edges:
            bucket = [e["r"] for e in episodes if left < e["steps"] <= right]
            training.append(dict(seed=seed, bin_start=left, steps=right, episodes=len(bucket),
                                 mean_return=float(np.mean(bucket)) if bucket else None))
            left = right
        opt = [json.loads(line) for line in files[3].read_text().splitlines()]
        assert [r["steps"] for r in opt] == list(range(4096, endpoint + 1, 4096))
        for r in opt:
            m = r["metrics"]
            assert np.isfinite(m["train/approx_kl"]) and m["train/approx_kl"] >= 0
            assert 0 <= m["train/clip_fraction"] <= 1
            assert m["train/clip_range"] == protocol["groups"][group]
            updates.append(dict(seed=seed, steps=r["steps"], approx_kl=m["train/approx_kl"], clip_fraction=m["train/clip_fraction"]))
        for step in spec["evaluation_steps"]:
            path = folder / f"step{step}/evaluation/summary.json"
            ev = load(path)
            assert ev["complete"] and ev["completed_episodes"] == 50
            assert ev["frozen_policy_verified"] and ev["frozen_normalization_verified"]
            assert [e["initial_state_id"] for e in ev["episodes"]] == list(range(50))
            assert np.isclose(ev["mean_return"], np.mean([e["return_value"] for e in ev["episodes"]]))
            evaluation.append(dict(seed=seed, steps=step, mean_return=ev["mean_return"], success_rate=ev["success_rate"],
                                   train_return=ev["groups"]["train"]["mean_return"], heldout_return=ev["groups"]["heldout"]["mean_return"]))
            files.append(path)
        sources.extend(dict(path=str(p.relative_to(ROOT)), sha256=digest(p)) for p in files)
    return dict(id=condition, endpoint=endpoint, clip=protocol["groups"][group],
                training=training, updates=updates, evaluation=evaluation, sources=sources,
                curves={"training_return": aggregate(training, "mean_return"),
                        "evaluation_return": aggregate(evaluation, "mean_return"),
                        "approx_kl": aggregate(updates, "approx_kl"),
                        "clip_fraction": aggregate(updates, "clip_fraction")})


def curve(ax, points, label, color, scale=1, evaluation=False):
    x = np.array([p["steps"] / 1000 for p in points])
    mean = np.array([np.nan if p["mean"] is None else p["mean"] * scale for p in points])
    std = np.array([np.nan if p["std"] is None else p["std"] * scale for p in points])
    ax.plot(x, mean, label=label, color=color, lw=1.5, marker="o" if evaluation else None,
            markersize=4, linestyle="--" if evaluation else "-")
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=.17)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--combined',action='store_true');parser.add_argument('--expanded',action='store_true');parser.add_argument('--eightclip',action='store_true');args=parser.parse_args()
    protocol = load(ROOT / "configs/formal/protocol.json")
    if args.combined:protocol['groups']={'Z':.01,**protocol['groups'],'D':1.0}
    if args.expanded:protocol['groups']={'Z':.01,'F':.05,'A':.1,'B':.2,'C':.3,'E':.5,'D':1.0}
    if args.eightclip:protocol['groups']={'Z':.01,'G':.025,'F':.05,'A':.1,'B':.2,'C':.3,'E':.5,'D':1.0}
    out = ROOT / ('outputs/formal_eightclip_figures' if args.eightclip else 'outputs/formal_expanded_figures' if args.expanded else 'outputs/formal_combined_figures' if args.combined else 'outputs/formal_figures')
    out.mkdir(exist_ok=True)
    ready = []
    for group in protocol['groups']:
        source='formal_lowmid' if group=='G' else 'formal_midclip' if group in ['E','F'] else 'formal_extreme' if group in ['Z','D'] else 'formal'
        actual=load(ROOT / 'configs' / source / 'protocol.json')
        for task in protocol['tasks']:
            ready.append(collect(f'{group}-{task}',actual,source,source+'_v1'))
    entries = []
    for run in ready:
        folder = out / run["id"]
        folder.mkdir(exist_ok=True)
        for name in ["training", "updates", "evaluation"]:
            csvfile(folder / f"{name}_per_seed.csv", run[name])
        for name, values in run["curves"].items():
            csvfile(folder / f"{name}_aggregate.csv", values)
        (folder / "data.json").write_text(json.dumps(run, indent=2) + "\n")
        for kind, title, ylabel in [("return", "Training and evaluation reward", "Mean undiscounted episode return"),
                                    ("kl", "Approximate KL", "Approximate KL (dimensionless)"),
                                    ("clip", "Clip fraction", "Ratios outside clipping interval (%)")]:
            fig, ax = plt.subplots(figsize=(8, 5.2))
            if kind == "return":
                curve(ax, run["curves"]["training_return"], "Training (IDs 0-29)", "#2673a6")
                curve(ax, run["curves"]["evaluation_return"], "Frozen-policy evaluation (IDs 0-49)", "#c6642a", evaluation=True)
                footer = "Training: 16,384-step bins; final bin may be shorter. Evaluation: four fixed checkpoints, 50 episodes each.\nDashed line connects measured evaluation points; no extra samples or extrapolation."
            else:
                metric = "approx_kl" if kind == "kl" else "clip_fraction"
                curve(ax, run["curves"][metric], "Optimizer diagnostics", "#2673a6", scale=1 if kind == "kl" else 100)
                footer = ("KL: mean minibatch estimate in the final epoch; computed before each minibatch update." if kind == "kl" else "Clip fraction: mean over all minibatches and epochs; not the fraction of zero gradients.")
                footer += "\nEvery PPO update is aligned to its actual rollout endpoint, including the final update; no smoothing."
            ax.set(title=f"{run['id']} | clip={run['clip']} | {title}", xlabel="Environment steps (thousands)", ylabel=ylabel,
                   xlim=(0, run["endpoint"] / 1000 * 1.02))
            ax.grid(alpha=.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=9)
            # Leave mean +/- SD untruncated; it is not a bounded confidence interval.
            fig.text(.5, .025, "n=5 independent training seeds; shading: sample SD (ddof=1), not a confidence interval.\n" + footer,
                     ha="center", fontsize=7.5)
            fig.tight_layout(rect=(0, .12, 1, 1))
            for ext in ["png", "pdf"]:
                fig.savefig(folder / f"{kind}.{ext}", dpi=180)
            plt.close(fig)
            entries.append(dict(id=f"{run['id']}-{kind}", path=str((folder / f"{kind}.png").relative_to(ROOT)),
                                pdf=str((folder / f"{kind}.pdf").relative_to(ROOT)), data=str((folder / "data.json").relative_to(ROOT)),
                                status="已完成：5seed mean±sample std", caption="5个独立训练seed；阴影为样本标准差（ddof=1），不是置信区间。"))
    manifest = dict(protocols_sha256={name:digest(ROOT / "configs" / name / "protocol.json") for name in (["formal","formal_extreme","formal_midclip","formal_lowmid"] if args.eightclip else ["formal","formal_extreme","formal_midclip"] if args.expanded else ["formal","formal_extreme"] if args.combined else ["formal"])}, figure_count=len(entries),
                    conditions=[r["id"] for r in ready], n=5, std_ddof=1, training_bin_steps=16384, figures=entries)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(conditions=manifest["conditions"], figures=len(entries))))


if __name__ == "__main__":
    main()

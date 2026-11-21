"""Combine the four audited drawer experiments into a paired factorial analysis."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

from compare_drawer_rewards import read_group
from compare_ladder_modalities import validate_pair


GROUPS = ("state_sparse", "visual_sparse", "state_shaped", "visual_shaped")


def main():
    """Validate four matched drawer conditions and save the paired state/vision by sparse/shaped factorial comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in GROUPS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    configs, results, provenance = {}, {}, {}
    for name in GROUPS:
        directory = getattr(args, name)
        configs[name], results[name] = read_group(directory, name.endswith("shaped"))
        provenance[name] = {file: hashlib.sha256((directory / file).read_bytes()).hexdigest()
                            for file in ("summary.json", "evidence.zip")}
    for mode in ("state", "visual"):
        sparse, shaped = configs[mode + "_sparse"], configs[mode + "_shaped"]
        ignored = {"reward", "reward_source_sha256", "trainer_source_sha256",
                   "source_config", "source_config_sha256", "source_fingerprint"}
        if {k: v for k, v in sparse.items() if k not in ignored} != {
                k: v for k, v in shaped.items() if k not in ignored}:
            raise ValueError("Reward arms differ in other settings")
        for seed in sparse["seeds"]:
            if results[mode + "_sparse"][seed]["ppo"] != results[mode + "_shaped"][seed]["ppo"]:
                raise ValueError("PPO parameters differ between reward arms")
    for reward in ("sparse", "shaped"):
        state = {k: v for k, v in configs["state_" + reward].items() if k != "trainer_source_sha256"}
        validate_pair(state, configs["visual_" + reward])
    seeds = configs["state_sparse"]["seeds"]
    paired, rows = [], []
    for seed in seeds:
        rates = {name: statistics.mean(results[name][seed]["final"].values()) for name in GROUPS}
        interaction = 100 * (rates["visual_shaped"] - rates["state_shaped"]
                            - rates["visual_sparse"] + rates["state_sparse"])
        rows.append(dict(seed=seed, **rates, interaction_pp=interaction))
        for initial in configs["state_sparse"]["eval_state_ids"]:
            paired.append(dict(seed=seed, initial_state_id=initial,
                               **{name: results[name][seed]["final"][initial] for name in GROUPS}))
    summary = dict(seeds=rows,
                   mean_interaction_pp=statistics.mean(r["interaction_pp"] for r in rows),
                   sample_sd_interaction_pp=statistics.stdev(r["interaction_pp"] for r in rows),
                   provenance=provenance,
                   limits="Exploratory three-seed validation comparison. Visual arms also change encoder "
                          "capacity and CPU/CUDA execution. Shaping supplies geometry and denser feedback.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "matrix.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)

    import rl_project
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for index, row in enumerate(rows):
        offset = (index - 1) * 0.08
        ax.scatter([i + offset for i in range(4)], [100 * row[name] for name in GROUPS],
                   label=f"seed {row['seed']}", s=50)
    ax.set_xticks(range(4), ["8D\nSparse", "8D + RGB\nSparse", "8D\nShaped", "8D + RGB\nShaped"])
    ax.set_ylim(-5, 105)
    ax.set_ylabel("Final validation success (%)")
    ax.set_title("Open drawer: all final policies, 1,003,520 steps per seed")
    ax.grid(axis="y", alpha=.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "matrix.png", dpi=160)
    plt.close(fig)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

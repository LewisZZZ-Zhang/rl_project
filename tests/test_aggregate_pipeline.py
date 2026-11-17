"""Synthetic fixtures test reporting only; none are research observations."""

import hashlib
import json
import math
import sys

import pandas as pd
import pytest

from rl_project.aggregate import main


def build_synthetic_study(root):
    """Create explicitly synthetic five-seed records with known statistics."""
    study = {"phase": "confirmatory", "steps": 1024, "eval_every": 1024,
             "eval_episodes": 2, "test_state_ids": [40, 41], "seeds": [101, 102, 103, 104, 105],
             "configurations": [{"name": "A", "learning_rate": 0.0003}, {"name": "B", "learning_rate": 0.001}]}
    path = root / "synthetic_study.json"
    path.write_text(json.dumps(study))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    runs = root / "synthetic_runs"
    for config in study["configurations"]:
        for index, seed in enumerate(study["seeds"]):
            run = runs / f"{config['name']}_seed{seed}"
            run.mkdir(parents=True)
            (run / "complete.json").write_text(json.dumps({"timesteps": 1024}))
            (run / "manifest.json").write_text(json.dumps({"study_sha256": digest,
                "args": {"seed": seed}, "ppo": {"learning_rate": config["learning_rate"]}}))
            successes = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 0)][index] if config["name"] == "A" else (0, 0)
            rows = []
            for evaluation, step in enumerate((0, 1024)):
                for episode, state in enumerate((40, 41)):
                    success = successes[episode] if step else 0
                    rows.append({"evaluation": evaluation, "step": step, "episode": episode,
                                 "return": success, "success": success,
                                 "closure_distance": 0 if success else 0.1, "initial_state_id": state})
            pd.DataFrame(rows).to_csv(run / "test.csv", index=False)
            pd.DataFrame({"time/total_timesteps": [512, 1024], "rollout/ep_rew_mean": [0, 0.2]}).to_csv(run / "progress.csv", index=False)
    return path, runs


def test_six_figures_and_known_across_seed_statistics(tmp_path, monkeypatch):
    """End-to-end aggregation matches a hand-calculated five-seed result."""
    study, runs = build_synthetic_study(tmp_path)
    output = tmp_path / "synthetic_report"
    monkeypatch.setattr(sys, "argv", ["aggregate", str(study), "--runs", str(runs), "--output", str(output)])
    main()
    assert len(list(output.glob("*.png"))) == 6
    final = pd.read_csv(output / "final_per_seed.csv")
    a = final[final.configuration == "A"]
    assert len(a) == 5
    assert a.success_rate.mean() == pytest.approx(0.4)
    assert a.success_rate.std() == pytest.approx(math.sqrt(0.7 / 4))
    assert final[final.configuration == "B"].success_rate.mean() == 0


@pytest.mark.parametrize("damage", ["missing_run", "missing_checkpoint", "unequal_budget"])
def test_rejects_incomplete_or_unfair_results(tmp_path, monkeypatch, damage):
    """Incomplete evidence must fail before producing a final report."""
    study, runs = build_synthetic_study(tmp_path)
    run = runs / "A_seed101"
    if damage == "missing_run":
        (run / "complete.json").unlink()
    elif damage == "missing_checkpoint":
        rows = pd.read_csv(run / "test.csv")
        rows[rows.step == 0].to_csv(run / "test.csv", index=False)
    else:
        (run / "complete.json").write_text('{"timesteps": 512}')
    output = tmp_path / "should_not_exist"
    monkeypatch.setattr(sys, "argv", ["aggregate", str(study), "--runs", str(runs), "--output", str(output)])
    with pytest.raises((ValueError, FileNotFoundError)):
        main()
    assert not output.exists()

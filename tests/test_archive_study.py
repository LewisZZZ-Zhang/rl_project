"""Use synthetic artifacts to test provenance checks without running physics."""

import hashlib
import json

import pytest

from rl_project.archive_study import RUNTIME_FILES, audit_runs


def synthetic_evidence(root):
    """Create ten fake runs whose frozen source and configuration are known."""
    sources = {name: f"# Synthetic test fixture: {name}\n".encode() for name in RUNTIME_FILES}
    digest = hashlib.sha256()
    for name, content in sources.items():
        digest.update(name.encode() + b"\0")
        digest.update(content)
    study = {"phase": "confirmatory", "protocol": "v2", "steps": 1024, "envs": 1,
             "horizon": 250, "eval_every": 1024, "eval_episodes": 10,
             "seeds": [101, 102, 103, 104, 105],
             "configurations": [{"name": "A", "learning_rate": 0.0003},
                                {"name": "B", "learning_rate": 0.003}],
             "implementation_sha256": digest.hexdigest(), "runtime_versions": {"fixture": "1"},
             "libero_commit": "synthetic-not-a-real-experiment"}
    study_path = root / "synthetic_study.json"
    study_path.write_text(json.dumps(study))
    study_hash = hashlib.sha256(study_path.read_bytes()).hexdigest()
    runs = root / "synthetic_runs"
    for config in study["configurations"]:
        for seed in study["seeds"]:
            run = runs / f"{config['name']}_seed{seed}"
            (run / "source").mkdir(parents=True)
            for name, content in sources.items():
                (run / "source" / name).write_bytes(content)
            args = {key: study[key] for key in ("protocol", "steps", "envs", "horizon", "eval_every", "eval_episodes")}
            args.update(seed=seed, learning_rate=config["learning_rate"], eval_split="test", resume=None)
            manifest = {"study": study, "study_sha256": study_hash, "args": args,
                        "ppo": {"seed": seed, "learning_rate": config["learning_rate"]},
                        "project_commit": "synthetic", "project_dirty": False}
            manifest.update({key: study[key] for key in ("implementation_sha256", "runtime_versions", "libero_commit")})
            (run / "manifest.json").write_text(json.dumps(manifest))
            (run / "complete.json").write_text('{"timesteps": 1024}')
            for filename in ("progress.csv", "test.csv", "train_0.monitor.csv", "final_model.zip", "final_vecnormalize.pkl"):
                (run / filename).write_bytes(b"synthetic artifact; never load as model")
    return study_path, runs


def test_all_seed_artifacts_and_model_hashes(tmp_path):
    """Every independent run appears once and local weights are hashed only."""
    study, runs = synthetic_evidence(tmp_path)
    audit, artifacts = audit_runs(study, runs)
    assert len(audit["runs"]) == 10
    assert len(artifacts) == 50
    expected = hashlib.sha256(b"synthetic artifact; never load as model").hexdigest()
    assert audit["runs"][0]["local_checkpoint_sha256"]["final_model.zip"] == expected
    assert not any(path.name.endswith((".zip", ".pkl")) for path, _ in artifacts)


@pytest.mark.parametrize("damage", ["source", "arguments", "missing_model"])
def test_rejects_unverifiable_provenance(tmp_path, damage):
    """A correct study label alone cannot hide changed source or arguments."""
    study, runs = synthetic_evidence(tmp_path)
    run = runs / "A_seed101"
    if damage == "source":
        (run / "source" / "env.py").write_text("# changed runtime\n")
    elif damage == "arguments":
        manifest = json.loads((run / "manifest.json").read_text())
        manifest["args"]["horizon"] = 100
        (run / "manifest.json").write_text(json.dumps(manifest))
    else:
        (run / "final_model.zip").unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        audit_runs(study, runs)

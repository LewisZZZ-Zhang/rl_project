"""Archive small reproducibility evidence, keeping model weights local."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile


RUNTIME_FILES = ("__init__.py", "paths.py", "env.py", "train.py")


def sha256(path):
    """Hash a local artifact without loading its executable or pickle contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_runs(study_path, runs):
    """Verify complete fresh runs, saved runtime sources and frozen settings."""
    study_bytes = study_path.read_bytes()
    study = json.loads(study_bytes)
    digest = hashlib.sha256(study_bytes).hexdigest()
    if study["phase"] != "confirmatory" or len(study["configurations"]) != 2:
        raise ValueError("Expected the frozen two-configuration study")
    if len(set(study["seeds"])) < 5 or len(set(study["seeds"])) != len(study["seeds"]):
        raise ValueError("Require at least five distinct training seeds")
    evidence, artifacts = [], []
    for config in study["configurations"]:
        for seed in study["seeds"]:
            name = f"{config['name']}_seed{seed}"
            run = runs / name
            manifest = json.loads((run / "manifest.json").read_text())
            complete = json.loads((run / "complete.json").read_text())
            if manifest.get("study_sha256") != digest or manifest.get("study") != study:
                raise ValueError(f"Frozen study mismatch: {name}")
            if complete["timesteps"] != study["steps"] or manifest.get("resume") or manifest["args"].get("resume"):
                raise ValueError(f"Incomplete or resumed run: {name}")
            required = {"seed": seed, "learning_rate": config["learning_rate"], "eval_split": "test"}
            required.update({key: study[key] for key in
                             ("protocol", "steps", "envs", "horizon", "eval_every", "eval_episodes")})
            if any(manifest["args"].get(k) != v for k, v in required.items()):
                raise ValueError(f"Run arguments differ from study: {name}")
            if manifest["ppo"]["seed"] != seed or manifest["ppo"]["learning_rate"] != config["learning_rate"]:
                raise ValueError(f"PPO configuration differs from study: {name}")
            for key in ("implementation_sha256", "runtime_versions", "libero_commit"):
                if manifest.get(key) != study[key]:
                    raise ValueError(f"Runtime manifest mismatch for {key}: {name}")
            runtime = hashlib.sha256()
            for filename in RUNTIME_FILES:
                runtime.update(filename.encode() + b"\0")
                runtime.update((run / "source" / filename).read_bytes())
            if runtime.hexdigest() != study["implementation_sha256"]:
                raise ValueError(f"Saved runtime source mismatch: {name}")
            filenames = ["manifest.json", "complete.json", "progress.csv", "test.csv"]
            filenames += [f"train_{i}.monitor.csv" for i in range(study["envs"])]
            files = {filename: sha256(run / filename) for filename in filenames}
            checkpoints = {filename: sha256(run / filename) for filename in
                           ("final_model.zip", "final_vecnormalize.pkl")}
            evidence.append({"run": name, "project_commit": manifest["project_commit"],
                             "project_dirty": manifest["project_dirty"],
                             "evidence_sha256": files, "local_checkpoint_sha256": checkpoints})
            artifacts.extend((run / filename, f"{name}/{filename}") for filename in filenames)
    return {"study_sha256": digest, "runs": evidence,
            "scope": "Source/settings/artifact provenance audit; use aggregate separately for metric and checkpoint coverage checks"}, artifacts


def main():
    """Write an evidence ZIP only after every run passes the provenance audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("study", type=Path)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit, artifacts = audit_runs(args.study, args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("audit.json", json.dumps(audit, indent=2))
        archive.write(args.study, "study.json")
        first = args.runs / audit["runs"][0]["run"] / "source"
        for filename in RUNTIME_FILES:
            archive.write(first / filename, f"runtime_source/{filename}")
        for path, archive_name in artifacts:
            archive.write(path, archive_name)
    print(f"Archived evidence from {len(audit['runs'])} runs: {args.output}")


if __name__ == "__main__":
    main()

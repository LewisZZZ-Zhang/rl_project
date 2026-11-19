"""Freeze all report-bearing research runs for the native 5090 replication."""
import hashlib
import json
from pathlib import Path

from rl_project.paths import ROOT, implementation_fingerprint
from rl_project.native_train import derive_config, check_runtime_change


def main():
    directory = ROOT / "configs/native-5090/rebaseline"
    directory.mkdir(parents=True, exist_ok=False)
    stages = []
    references = {}
    for name, seed, rate in (
        ("pilot_lr3e4_seed0", 0, .0003), ("pilot_lr3e4_seed1", 1, .0003),
        ("pilot_lr1e3_seed0", 0, .001), ("pilot_lr3e3_seed0", 0, .003)):
        stages.append(dict(name=name, kind="pilot", seed=seed, learning_rate=rate,
                           steps=200704, training_runs=1))
    source = ROOT / "configs/study-v2-lr-confirmatory.json"
    study = json.loads(source.read_text())
    actual = implementation_fingerprint()
    check_runtime_change({k: study[k] for k in actual}, actual)
    study.update(actual)
    study["replication_note"] = "Fixed A/B platform replication; test states and historical results were previously inspected."
    target = directory / source.name
    target.write_text(json.dumps(study, indent=2) + "\n")
    references[str(target.relative_to(ROOT))] = str(source.relative_to(ROOT))
    stages.append(dict(name="course_ab", kind="study", config=str(target.relative_to(ROOT)),
                       steps=study["steps"], training_runs=10))

    legacy = [
        ("bowl_state_pilot", "bowl-proprio-pilot.json", "bowl"),
        ("drawer_close_state", "drawer-proprio-pilot.json", "drawer"),
    ]
    for name, filename, kind in legacy:
        source = ROOT / "configs" / filename
        config = json.loads(source.read_text())
        if kind == "bowl":
            from rl_project.bowl_pilot import fingerprint
        else:
            from rl_project.drawer_proprio import fingerprint
        actual = fingerprint()
        check_runtime_change(config["fingerprint"], actual)
        config["fingerprint"] = actual
        target = directory / filename
        target.write_text(json.dumps(config, indent=2) + "\n")
        references[str(target.relative_to(ROOT))] = str(source.relative_to(ROOT))
        stages.append(dict(name=name, kind=kind, config=str(target.relative_to(ROOT)),
                           steps=config["steps"], training_runs=len(config["seeds"])))

    ladder = [
        ("microwave_state_short", "ladder-microwave-proprio.json"),
        ("microwave_state_long", "ladder-microwave-proprio-long.json"),
        ("drawer_open_state_short", "ladder-open-drawer-proprio.json"),
        ("drawer_open_state_long", "ladder-open-drawer-proprio-long.json"),
        ("drawer_open_visual_sparse", "ladder-open-drawer-visual-long.json"),
        ("drawer_open_state_shaped", "reward-open-drawer-state-long.json"),
        ("drawer_open_visual_shaped", "reward-open-drawer-visual-long.json"),
        ("bowl_visual_shaped_short", "reward-place-bowl-visual-short.json"),
        ("bowl_visual_shaped_long", "reward-place-bowl-visual-long.json"),
    ]
    for name, filename in ladder:
        source = ROOT / "configs" / filename
        config = derive_config(source)
        target = directory / filename
        target.write_text(json.dumps(config, indent=2) + "\n")
        references[str(target.relative_to(ROOT))] = str(source.relative_to(ROOT))
        stages.append(dict(name=name, kind="native", config=str(target.relative_to(ROOT)),
                           steps=config["steps"], training_runs=len(config["seeds"])))
    for stage in stages:
        if "config" in stage:
            stage["config_sha256"] = hashlib.sha256((ROOT / stage["config"]).read_bytes()).hexdigest()
    plan = dict(platform="galaxea-5090", runtime=implementation_fingerprint(), stages=stages,
                total_training_runs=sum(s["training_runs"] for s in stages),
                total_training_transitions=sum(s["training_runs"] * s["steps"] for s in stages),
                references=references,
                source_config_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                                      for p in references.values()},
                generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                scheduler_sha256=hashlib.sha256((ROOT / "scripts/run_rebaseline_5090.py").read_bytes()).hexdigest(),
                scope="All valid report-bearing experiments, fixed historical seeds and budgets. "
                      "Old faulty v1 runs and engineering probes remain historical diagnostics. "
                      "All listed stages run regardless of intermediate success.")
    (ROOT / "configs/native-5090/rebaseline.json").write_text(json.dumps(plan, indent=2) + "\n")
    print(plan["total_training_runs"], plan["total_training_transitions"])


if __name__ == "__main__":
    main()

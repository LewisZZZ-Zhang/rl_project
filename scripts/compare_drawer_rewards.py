"""Compare native successes for matched sparse and shaped drawer experiments."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import statistics
import zipfile


def read_group(directory, shaped, task="open_drawer", *, reward_variant=None):
    """Audit fixed-final runs for the requested task and reward family, returning the protocol and per-seed native outcomes."""
    summary = json.loads((directory / "summary.json").read_text())
    cfg = summary["config"]
    reward_map = {"open_drawer": ("drawer_reach_pull_potential_v1", "reward_train.py"),
                  "place_bowl": ("bowl_reach_place_potential_v1", "bowl_reward_train.py")}
    if reward_variant is not None:
        variants={'bowl_grasp_clearance_potential_v2':'grasp_clearance_reward.py',
                  'bowl_edge_grasp_pose_potential_v3':'grasp_pose_reward.py'}
        if not shaped or task != 'place_bowl' or reward_variant not in variants:
            raise ValueError('Unsupported explicit reward variant')
        reward_map[task] = (reward_variant, variants[reward_variant])
    expected_reward = reward_map[task][0] if shaped else "original_sparse"
    if (cfg["reward"] != expected_reward or cfg["task"] != task
            or cfg["observation_mode"] not in ("proprio8", "proprio8_rgb")):
        raise ValueError("Expected matched drawer experiment")
    results = {}
    with zipfile.ZipFile(directory / "evidence.zip") as z:
        hashes = json.loads(z.read("sha256.json"))
        for path, digest in hashes.items():
            if hashlib.sha256(z.read(path)).hexdigest() != digest:
                raise ValueError(f"Evidence hash mismatch: {path}")
        for s in summary["seeds"]:
            prefix = f"seed{s['seed']}/"
            manifest = json.loads(z.read(prefix + "manifest.json"))
            if manifest["config"] != cfg or manifest["test_evaluated"] or s["actual_model_steps"] != cfg["steps"]:
                raise ValueError("Model evidence differs from experiment")
            if "native_source_sha256" in cfg:
                if hashes[prefix + "source/native_train.py"] != cfg["native_source_sha256"]:
                    raise ValueError("Native trainer differs from frozen configuration")
            if shaped and hashes[prefix + "source/" + reward_map[task][1]] != cfg["reward_source_sha256"]:
                raise ValueError("Reward code differs from frozen configuration")
            if "terminal_reward_source_sha256" in cfg and hashes[prefix + "source/reward_train.py"] != cfg["terminal_reward_source_sha256"]:
                raise ValueError("Terminal reward handling differs from frozen configuration")
            if "base_reward_source_sha256" in cfg:
                for source, key in [('bowl_reward_train.py', 'base_reward_source_sha256'),
                                    ('kl_bowl_train.py', 'parent_experiment_source_sha256')]:
                    if hashes[prefix + 'source/' + source] != cfg[key]:
                        raise ValueError('Inherited reward or parent trainer changed')
            if 'grasp_pose' in cfg:
                for name,key in [('grasp_clearance_reward.py','parent_reward_sha256'),
                                 ('grasp_clearance_train.py','parent_trainer_sha256')]:
                    if hashes[prefix+'source/'+name]!=cfg['grasp_pose'][key]:
                        raise ValueError('Inherited grasp reward or trainer changed')
            if 'curriculum' in cfg:
                spec=cfg['curriculum']
                for name,key in [('curriculum_env.py','source_sha256'),('curriculum_audit.py','audit_source_sha256'),('grasp_pose_train.py','parent_trainer_sha256')]:
                    if hashes[prefix+'source/'+name]!=spec[key]:
                        raise ValueError('Curriculum or parent trainer differs from frozen source')
            if 'visual_representation' in cfg:

                spec = cfg['visual_representation']
                sources = [('siglip_features.py',spec['source_sha256']),
                           ('kl_bowl_train.py',cfg['parent_experiment_source_sha256'])]
                if cfg.get('experiment')=='bowl_native224_siglip_target_kl_v1':
                    sources = [('siglip_resolution.py',spec['source_sha256']),
                               ('siglip_features.py',spec['parent_source_sha256']),
                               ('siglip_train.py',cfg['parent_experiment_source_sha256'])]
                if any(hashes[prefix+'source/'+name]!=expected for name,expected in sources):
                    raise ValueError('Visual encoder or parent trainer differs from protocol')
            if 'exploration' in cfg:
                squashed = cfg.get('experiment') == 'bowl_squashed_gsde_target_kl_v1'
                helper = 'squashed_gsde.py' if squashed else 'gsde.py'
                parent = 'gsde_train.py' if squashed else 'kl_bowl_train.py'
                if (hashes[prefix+'source/'+helper] != cfg['exploration']['source_sha256']
                        or hashes[prefix+'source/'+parent] != cfg['parent_experiment_source_sha256']):
                    raise ValueError('Exploration helper or parent trainer differs from protocol')
            if shaped and cfg["observation_mode"] == "proprio8":
                if hashes[prefix + "source/reward_state_train.py"] != cfg["trainer_source_sha256"]:
                    raise ValueError("State trainer differs from frozen configuration")
            prefix_groups={str(prefix):dict(episodes=0,successes=0,policy_steps=0) for prefix in (200,160,100,40,0)}
            successes = []
            count = 0
            for worker in range(cfg["envs"]):
                local_steps = 0
                lines = io.StringIO(z.read(prefix + f"train_{worker}.monitor.csv").decode())
                next(lines)
                for row in csv.DictReader(lines):
                    count += 1
                    local_steps += int(row["l"])
                    if row["is_success"] not in ("True", "False"):
                        raise ValueError("Invalid success predicate")
                    win = row["is_success"] == "True"
                    if float(row["native_return" if shaped else "r"]) != win:
                        raise ValueError("Native reward and termination predicate disagree")
                    if 'curriculum' in cfg:
                        prefix_steps=int(row['curriculum_prefix_steps'])
                        if str(prefix_steps) not in prefix_groups or (row['curriculum_original_start']=='True')!=(prefix_steps==0):
                            raise ValueError('Unplanned or mislabeled prefix in training evidence')
                        g=prefix_groups[str(prefix_steps)];g['episodes']+=1;g['successes']+=int(win);g['policy_steps']+=int(row['l'])
                    if win:
                        successes.append(local_steps * cfg["envs"])
            if (count, len(successes)) != (s["training_episodes"], s["training_successes"]):
                raise ValueError("Inconsistent training counts")
            rows = list(csv.DictReader(io.StringIO(z.read(prefix + "validation.csv").decode())))
            final_index = max(int(r["evaluation"]) for r in rows)
            final = [r for r in rows if int(r["evaluation"]) == final_index]
            if sorted(int(r["initial_state_id"]) for r in final) != cfg["eval_state_ids"]:
                raise ValueError("Incomplete final validation")
            if any(int(r["step"]) != cfg["steps"] or float(r["success"]) not in (0, 1)
                   or float(r["return"]) != float(r["success"]) for r in final):
                raise ValueError("Final validation must use native reward")
            results[s["seed"]] = dict(ppo=manifest["ppo"], training_episodes=count,
                training_successes=len(successes), first_native_success_step=min(successes, default=None),
                final={int(r["initial_state_id"]): int(float(r["success"])) for r in final})
            if 'curriculum' in cfg:
                if s['training_initialization']['groups']!=prefix_groups:
                    raise ValueError('Curriculum success breakdown differs from raw episodes')
                results[s['seed']]['training_initialization']=s['training_initialization']
    if sorted(results) != cfg["seeds"]:
        raise ValueError("Missing seeds")
    return cfg, results


def main():
    """Compare matched sparse/shaped drawer outcomes and save paired episodes and across-seed success differences."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--treatment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    control_cfg, control = read_group(args.control, False)
    treat_cfg, treatment = read_group(args.treatment, True)
    ignored = {"reward", "reward_source_sha256", "trainer_source_sha256",
               "source_config", "source_config_sha256", "source_fingerprint"}
    if {k: v for k, v in treat_cfg.items() if k not in ignored} != {
            k: v for k, v in control_cfg.items() if k not in ignored}:
        raise ValueError("Non-reward configuration differs")
    pairs, seeds = [], []
    for seed in control:
        a, b = control[seed], treatment[seed]
        if a.pop("ppo") != b.pop("ppo"):
            raise ValueError("PPO parameters differ")
        af, bf = a.pop("final"), b.pop("final")
        for init in sorted(af):
            pairs.append(dict(seed=seed, initial_state_id=init, sparse=af[init], shaped=bf[init]))
        a["final_native_success_rate"] = statistics.mean(af.values())
        b["final_native_success_rate"] = statistics.mean(bf.values())
        seeds.append(dict(seed=seed, sparse=a, shaped=b, difference_pp=100*(
            b["final_native_success_rate"]-a["final_native_success_rate"])))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "paired.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    report = dict(seeds=seeds, mean_difference_pp=statistics.mean(s["difference_pp"] for s in seeds),
                  sample_sd_difference_pp=statistics.stdev(s["difference_pp"] for s in seeds))
    (args.output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

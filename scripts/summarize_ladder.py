"""Audit all planned final checkpoints and summarize a complete ladder stage."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

import rl_project  # Set project-local plotting caches before importing SB3/matplotlib.


def inspect_checkpoint(run, config):
    """Check actual saved policy/normalization, not just their manifest labels."""
    import pickle
    # These checkpoints were produced locally by this experiment.
    from stable_baselines3 import PPO
    model = PPO.load(run / "final_model.zip", device="cpu")
    if model.target_kl != config.get("target_kl"):
        raise ValueError("Actual PPO KL target differs from the frozen protocol")
    with (run / "final_vecnormalize.pkl").open("rb") as stream:
        normalization = pickle.load(stream)
    if model.num_timesteps != config["steps"] or normalization.norm_reward:
        raise ValueError("Checkpoint budget or reward normalization differs from protocol")
    if config["observation_mode"] == "proprio8":
        if (model.observation_space.shape != (8,) or normalization.obs_rms.mean.shape != (8,)
                or model.policy.mlp_extractor.policy_net[0].in_features != 8
                or model.policy.mlp_extractor.value_net[0].in_features != 8):
            raise ValueError("Actual actor/critic input is not eight robot sensors")
    else:
        if (set(model.observation_space.spaces) != {"state", "agentview", "wrist"}
                or model.observation_space["state"].shape != (8,)
                or set(normalization.obs_rms) != {"state"}
                or normalization.obs_rms["state"].mean.shape != (8,)
                or not model.policy.normalize_images):
            raise ValueError("Incorrect visual policy input or image normalization")
        for camera in ("agentview", "wrist"):
            space = model.observation_space[camera]
            expected_shape, expected_dtype = ((3072,), 'float32') if 'visual_representation' in config else ((3,84,84), 'uint8')
            if space.shape != expected_shape or str(space.dtype) != expected_dtype:
                raise ValueError("Image observation differs from protocol")
    if 'visual_representation' in config:
        from rl_project.siglip_features import SiglipProjection
        if any(normalization.observation_space[c].shape!=tuple(config['visual_representation']['camera_render_shape'])
               for c in ('agentview','wrist')):
            raise ValueError('Saved normalization has incorrect raw image shape')
        if (not isinstance(model.policy.features_extractor,SiglipProjection)
                or model.policy.mlp_extractor.policy_net[0].in_features != 264
                or model.policy.mlp_extractor.value_net[0].in_features != 264
                or sum(p.numel() for p in model.policy.parameters()) != config['visual_representation']['trainable_policy_parameter_count']):
            raise ValueError('Unexpected encoded visual policy architecture')
    if 'exploration' in config:
        if config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1':
            from rl_project.squashed_gsde import validate_replay_exploration
        else:
            from rl_project.gsde import validate_replay_exploration
        validate_replay_exploration(model,config)
        if (tuple(model.policy.log_std.shape) != (64,7)
                or model.policy.mlp_extractor.policy_net[0].in_features != 264
                or sum(p.numel() for p in model.policy.parameters()) != config['exploration']['parameter_count']):
            raise ValueError('Unexpected gSDE policy architecture')
    return {"parameter_count": sum(p.numel() for p in model.policy.parameters()),
            "actual_model_steps": model.num_timesteps,
            "actual_observation_space": str(model.observation_space)}


def audit(runs, config_path):
    config_bytes = config_path.read_bytes()
    planned = json.loads(config_bytes)
    status = json.loads((runs / "status.json").read_text())
    if status["active"] or not status["exit_codes"] or any(status["exit_codes"].values()):
        raise ValueError("Stage has not completed successfully")
    summaries, curves, artifacts = [], [], []
    reference = None
    for name in sorted(status["exit_codes"]):
        run = runs / name
        manifest = json.loads((run / "manifest.json").read_text())
        config = manifest["config"]
        if (config != planned or manifest["config_sha256"] != hashlib.sha256(config_bytes).hexdigest()
                or manifest["test_evaluated"] or manifest["observation_mode"] != config["observation_mode"]):
            raise ValueError("Manifest differs from the supplied frozen plan")
        if reference is None:
            reference = config
        if config != reference or name != f"seed{manifest['seed']}":
            raise ValueError("Mixed protocols or incorrect seed")
        if json.loads((run / "complete.json").read_text())["timesteps"] != config["steps"]:
            raise ValueError("Incorrect final budget")
        if manifest["fingerprint"] != config["fingerprint"]:
            raise ValueError("Source fingerprint differs from plan")
        digest = hashlib.sha256()
        for source in ("__init__.py", "paths.py", "env.py", "train.py"):
            digest.update(source.encode() + b"\0" + (run / "source" / source).read_bytes())
        if digest.hexdigest() != config["fingerprint"]["implementation_sha256"]:
            raise ValueError("Frozen base source mismatch")
        for source, expected in config["fingerprint"]["extension_sha256"].items():
            if hashlib.sha256((run / "source" / source).read_bytes()).hexdigest() != expected:
                raise ValueError("Extension source mismatch")
        reward_sources = {
            "drawer_reach_pull_potential_v1": "reward_train.py",
            "bowl_reach_place_potential_v1": "bowl_reward_train.py",
            "bowl_grasp_clearance_potential_v2": "grasp_clearance_reward.py",
            "bowl_edge_grasp_pose_potential_v3": "grasp_pose_reward.py",
        }
        if "native_source_sha256" in config:
            if hashlib.sha256((run / "source/native_train.py").read_bytes()).hexdigest() != config["native_source_sha256"]:
                raise ValueError("Native training source differs from the hardware profile")
        if "experiment_source_sha256" in config:
            trainer = {"bowl_auxiliary_bc_double_budget_v1": "budget_train.py",
                       "bowl_ppo_auxiliary_bc_v1": "aux_bc_train.py",
                       "bowl_bc_reuse_low_learning_rate_v1": "bc_lr_train.py",
                       "bowl_bc_initialized_ppo_v1": "bc_train.py",
                       "drawer_visual_shaped_target_kl_v1": "kl_train.py",
                       "drawer_visual_sparse_target_kl_v1": "sparse_kl_train.py",
                       "bowl_visual_shaped_target_kl_v1": "kl_bowl_train.py",
                       "bowl_grasp_clearance_target_kl_v1": "grasp_clearance_train.py",
                       "bowl_edge_grasp_pose_target_kl_v1": "grasp_pose_train.py",
                       "bowl_prefix_curriculum_target_kl_v1": "curriculum_train.py",
                       "bowl_frozen_siglip_target_kl_v1": "siglip_train.py",
                       "bowl_gsde_target_kl_v1": "gsde_train.py",
                       "bowl_squashed_gsde_target_kl_v1": "squashed_gsde_train.py",
                       "bowl_native224_siglip_target_kl_v1": "siglip_resolution_train.py"}[config["experiment"]]
            if hashlib.sha256((run / "source" / trainer).read_bytes()).hexdigest() != config["experiment_source_sha256"]:
                raise ValueError("KL experiment source differs from the frozen protocol")
        if config["reward"] != "original_sparse":
            reward_file = reward_sources[config["reward"]]
            source_checks = {reward_file: config["reward_source_sha256"]}
            if "trainer_source_sha256" in config:
                source_checks["reward_state_train.py"] = config["trainer_source_sha256"]
            if "terminal_reward_source_sha256" in config:
                source_checks["reward_train.py"] = config["terminal_reward_source_sha256"]
            if "base_reward_source_sha256" in config:
                source_checks["bowl_reward_train.py"] = config["base_reward_source_sha256"]
                source_checks["kl_bowl_train.py"] = config["parent_experiment_source_sha256"]
            if 'grasp_pose' in config:
                source_checks['grasp_clearance_reward.py']=config['grasp_pose']['parent_reward_sha256']
                source_checks['grasp_clearance_train.py']=config['grasp_pose']['parent_trainer_sha256']
            for source, expected in source_checks.items():
                if hashlib.sha256((run / "source" / source).read_bytes()).hexdigest() != expected:
                    raise ValueError("Reward implementation differs from frozen protocol")
        if 'visual_representation' in config:
            spec = config['visual_representation']
            sources = [('siglip_features.py',spec['source_sha256']),
                       ('kl_bowl_train.py',config['parent_experiment_source_sha256'])]
            if config.get('experiment')=='bowl_native224_siglip_target_kl_v1':
                sources = [('siglip_resolution.py',spec['source_sha256']),
                           ('siglip_features.py',spec['parent_source_sha256']),
                           ('siglip_train.py',config['parent_experiment_source_sha256'])]
                if manifest['image_shape']!=[3,224,224]:
                    raise ValueError('Camera manifest differs from native 224 protocol')
            for name,expected in sources:
                if hashlib.sha256((run/'source'/name).read_bytes()).hexdigest() != expected:
                    raise ValueError('Encoder or parent trainer source differs')
            checks = json.loads((run/'encoder_checks.json').read_text())
            if checks['final_weight_sha256'] != spec['expected_encoder_weight_sha256'] or checks['trainable_encoder_parameters']:
                raise ValueError('Visual encoder was not kept frozen')
            artifacts.append(run/'encoder_checks.json')
        rows = list(csv.DictReader((run / "validation.csv").open()))
        if 'exploration' in config:
            squashed = config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1'
            helper = 'squashed_gsde.py' if squashed else 'gsde.py'
            parent = 'gsde_train.py' if squashed else 'kl_bowl_train.py'
            for name,expected in [(helper,config['exploration']['source_sha256']),
                                  (parent,config['parent_experiment_source_sha256'])]:
                if hashlib.sha256((run/'source'/name).read_bytes()).hexdigest() != expected:
                    raise ValueError('Exploration source differs from frozen protocol')
            noise_path = run/'action_noise.csv'
            noise = list(csv.DictReader(noise_path.open()))
            stride = config['envs']*config['ppo_parameters']['n_steps']
            if [int(r['step']) for r in noise] != list(range(0,config['steps']+1,stride)):
                raise ValueError('Missing actual marginal action-noise diagnostics')
            for r in noise:
                values = [float(r[k]) for k in ('marginal_std_min','marginal_std_mean','marginal_std_max')]
                if (not all(math.isfinite(v) and (v>=0 if squashed else v>0) for v in values) or values != sorted(values)
                        or not 0 <= float(r['expected_outside_bounds_fraction']) <= 1):
                    raise ValueError('Invalid marginal-noise measurement')
                if squashed:
                    extra = [float(r[k]) for k in ('latent_std_mean','latent_abs_mean_max',
                        'expected_saturation_fraction','expected_inverse_clamp_fraction',
                        'quadrature_128_256_max_abs_difference')]
                    if (not all(math.isfinite(v) and v>=0 for v in extra) or extra[0]<=0
                            or extra[2]>1 or extra[3]>1 or values[-1]>1
                            or float(r['expected_outside_bounds_fraction'])!=0):
                        raise ValueError('Invalid transformed action distribution diagnostics')
            artifacts.append(noise_path)
        groups = {}
        for row in rows:
            groups.setdefault(int(row["evaluation"]), []).append(row)
        for evaluation, episodes in groups.items():
            if sorted(int(r["initial_state_id"]) for r in episodes) != config["eval_state_ids"]:
                raise ValueError("Missing or duplicate validation states")
            if len({r["step"] for r in episodes}) != 1:
                raise ValueError("Evaluation has mixed steps")
            curves.append({"seed": manifest["seed"], "evaluation": evaluation,
                           "step": int(episodes[0]["step"]),
                           "success_rate": statistics.mean(float(r["success"]) for r in episodes),
                           "mean_goal_gap": statistics.mean(float(r["goal_gap"]) for r in episodes)})
        final = groups[max(groups)]
        if int(final[0]["step"]) != config["steps"]:
            raise ValueError("Missing final policy evaluation")
        expected_steps = {0, config["steps"], *range(config["eval_every"], config["steps"] + 1, config["eval_every"])}
        if {int(r["step"]) for r in rows} != expected_steps:
            raise ValueError("Missing scheduled evaluations")
        episodes = []
        for monitor in sorted(run.glob("train_*.monitor.csv")):
            with monitor.open() as stream:
                next(stream)
                episodes.extend(csv.DictReader(stream))
        curriculum=None
        if 'curriculum' in config:
            from rl_project.curriculum_audit import audit_curriculum_run
            spec=config['curriculum']
            for source,expected in [('curriculum_env.py',spec['source_sha256']),('curriculum_audit.py',spec['audit_source_sha256']),('grasp_pose_train.py',spec['parent_trainer_sha256'])]:
                if hashlib.sha256((run/'source'/source).read_bytes()).hexdigest()!=expected:
                    raise ValueError('Curriculum source differs from frozen protocol')
            curriculum=audit_curriculum_run(run,config,manifest['seed'])
            artifacts.extend([run/'curriculum_counters.json',*run.glob('train_*.curriculum.jsonl')])
        bc=None
        if 'bc_initialization' in config:
            from rl_project.bc_audit import audit_bc_run
            bc=audit_bc_run(run,config,manifest['seed'])
            artifacts.extend([run/'bc_initialization.json',run/'bc_validation.csv',run/'bc_metrics.jsonl'])
        models = {}
        for filename in ("final_model.zip", "final_vecnormalize.pkl"):
            models[filename] = hashlib.sha256((run / filename).read_bytes()).hexdigest()
        summaries.append({"seed": manifest["seed"], "steps": config["steps"],
            **inspect_checkpoint(run, config),
            "success_rate": statistics.mean(float(r["success"]) for r in final),
            "mean_goal_gap": statistics.mean(float(r["goal_gap"]) for r in final),
            "goal_gap_unit": final[0]["goal_gap_unit"], "training_episodes": len(episodes),
            "training_successes": sum(r["is_success"] == "True" for r in episodes),
            "checkpoint_sha256": models})
        if bc is not None:
            summaries[-1]['bc_initialization']=bc
        if 'bc_reuse' in config:
            from rl_project.bc_lr_audit import audit_reuse
            summaries[-1]['bc_reuse']=audit_reuse(run,config,manifest['seed'])
            artifacts.extend([run/'initialization_reuse.json',run/'bc_revalidation.csv'])
        if 'auxiliary_bc' in config:
            from rl_project.aux_bc_audit import audit_auxiliary
            summaries[-1]['auxiliary_bc']=audit_auxiliary(run,config,manifest['seed'])
            artifacts.extend([run/'auxiliary_accounting.json',run/'auxiliary_batches.jsonl'])
        if 'budget_extension' in config:
            from rl_project.budget_audit import audit_prefix
            summaries[-1]['budget_prefix']=audit_prefix(run,config,manifest['seed'])
            artifacts.extend([p for p in (run/'post_update_prefix').iterdir() if p.suffix in ('.json','.jsonl','.csv')])
        if curriculum is not None:
            summaries[-1]['training_initialization']=curriculum
        artifacts.extend([run / "manifest.json", run / "complete.json", run / "validation.csv",
                          *run.glob("train_*.monitor.csv"), *run.glob("source/*.py")])
    if sorted(s["seed"] for s in summaries) != sorted(reference["seeds"]):
        raise ValueError("Missing planned seeds")
    rates = [s["success_rate"] for s in summaries]
    feasible = [{"seed": r["seed"], "evaluation": r["evaluation"], "step": r["step"],
                 "success_rate": r["success_rate"]} for r in curves if r["success_rate"] >= 0.8]
    summary = {"config": reference, "seeds": summaries,
        "mean_success_rate": statistics.mean(rates),
        "sample_std_success_rate": statistics.stdev(rates) if len(rates) > 1 else None,
        "stable_pass": statistics.mean(rates) >= 0.8 and min(rates) >= 0.6,
        "observed_feasible": bool(feasible), "feasibility_evidence": feasible,
        "feasibility_note": "Exploratory task progression uses any scheduled checkpoint >=80%; primary results remain all final checkpoints.",
        "selection": "all fixed-budget final checkpoints", "test_evaluated": False}
    return summary, curves, artifacts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary, curves, artifacts = audit(args.runs, args.config)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.output / "curves.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    with zipfile.ZipFile(args.output / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        hashes = {}
        for path in [args.runs / "status.json", *artifacts]:
            relative = str(path.relative_to(args.runs))
            content = path.read_bytes()
            archive.writestr(relative, content)
            hashes[relative] = hashlib.sha256(content).hexdigest()
        archive.writestr("sha256.json", json.dumps(hashes, indent=2))
    plot_curves(summary, curves, args.output / "learning_curves.png")
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


def plot_curves(summary, curves, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for seed in summary["config"]["seeds"]:
        # An interval can coincide with final step: use post-update final evaluation.
        points = {row["step"]: row for row in curves if row["seed"] == seed}
        ordered = [points[step] for step in sorted(points)]
        steps = [row["step"] for row in ordered]
        axes[0].plot(steps, [100 * row["success_rate"] for row in ordered], label=f"seed {seed}")
        axes[1].plot(steps, [row["mean_goal_gap"] for row in ordered], label=f"seed {seed}")
    axes[0].set_ylabel("Validation success (%)")
    axes[0].set_ylim(-3, 103)
    axes[1].set_ylabel("Mean goal gap (" + summary["seeds"][0]["goal_gap_unit"] + ")")
    for ax in axes:
        ax.set_xlabel("Training transitions")
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle(summary["config"]["task"] + " / " + summary["config"]["observation_mode"])
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()

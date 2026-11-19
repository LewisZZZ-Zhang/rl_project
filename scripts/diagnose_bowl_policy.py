"""Measure contact, lift and placement in fixed validation replays without training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint


def measure(env, initial_z):
    native = env.native
    data = native.sim.data
    name = 'akita_black_bowl_1'
    bowl = data.body_xpos[native.obj_body_id[name]].copy()
    target = data.get_site_xpos('wooden_cabinet_1_top_region').copy()
    eef = data.site_xpos[native.robots[0].eef_site_id].copy()
    return dict(eef_bowl_distance=float(np.linalg.norm(eef-bowl)),
                bowl_target_distance=float(np.linalg.norm(bowl-target)),
                bowl_lift=float(bowl[2]-initial_z), bowl_xyz=bowl.tolist(), target_xyz=target.tolist(),
                eef_xyz=eef.tolist(), grasp_contact=bool(native._check_grasp(
                    native.robots[0].gripper, native.objects_dict[name])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sampled', action='store_true', help='Separate fixed-action-RNG diagnostic; not primary evaluation')
    args = parser.parse_args()
    summary = json.loads((args.stage / 'audit/summary.json').read_text())
    config = summary['config']
    if config['task'] != 'place_bowl' or config['fingerprint'] != fingerprint():
        parser.error('Require completed native bowl models and unchanged runtime')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    encoder = None
    env_class = LadderEnv
    if 'visual_representation' in config:
        if config.get('experiment') == 'bowl_native224_siglip_target_kl_v1':
            from rl_project.siglip_resolution_train import load_encoder
            from rl_project.siglip_resolution import Native224LadderEnv
            env_class = Native224LadderEnv
        else:
            from rl_project.siglip_train import load_encoder
        encoder = load_encoder(config)
    records, models = [], {}
    for seed in config['seeds']:
        run = args.stage / 'runs' / f'seed{seed}'
        manifest = json.loads((run / 'manifest.json').read_text())
        if manifest['config'] != config or json.loads((run / 'complete.json').read_text())['timesteps'] != config['steps']:
            raise ValueError('Incomplete or mismatched model')
        models[str(seed)] = hashlib.sha256((run / 'final_model.zip').read_bytes()).hexdigest()
        if models[str(seed)] != next(r['checkpoint_sha256']['final_model.zip'] for r in summary['seeds'] if r['seed']==seed):
            raise ValueError('Model differs from audited final checkpoint')
        raw = env_class('place_bowl', 'validation', config['horizon'], vision=True)
        env = VecNormalize.load(run / 'final_vecnormalize.pkl', DummyVecEnv([lambda: raw]))
        env.training, env.norm_reward = False, False
        model = PPO.load(run / 'final_model.zip', device=config['device'])
        rows = list(csv.DictReader((run / 'validation.csv').open()))
        last = max(int(r['evaluation']) for r in rows)
        expected = {int(r['initial_state_id']): r for r in rows if int(r['evaluation']) == last}
        try:
            for state in config['eval_state_ids']:
                env.seed(10000+state-30)
                env.set_options({'initial_state_id': state})
                obs = env.reset()
                if encoder is not None:
                    obs = encoder.encode_observations(obs)
                initial_z = float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2])
                initial = measure(raw, initial_z)
                if args.sampled:
                    torch.manual_seed(20261119+state-30)
                trajectory = []
                total = 0.
                for step in range(config['horizon']):
                    if model.use_sde:
                        if config.get('experiment') == 'bowl_squashed_gsde_target_kl_v1':
                            from rl_project.squashed_gsde import refresh_replay_noise, validate_replay_exploration
                        else:
                            from rl_project.gsde import refresh_replay_noise, validate_replay_exploration
                        if step == 0:
                            validate_replay_exploration(model,config)
                        refresh_replay_noise(model,step,args.sampled)
                    action, _ = model.predict(obs, deterministic=not args.sampled)
                    observation, reward, terminated, truncated, info = raw.step(action[0])
                    total += reward
                    measured = measure(raw, initial_z)
                    trajectory.append(dict(step=step+1, action=action[0].tolist(), **info, **measured))
                    if terminated or truncated:
                        break
                    obs = env.normalize_obs({k: v[None] for k,v in observation.items()})
                    if encoder is not None:
                        obs = encoder.encode_observations(obs)
                final = trajectory[-1]
                if (not args.sampled and (float(final['is_success']) != float(expected[state]['success'])
                        or abs(final['goal_gap']-float(expected[state]['goal_gap'])) > 1e-7)):
                    raise ValueError('Diagnostic replay changed the original validation result')
                episode = dict(seed=seed, initial_state_id=state, steps=len(trajectory),
                    success=final['is_success'], native_return=total,
                    ever_grasp_contact=any(r['grasp_contact'] for r in trajectory),
                    grasp_contact_steps=sum(r['grasp_contact'] for r in trajectory),
                    max_bowl_lift=max(r['bowl_lift'] for r in trajectory),
                    min_eef_bowl_distance=min(r['eef_bowl_distance'] for r in trajectory),
                    initial_bowl_target_distance=initial['bowl_target_distance'],
                    min_bowl_target_distance=min(r['bowl_target_distance'] for r in trajectory),
                    final_bowl_target_distance=final['bowl_target_distance'])
                records.append(episode)
                (args.output / f'seed{seed}_state{state}_trajectory.json').write_text(json.dumps(
                    dict(initial=initial, trajectory=trajectory), indent=2)+'\n')
        finally:
            env.close()
    result = dict(scope='Post-hoc diagnosis on all planned validation states and seeds; no training or test states',
        action_mode='sampled' if args.sampled else 'deterministic',
        action_seed_base=20261119 if args.sampled else None, model_sha256=models, config=config,
        diagnostic_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), episodes=records,
        note='grasp_contact is the upstream two-finger contact predicate, not a proof of secure grasp or force closure')
    if 'exploration' in config:
        result['sampled_noise_refresh'] = 'episode step 0, then every 8 steps; fixed per-episode action RNG'
    (args.output / 'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(dict(episodes=len(records), successes=sum(r['success'] for r in records),
        ever_grasp_contact=sum(r['ever_grasp_contact'] for r in records),
        lift_above_2cm=sum(r['max_bowl_lift']>.02 for r in records)), indent=2))


if __name__ == '__main__':
    main()

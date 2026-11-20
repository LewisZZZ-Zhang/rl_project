"""Test edge-grasp pose guidance against the completed grasp-clearance reward."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.ladder_train import fingerprint, make_env
from rl_project.native_train import NativeEvaluation
from rl_project.grasp_clearance_train import validate_config as validate_control
from rl_project.ladder_env import LadderEnv
from rl_project.grasp_pose_reward import GraspPoseReward, REWARD, GRASP_OFFSET, TARGET_ORIENTATIONS
from stable_baselines3.common.monitor import Monitor
from rl_project.paths import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


EXPERIMENT = 'bowl_edge_grasp_pose_target_kl_v1'
# All other fields, including every PPO setting, must remain exactly equal.
REWARD_FIELDS = {'experiment', 'reward', 'reward_source_sha256', 'experiment_source_sha256',
                 'control_config', 'control_config_sha256', 'control_runs',
                 'control_manifest_sha256', 'grasp_pose'}


def pose_spec():
    return dict(kind='world_edge_position_and_symmetric_downward_orientation',
        world_offset_m=GRASP_OFFSET.tolist(),
        target_rotations=[r.tolist() for r in TARGET_ORIENTATIONS],
        orientation_score='(1+max_cosine_to_equivalent_target)/2',reach_scale_m=.18,
        component_weights=dict(reach=.20,grasp=.25,clearance=.25,place=.30),
        parent_reward_sha256=digest(ROOT/'src/rl_project/grasp_clearance_reward.py'),
        parent_trainer_sha256=digest(ROOT/'src/rl_project/grasp_clearance_train.py'))


def check_protocol(control, treatment, smoke=False):
    if (control['experiment'] != 'bowl_grasp_clearance_target_kl_v1'
            or control['reward'] != 'bowl_grasp_clearance_potential_v2'
            or control['engineering_smoke'] or control['steps'] != 1003520
            or control['seeds'] != [701, 702, 703]
            or treatment['experiment'] != EXPERIMENT or treatment['reward'] != REWARD
            or treatment.get('grasp_pose') != pose_spec()
            or treatment['ppo_parameters'] != control['ppo_parameters']
            or treatment['ppo_parameters']['target_kl'] != .02):
        raise ValueError('Require completed grasp-clearance control, frozen pose specification and unchanged PPO')
    expected = dict(control)
    if smoke:
        expected.update(phase='engineering', seeds=[997, 998, 999], steps=2048,
                        horizon=8, eval_every=1024, retained_steps=[1024], engineering_smoke=True)
    if {k:v for k,v in expected.items() if k not in REWARD_FIELDS} != {
            k:v for k,v in treatment.items() if k not in REWARD_FIELDS}:
        raise ValueError('A non-reward protocol field changed')


def derive_config(control_path, control_runs, smoke=False):
    raw = control_path.read_bytes()
    control = json.loads(raw)
    validate_control(control)
    hashes = {}
    for seed in control['seeds']:
        run = control_runs / f'seed{seed}'
        manifest = json.loads((run / 'manifest.json').read_text())
        if (manifest['config'] != control or manifest['config_sha256'] != digest(control_path)
                or manifest['seed'] != seed or manifest['project_dirty']
                or manifest['ppo'] != dict(control['ppo_parameters'], seed=seed)
                or json.loads((run / 'complete.json').read_text())['timesteps'] != control['steps']):
            raise ValueError('Incomplete or incompatible KL control')
        hashes[str(seed)] = digest(run / 'manifest.json')
    result = dict(control, experiment=EXPERIMENT, reward=REWARD,
                  reward_source_sha256=digest(ROOT / 'src/rl_project/grasp_pose_reward.py'),
                  grasp_pose=pose_spec(),
                  experiment_source_sha256=digest(Path(__file__)), engineering_smoke=smoke,
                  control_config=str(control_path.resolve().relative_to(ROOT)),
                  control_config_sha256=hashlib.sha256(raw).hexdigest(),
                  control_runs=str(control_runs.resolve().relative_to(ROOT)), control_manifest_sha256=hashes)
    if smoke:
        result.update(phase='engineering', seeds=[997, 998, 999], steps=2048,
                      horizon=8, eval_every=1024, retained_steps=[1024])
    check_protocol(control, result, smoke)
    return result


def validate_config(config):
    if config != derive_config(ROOT / config['control_config'], ROOT / config['control_runs'],
                               config['engineering_smoke']):
        raise ValueError('Reward experiment differs from frozen control or source')


def training_env(config, path):
    env = GraspPoseReward(LadderEnv(config['task'], 'train', config['horizon'], True))
    return Monitor(env, filename=path, info_keywords=('is_success', 'goal_gap', 'native_return'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    content = args.config.read_bytes()
    config = json.loads(content)
    validate_config(config)
    if args.seed not in config['seeds'] or not torch.cuda.is_available():
        parser.error('Require a planned seed and the native CUDA runtime')
    dirty = bool(subprocess.check_output(['git', 'status', '--porcelain']).strip())
    if dirty and not config['engineering_smoke']:
        parser.error('Commit the formal experiment before starting')
    params = dict(config['ppo_parameters'], seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(config=config, config_sha256=hashlib.sha256(content).hexdigest(), ppo=params,
                    seed=args.seed, fingerprint=fingerprint(), reward=config['reward'],
                    observation_mode=config['observation_mode'], observation_dim=8,
                    environment_protocol='v2', image_shape=[3, 84, 84],
                    visual_encoder='two scratch NatureCNNs, 128 features each',
                    test_evaluated=False, checkpoint_selection='fixed-budget final',
                    project_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    project_dirty=dirty)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    shutil.copytree(ROOT / 'src/rl_project', args.output / 'source', ignore=shutil.ignore_patterns('__pycache__'))
    torch.set_num_threads(1)
    train = evaluation = callback = None
    try:
        train = VecNormalize(SubprocVecEnv([
            partial(training_env, config, str(args.output / f'train_{i}'))
            for i in range(config['envs'])], start_method='spawn'), norm_reward=False, norm_obs_keys=['state'])
        evaluation = VecNormalize(DummyVecEnv([partial(make_env, config['task'], 'validation',
                                                       config['horizon'], True)]),
                                  training=False, norm_reward=False, norm_obs_keys=['state'])
        model = PPO('MultiInputPolicy', train, verbose=1, **params)
        optimizer_steps = [0]
        def record_step(*unused):
            optimizer_steps[0] += 1
        hook = model.policy.optimizer.register_step_post_hook(record_step)
        model.set_logger(configure(str(args.output), ['stdout', 'csv']))
        callback = NativeEvaluation(evaluation, args.output, config['eval_every'], config['retained_steps'])
        model.learn(config['steps'], callback=callback)
        hook.remove()
        model.save(args.output / 'final_model')
        train.save(args.output / 'final_vecnormalize.pkl')
        (args.output / 'optimizer_steps.json').write_text(json.dumps(dict(
            optimizer_steps=optimizer_steps[0], target_kl=model.target_kl,
            maximum_without_early_stop=(config['steps'] // (params['n_steps'] * config['envs']))
                * params['n_epochs'] * (params['n_steps'] * config['envs'] // params['batch_size']),
            sb3_epoch_counter=model._n_updates), indent=2))
        (args.output / 'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train, evaluation):
            if env is not None:
                env.close()


if __name__ == '__main__':
    main()

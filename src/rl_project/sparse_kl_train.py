"""Remove drawer reward shaping while keeping the successful KL-limited learner."""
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
from rl_project.native_train import NativeEvaluation, derive_config as native_config, training_env
from rl_project.paths import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


FORMAL_CONTROL = 'configs/native-5090/kl-drawer/formal.json'
FORMAL_RUNS = 'outputs/kl_drawer/formal/runs'
SPARSE_CONTROL = 'configs/native-5090/rebaseline/ladder-open-drawer-visual-long.json'
SPARSE_RUNS = 'outputs/native_5090_rebaseline/drawer_open_visual_sparse/runs'


def check_controls(shaped, sparse, shaped_manifests, sparse_manifests):
    """Check both historical arms before specifying the missing factorial cell."""
    fields = ('task', 'seeds', 'steps', 'envs', 'horizon', 'learning_rate',
              'eval_every', 'eval_state_ids', 'observation_dim', 'observation_mode',
              'device', 'fingerprint', 'retained_steps')
    if any(shaped[key] != sparse[key] for key in fields):
        raise ValueError('Controls differ beyond reward and KL target')
    if (shaped['experiment'] != 'drawer_visual_shaped_target_kl_v1'
            or shaped['reward'] != 'drawer_reach_pull_potential_v1'
            or sparse['reward'] != 'original_sparse'
            or shaped['target_kl'] != .02 or shaped['task'] != 'open_drawer'
            or shaped['observation_mode'] != 'proprio8_rgb'
            or shaped['seeds'] != [601, 602, 603]
            or shaped['steps'] != 1003520 or shaped['envs'] != 4
            or shaped['horizon'] != 250
            or shaped['eval_state_ids'] != list(range(30, 40))):
        raise ValueError('Require the prespecified completed visual drawer controls')
    expected = dict(shaped['ppo_parameters'])
    if expected.get('target_kl') != .02:
        raise ValueError('Shaped control lacks the KL limit')
    for config, manifests, target in ((shaped, shaped_manifests, .02),
                                      (sparse, sparse_manifests, None)):
        if [m['seed'] for m in manifests] != config['seeds']:
            raise ValueError('Missing, duplicated, or reordered control seeds')
        for manifest in manifests:
            params = dict(manifest['ppo'])
            if params.pop('seed') != manifest['seed']:
                raise ValueError('Control PPO seed mismatch')
            if params.pop('target_kl', None) != target:
                raise ValueError('Unexpected control KL setting')
            reference = dict(expected)
            reference.pop('target_kl')
            if params != reference:
                raise ValueError('Control PPO parameters differ beyond KL')
    return expected


def completed_manifests(config, path, runs):
    manifests, hashes = [], {}
    for seed in config['seeds']:
        run = runs / f'seed{seed}'
        manifest = json.loads((run / 'manifest.json').read_text())
        if (manifest['config'] != config or manifest['config_sha256'] != digest(path)
                or manifest['seed'] != seed or manifest['project_dirty']
                or manifest['test_evaluated']
                or json.loads((run / 'complete.json').read_text())['timesteps'] != config['steps']):
            raise ValueError('Incomplete or incompatible control run')
        manifests.append(manifest)
        hashes[str(seed)] = digest(run / 'manifest.json')
    return manifests, hashes


def derive_config(smoke=False):
    from rl_project.kl_train import validate_config as validate_shaped
    shaped_path, sparse_path = ROOT / FORMAL_CONTROL, ROOT / SPARSE_CONTROL
    shaped = json.loads(shaped_path.read_text())
    sparse = json.loads(sparse_path.read_text())
    validate_shaped(shaped)
    if sparse != native_config(ROOT / sparse['source_config']):
        raise ValueError('Sparse control source or runtime changed')
    shaped_manifests, shaped_hashes = completed_manifests(shaped, shaped_path, ROOT / FORMAL_RUNS)
    sparse_manifests, sparse_hashes = completed_manifests(sparse, sparse_path, ROOT / SPARSE_RUNS)
    params = check_controls(shaped, sparse, shaped_manifests, sparse_manifests)
    result = dict(sparse, experiment='drawer_visual_sparse_target_kl_v1', target_kl=.02,
                  control_config=FORMAL_CONTROL, control_config_sha256=digest(shaped_path),
                  control_runs=FORMAL_RUNS, control_manifest_sha256=shaped_hashes,
                  secondary_control_config=SPARSE_CONTROL,
                  secondary_control_config_sha256=digest(sparse_path),
                  secondary_control_runs=SPARSE_RUNS,
                  secondary_control_manifest_sha256=sparse_hashes,
                  parent_experiment_source_sha256=digest(ROOT / 'src/rl_project/kl_train.py'),
                  ppo_parameters=params, experiment_source_sha256=digest(Path(__file__)),
                  engineering_smoke=smoke)
    if smoke:
        result.update(phase='engineering', seeds=[997, 998, 999], steps=2048,
                      horizon=8, eval_every=1024, retained_steps=[1024])
    return result


def validate_config(config):
    if config != derive_config(config['engineering_smoke']):
        raise ValueError('Sparse KL experiment differs from its frozen reward ablation')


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

"""Test tanh action mapping against the completed unsquashed gSDE bowl task."""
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
from rl_project.native_train import training_env
from rl_project.gsde_train import validate_config as validate_control
from rl_project.squashed_gsde import EXPERIMENT, SETTINGS, exploration_parameters, ExplorationEvaluation
from rl_project.paths import ROOT


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


EXPLORATION_FIELDS = {'experiment', 'experiment_source_sha256', 'ppo_parameters', 'exploration',
                      'control_config', 'control_config_sha256', 'control_runs',
                      'control_manifest_sha256', 'parent_experiment_source_sha256'}


def check_protocol(control, treatment, smoke=False):
    if (control['experiment'] != 'bowl_gsde_target_kl_v1'
            or control['reward'] != 'bowl_reach_place_potential_v1'
            or control['engineering_smoke'] or control['steps'] != 1003520
            or control['seeds'] != [701, 702, 703]
            or treatment['experiment'] != EXPERIMENT
            or {k:treatment.get('exploration',{}).get(k) for k in SETTINGS} != SETTINGS
            or treatment['ppo_parameters'] != exploration_parameters(control['ppo_parameters'])
            or treatment['ppo_parameters']['target_kl'] != .02):
        raise ValueError('Require completed CNN KL control and only the declared tanh mapping change')
    expected = dict(control)
    if smoke:
        expected.update(phase='engineering', seeds=[997, 998, 999], steps=2048,
                        horizon=8, eval_every=1024, retained_steps=[1024], engineering_smoke=True)
    if {k:v for k,v in expected.items() if k not in EXPLORATION_FIELDS} != {
            k:v for k,v in treatment.items() if k not in EXPLORATION_FIELDS}:
        raise ValueError('A non-exploration protocol field changed')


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
    checks_path = ROOT / 'doc/results/squashed_gsde/preflight/pipeline.json'
    checks = json.loads(checks_path.read_text())
    if (not checks['passed'] or checks['control_config_sha256'] != digest(control_path)
            or checks['synthetic_training_steps'] != 2048):
        raise ValueError('gSDE engineering evidence differs from selected settings')
    spec = dict(SETTINGS, kind='tanh_state_dependent_noise_refresh8_logstd_minus1p4',
                parameter_count=998152, source_sha256=digest(ROOT/'src/rl_project/squashed_gsde.py'),
                engineering_checks_sha256=digest(checks_path))
    result = dict(control, experiment=EXPERIMENT, exploration=spec,
                  ppo_parameters=exploration_parameters(control['ppo_parameters']),
                  parent_experiment_source_sha256=control['experiment_source_sha256'],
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
        raise ValueError('Exploration experiment differs from frozen control or source')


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
        callback = ExplorationEvaluation(evaluation, args.output, config['eval_every'], config['retained_steps'])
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
            callback.noise_file.close()
        for env in (train, evaluation):
            if env is not None:
                env.close()


if __name__ == '__main__':
    main()

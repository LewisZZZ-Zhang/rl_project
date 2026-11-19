"""Compare native 224 cameras with the completed 84-to-224 SigLIP experiment."""
import argparse
import copy
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.ladder_train import fingerprint
from rl_project.native_train import NativeEvaluation
from rl_project.paths import ROOT
from rl_project.siglip_train import validate_config as validate_control, resolve_parameters, encoder_weight_hash
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_resolution import Native224LadderEnv, Native224Siglip

EXPERIMENT = 'bowl_native224_siglip_target_kl_v1'
KIND = 'frozen_siglip_base16_224_native224_bf16_grid2x2'
VISION_FIELDS = {'experiment','experiment_source_sha256','parent_experiment_source_sha256',
                'control_config','control_config_sha256','control_runs','control_manifest_sha256',
                'visual_representation'}
VISION_METADATA = {'kind','source_sha256','parent_source_sha256','engineering_checks_sha256','camera_render_shape'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_protocol(control,treatment,smoke=False):
    a,b = control.get('visual_representation',{}),treatment.get('visual_representation',{})
    if (control['experiment']!='bowl_frozen_siglip_target_kl_v1' or control['engineering_smoke']
            or control['steps']!=1003520 or control['seeds']!=[701,702,703]
            or treatment['experiment']!=EXPERIMENT or a.get('camera_render_shape')!=[3,84,84]
            or b.get('camera_render_shape')!=[3,224,224] or b.get('kind')!=KIND
            or b.get('parent_source_sha256')!=a.get('source_sha256')
            or {k:v for k,v in a.items() if k not in VISION_METADATA}
               !={k:v for k,v in b.items() if k not in VISION_METADATA}):
        raise ValueError('Only native camera resolution and its provenance may change')
    expected=copy.deepcopy(control)
    if smoke:
        expected.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=8,
                        eval_every=1024,retained_steps=[1024],engineering_smoke=True)
    if {k:v for k,v in expected.items() if k not in VISION_FIELDS}!={k:v for k,v in treatment.items() if k not in VISION_FIELDS}:
        raise ValueError('A non-resolution protocol or PPO parameter changed')


def derive_config(control_path,control_runs,smoke=False):
    control=json.loads(control_path.read_text());validate_control(control)
    hashes={}
    for seed in control['seeds']:
        run=control_runs/f'seed{seed}';manifest=json.loads((run/'manifest.json').read_text())
        if (manifest['config']!=control or manifest['config_sha256']!=digest(control_path)
                or manifest['project_dirty'] or manifest['seed']!=seed
                or manifest['ppo']!=dict(control['ppo_parameters'],seed=seed)
                or json.loads((run/'complete.json').read_text())['timesteps']!=control['steps']):
            raise ValueError('Require complete matched SigLIP control')
        hashes[str(seed)]=digest(run/'manifest.json')
    checks_path=ROOT/'doc/results/siglip_resolution/preflight/pipeline.json'
    checks=json.loads(checks_path.read_text());module=ROOT/'src/rl_project/siglip_resolution.py'
    old=control['visual_representation']
    if (not checks['passed'] or checks['module_sha256']!=digest(module)
            or checks['parent_module_sha256']!=old['source_sha256']
            or checks['reference_config_sha256']!=digest(control_path)
            or checks['encoder_weight_sha256']!=old['expected_encoder_weight_sha256']
            or checks['policy_parameters']!=old['trainable_policy_parameter_count']
            or not all(checks['capture'][k] for k in ('paired_physics_states_exact',
                'paired_robot_states_exact','paired_reward_info_and_done_exact'))):
        raise ValueError('Native camera candidate differs from verified engineering source')
    vision=dict(copy.deepcopy(old),kind=KIND,camera_render_shape=[3,224,224],
                source_sha256=digest(module),parent_source_sha256=old['source_sha256'],
                engineering_checks_sha256=digest(checks_path))
    config=dict(copy.deepcopy(control),experiment=EXPERIMENT,visual_representation=vision,
        experiment_source_sha256=digest(Path(__file__)),parent_experiment_source_sha256=control['experiment_source_sha256'],
        control_config=str(control_path.resolve().relative_to(ROOT)),control_config_sha256=digest(control_path),
        control_runs=str(control_runs.resolve().relative_to(ROOT)),control_manifest_sha256=hashes,engineering_smoke=smoke)
    if smoke:
        config.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=8,
                      eval_every=1024,retained_steps=[1024])
    check_protocol(control,config,smoke)
    return config


def validate_config(config):
    if config!=derive_config(ROOT/config['control_config'],ROOT/config['control_runs'],config['engineering_smoke']):
        raise ValueError('Camera resolution experiment differs from frozen provenance')


def load_encoder(config):
    spec=config['visual_representation']
    if (spec['camera_render_shape']!=[3,224,224] or spec['kind']!=KIND
            or digest(ROOT/spec['asset_manifest'])!=spec['asset_manifest_sha256']
            or digest(ROOT/'src/rl_project/siglip_resolution.py')!=spec['source_sha256']
            or digest(ROOT/'src/rl_project/siglip_features.py')!=spec['parent_source_sha256']
            or any(importlib.metadata.version(k)!=v for k,v in spec['runtime_versions'].items())):
        raise ValueError('Native-resolution encoder source, assets or runtime changed')
    encoder=Native224Siglip(ROOT,ROOT/spec['asset_manifest'],spec['precision'],spec['fixed_image_batch'])
    if encoder_weight_hash(encoder.model)!=spec['expected_encoder_weight_sha256']:
        raise ValueError('Loaded encoder weight hash differs')
    return encoder


def make_env(task,split,horizon,vision=True,monitor_path=None):
    return Monitor(Native224LadderEnv(task,split,horizon,vision),filename=monitor_path,
                   info_keywords=('is_success','goal_gap'))


def training_env(config,path):
    if config['task']!='place_bowl' or config['observation_mode']!='proprio8_rgb' or config['reward']!='bowl_reach_place_potential_v1':
        raise ValueError('Require unchanged visual bowl reward')
    from rl_project.bowl_reward_train import BowlProgressReward
    env=BowlProgressReward(Native224LadderEnv(config['task'],'train',config['horizon']))
    return Monitor(env,filename=path,info_keywords=('is_success','goal_gap','native_return'))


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
                    environment_protocol='v2', image_shape=[3, 224, 224],
                    visual_encoder='shared frozen SigLIP, 2x2 spatial pooling, trainable 128-dim camera projections',
                    policy_initialization='PPO projection and actor/critic from scratch; visual encoder pretrained and frozen',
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
        encoder = load_encoder(config)
        train = SiglipVectorObservations(train,encoder)
        evaluation = SiglipVectorObservations(evaluation,encoder)
        model = PPO('MultiInputPolicy', train, verbose=1, **resolve_parameters(params))
        optimizer_steps = [0]
        def record_step(*unused):
            optimizer_steps[0] += 1
        hook = model.policy.optimizer.register_step_post_hook(record_step)
        model.set_logger(configure(str(args.output), ['stdout', 'csv']))
        callback = NativeEvaluation(evaluation, args.output, config['eval_every'], config['retained_steps'])
        started = time.perf_counter()
        model.learn(config['steps'], callback=callback)
        elapsed = time.perf_counter()-started
        hook.remove()
        model.save(args.output / 'final_model')
        train.save(args.output / 'final_vecnormalize.pkl')
        (args.output / 'optimizer_steps.json').write_text(json.dumps(dict(
            optimizer_steps=optimizer_steps[0], target_kl=model.target_kl,
            maximum_without_early_stop=(config['steps'] // (params['n_steps'] * config['envs']))
                * params['n_epochs'] * (params['n_steps'] * config['envs'] // params['batch_size']),
            sb3_epoch_counter=model._n_updates), indent=2))
        final_hash = encoder_weight_hash(encoder.model)
        spec = config['visual_representation']
        if final_hash != spec['expected_encoder_weight_sha256'] or any(p.requires_grad for p in encoder.model.parameters()):
            raise RuntimeError('Frozen visual weights changed during training')
        (args.output/'encoder_checks.json').write_text(json.dumps(dict(
            expected_weight_sha256=spec['expected_encoder_weight_sha256'], final_weight_sha256=final_hash,
            frozen_parameters=sum(p.numel() for p in encoder.model.parameters()),
            trainable_encoder_parameters=sum(p.numel() for p in encoder.model.parameters() if p.requires_grad),
            trainable_policy_parameters=sum(p.numel() for p in model.policy.parameters()),
            encoding_calls=encoder.calls, actual_encoded_images=encoder.images,
            training_wall_seconds_including_evaluations=elapsed, loading_info=encoder.loading_info),indent=2)+'\n')
        (args.output / 'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train, evaluation):
            if env is not None:
                env.close()


if __name__ == '__main__':
    main()

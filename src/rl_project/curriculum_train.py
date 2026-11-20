"""Fixed-prefix curriculum against the completed edge-grasp pose PPO control."""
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
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from rl_project.ladder_train import fingerprint, make_env
from rl_project.native_train import NativeEvaluation
from rl_project.grasp_pose_train import validate_config as validate_control
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.curriculum_env import CurriculumLadderEnv, PREFIXES, ORIGINAL_PROBABILITY
from rl_project.paths import ROOT

EXPERIMENT='bowl_prefix_curriculum_target_kl_v1'
CHANGED_FIELDS={'experiment','experiment_source_sha256','control_config','control_config_sha256',
                'control_runs','control_manifest_sha256','curriculum'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def curriculum_spec():
    return dict(kind='fixed_scripted_prefix_reverse_curriculum_v1',prefix_steps=list(PREFIXES),
        progress='worker_learner_steps / (total_policy_steps / envs)',equal_budget_stages=5,
        original_start_probability_before_final_stage=ORIGINAL_PROBABILITY,
        final_stage_original_start_probability=1.,stage_update='at_episode_reset',
        original_training_state_ids=list(range(30)),filter_failed_teacher_states=False,
        teacher_actions_in_ppo_rollout=False,teacher_rewards_in_training_return=False,
        physical_horizon_includes_prefix=True,validation_prefix_steps=0,
        teacher_camera_observations_discarded=True,
        source_sha256=digest(ROOT/'src/rl_project/curriculum_env.py'),
        audit_source_sha256=digest(ROOT/'src/rl_project/curriculum_audit.py'),
        parent_trainer_sha256=digest(ROOT/'src/rl_project/grasp_pose_train.py'),
        scripted_reference_sha256=digest(ROOT/'doc/results/bowl_grasp_geometry/full_placement_transfer/summary.json'))


def check_protocol(control,treatment,smoke=False):
    if (control['experiment']!='bowl_edge_grasp_pose_target_kl_v1'
            or control['engineering_smoke'] or control['steps']!=1003520
            or control['seeds']!=[701,702,703] or control['horizon']!=250
            or treatment['experiment']!=EXPERIMENT or treatment.get('curriculum')!=curriculum_spec()
            or treatment['ppo_parameters']!=control['ppo_parameters']):
        raise ValueError('Require complete method-11 control and unchanged PPO/reward/vision')
    expected=dict(control)
    if smoke:
        expected.update(phase='engineering',seeds=[997,998,999],steps=2048,
                        eval_every=1024,retained_steps=[1024],engineering_smoke=True)
    if {k:v for k,v in expected.items() if k not in CHANGED_FIELDS}!={k:v for k,v in treatment.items() if k not in CHANGED_FIELDS}:
        raise ValueError('A field outside training initialization changed')
    if treatment['steps']%treatment['envs']:
        raise ValueError('Worker learner budgets must be exact integers')


def derive_config(control_path,control_runs,smoke=False):
    control=json.loads(control_path.read_text());validate_control(control)
    hashes={}
    for seed in control['seeds']:
        run=control_runs/f'seed{seed}'
        manifest=json.loads((run/'manifest.json').read_text())
        if (manifest['config']!=control or manifest['config_sha256']!=digest(control_path)
                or manifest['project_dirty'] or manifest['seed']!=seed
                or manifest['ppo']!=dict(control['ppo_parameters'],seed=seed)
                or json.loads((run/'complete.json').read_text())['timesteps']!=control['steps']):
            raise ValueError('Incomplete or incompatible method-11 control')
        hashes[str(seed)]=digest(run/'manifest.json')
    result=dict(control,experiment=EXPERIMENT,experiment_source_sha256=digest(Path(__file__)),
        control_config=str(control_path.resolve().relative_to(ROOT)),control_config_sha256=digest(control_path),
        control_runs=str(control_runs.resolve().relative_to(ROOT)),control_manifest_sha256=hashes,
        curriculum=curriculum_spec(),engineering_smoke=smoke)
    if smoke:
        result.update(phase='engineering',seeds=[997,998,999],steps=2048,
                      eval_every=1024,retained_steps=[1024])
    check_protocol(control,result,smoke)
    return result


def validate_config(config):
    if config!=derive_config(ROOT/config['control_config'],ROOT/config['control_runs'],config['engineering_smoke']):
        raise ValueError('Curriculum differs from frozen control, script or sources')


def training_env(config,path):
    base=CurriculumLadderEnv(config['steps']//config['envs'],horizon=config['horizon'],vision=True,
                            ledger_path=f'{path}.curriculum.jsonl')
    return Monitor(GraspPoseReward(base),filename=path,
        info_keywords=('is_success','goal_gap','native_return','curriculum_prefix_steps',
                       'curriculum_stage','curriculum_original_start'))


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
                    training_initialization=config['curriculum'],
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
        counters=train.env_method('counters')
        if sum(row['learner_steps'] for row in counters)!=model.num_timesteps:
            raise ValueError('Teacher steps leaked into PPO budget or learner counters differ')
        (args.output/'curriculum_counters.json').write_text(json.dumps(dict(
            workers=counters,policy_steps=sum(r['learner_steps'] for r in counters),
            teacher_steps=sum(r['teacher_steps'] for r in counters),
            teacher_worker_seconds=sum(r['teacher_seconds'] for r in counters),
            note='Extra scripted reset work; worker seconds are summed, not wall time. Includes automatic resets at rollout end.'),indent=2)+'\n')
        (args.output / 'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if callback is not None:
            callback.log_file.close()
        for env in (train, evaluation):
            if env is not None:
                env.close()


if __name__ == '__main__':
    main()

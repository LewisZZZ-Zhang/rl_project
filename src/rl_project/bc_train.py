"""Initialize the fixed bowl PPO policy from training-only demonstrations."""
import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv,VecNormalize,sync_envs_normalization
from rl_project.paths import ROOT
from rl_project.ladder_train import fingerprint,make_env
from rl_project.native_train import NativeEvaluation
from rl_project.grasp_pose_train import training_env,validate_config as validate_control
from rl_project.sparse_kl_train import completed_manifests
from rl_project.bc_initialize import load_data,fit_actor,value_head_hash

EXPERIMENT='bowl_bc_initialized_ppo_v1'
CONTROL='configs/native-5090/grasp-pose/formal.json'
CONTROL_RUNS='outputs/grasp_pose/formal/runs'
DATA='outputs/bowl_demonstrations/frozen_teacher_v1'
ARCHIVE='doc/results/bowl_demonstrations/frozen_teacher_v1'
CHANGED_FIELDS={'experiment','experiment_source_sha256','control_config','control_config_sha256',
                'control_runs','control_manifest_sha256','bc_initialization'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def bc_spec():
    source=ROOT/DATA;archive=ROOT/ARCHIVE
    summary=json.loads((source/'summary.json').read_text());verification=json.loads((archive/'verification.json').read_text())
    if (digest(source/'summary.json')!=digest(archive/'summary.json') or not verification['passed']
            or not summary['all_repeats_exact'] or summary['protocol']['initial_state_ids']!=list(range(30))
            or summary['protocol']['initial_state_split']!='train' or summary['ppo_transitions']!=0
            or verification['independent_repeated_episodes']!=60):raise ValueError('Unverified training-only dataset')
    selected=[r['initial_state_id'] for r in summary['episodes'] if r['native_success']]
    if selected!=[s for s in range(30) if s!=28]:raise ValueError('Frozen successful demonstration selection changed')
    samples=sum(r['steps'] for r in summary['episodes'] if r['native_success'])
    if samples!=6369:raise ValueError('Unexpected demonstration budget')
    return dict(kind='supervised_gaussian_actor_initialization',dataset_root=DATA,
        dataset_summary_sha256=digest(source/'summary.json'),dataset_protocol_sha256=digest(source/'protocol.json'),
        source_sha256=digest(ROOT/'src/rl_project/bc_initialize.py'),
        audit_source_sha256=digest(ROOT/'src/rl_project/bc_audit.py'),
        parent_trainer_sha256=digest(ROOT/'src/rl_project/grasp_pose_train.py'),
        selected_state_ids=selected,excluded_failure_state_ids=[28],all_failure_data_retained=True,
        selected_transitions=samples,gradient_steps=10000,batch_size=256,learning_rate=.0003,adam_eps=1e-5,
        loss='negative_log_likelihood',action_std_min=.1,action_std_max=1.,max_grad_norm=.5,
        sample_rng_offset=100000,gradient_sampling='uniform transitions with replacement',
        development_state_ids=[],checkpoint_selection='fixed last supervised update',
        observation_normalization='fit selected action-before states, then continue online during PPO',
        independent_critic_heads='unchanged from initialization',ppo_optimizer='fresh; no BC optimizer state',
        ppo_initialization='original task states; no teacher prefix or replayed demonstrations in PPO',
        bc_evaluation='saved BC checkpoint before PPO reset; original validation states 30-39',
        teacher_collection_physical_steps=summary['collection_physical_action_steps'])


def check_protocol(control,treatment,smoke=False):
    if (control['experiment']!='bowl_edge_grasp_pose_target_kl_v1' or control['engineering_smoke']
            or treatment['experiment']!=EXPERIMENT or treatment['bc_initialization']!=bc_spec()
            or treatment['ppo_parameters']!=control['ppo_parameters']):raise ValueError('Unexpected BC intervention')
    expected=dict(control)
    if smoke:expected.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=250,
        eval_every=1024,retained_steps=[1024],engineering_smoke=True)
    if {k:v for k,v in expected.items() if k not in CHANGED_FIELDS}!={k:v for k,v in treatment.items() if k not in CHANGED_FIELDS}:
        raise ValueError('Changed non-initialization protocol field')


def derive_config(smoke=False):
    path=ROOT/CONTROL;control=json.loads(path.read_text());validate_control(control)
    _,hashes=completed_manifests(control,path,ROOT/CONTROL_RUNS)
    result=dict(control,experiment=EXPERIMENT,experiment_source_sha256=digest(Path(__file__)),
        control_config=CONTROL,control_config_sha256=digest(path),control_runs=CONTROL_RUNS,
        control_manifest_sha256=hashes,bc_initialization=bc_spec(),engineering_smoke=smoke)
    if smoke:result.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=250,eval_every=1024,retained_steps=[1024])
    check_protocol(control,result,smoke);return result


def validate_config(config):
    if config!=derive_config(config['engineering_smoke']):raise ValueError('BC configuration or sources changed')


def evaluate_initialization(model,train,evaluation,path,config):
    if model.num_timesteps or model._n_updates or model.policy.optimizer.state:raise ValueError('BC evaluation must precede PPO')
    sync_envs_normalization(train,evaluation)
    with path.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['evaluation','step','episode','return','success','goal_gap','goal_gap_unit','initial_state_id'])
        writer.writeheader()
        for episode,state in enumerate(config['eval_state_ids']):
            evaluation.seed(10000+episode);evaluation.set_options({'initial_state_id':state});obs=evaluation.reset();total=0.
            while True:
                action,_=model.predict(obs,deterministic=True);obs,reward,done,info=evaluation.step(action);total+=float(reward[0])
                if done[0]:
                    row=info[0];writer.writerow(dict(evaluation=0,step=0,episode=episode,**{'return':total},success=float(row['is_success']),
                        **{k:row[k] for k in ('goal_gap','goal_gap_unit','initial_state_id')}));break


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
                    visual_encoder='two BC-initialized NatureCNNs, 128 features each',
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
        bc_started=time.perf_counter()
        demonstrations=load_data(ROOT/config['bc_initialization']['dataset_root'],config['bc_initialization']['selected_state_ids'])
        before=value_head_hash(model.policy)
        bc,bc_optimizer=fit_actor(model,train,demonstrations,None,
            steps=config['bc_initialization']['gradient_steps'],seed=args.seed,log_path=args.output/'bc_metrics.jsonl')
        del demonstrations
        model.policy.optimizer.zero_grad(set_to_none=True)
        model.save(args.output/'bc_model');train.save(args.output/'bc_vecnormalize.pkl')
        torch.save(bc_optimizer,args.output/'bc_optimizer.pt')
        del bc_optimizer
        bc.update(initial_critic_heads_sha256=before,bc_critic_heads_sha256=value_head_hash(model.policy),
            model_sha256=digest(args.output/'bc_model.zip'),normalization_sha256=digest(args.output/'bc_vecnormalize.pkl'),
            source_dataset_sha256=config['bc_initialization']['dataset_summary_sha256'],
            selected_state_ids=config['bc_initialization']['selected_state_ids'],
            action_std=model.policy.log_std.detach().exp().cpu().tolist(),
            seconds=time.perf_counter()-bc_started)
        evaluate_initialization(model,train,evaluation,args.output/'bc_validation.csv',config)
        bc['validation_sha256']=digest(args.output/'bc_validation.csv')
        (args.output/'bc_initialization.json').write_text(json.dumps(bc,indent=2)+'\n')
        train.training=True
        torch.cuda.empty_cache()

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

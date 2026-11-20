"""Reuse method15 and add a fixed demonstration NLL on actual PPO updates."""
import argparse
import copy
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.bc_train import evaluate_initialization
from rl_project.bc_initialize import tensor_hash,load_data
from rl_project.bc_lr_train import BC_FILES,digest,read,require,validate_config as validate_parent
from rl_project.sparse_kl_train import completed_manifests
from rl_project.grasp_pose_train import training_env
from rl_project.ladder_train import fingerprint,make_env
from rl_project.native_train import NativeEvaluation
from rl_project.ppo_aux_bc import AuxiliaryBCPPO,UPSTREAM_TRAIN_SHA256

EXPERIMENT='bowl_ppo_auxiliary_bc_v1'
CONTROL='configs/native-5090/bc-learning-rate/formal.json'
CONTROL_RUNS='outputs/bc_learning_rate/formal/runs'
CHANGED={'experiment','experiment_source_sha256','control_config','control_config_sha256',
         'control_runs','control_manifest_sha256','auxiliary_bc'}


def auxiliary_spec():
    gate=ROOT/'doc/results/aux_bc/zero_coefficient/verification.json'
    proof=read(gate)
    require(proof['passed'] and proof['engineering_ppo_transitions']==6144 and proof['new_supervised_updates']==0
        and proof['auxiliary_source_sha256']==digest(ROOT/'src/rl_project/ppo_aux_bc.py')
        and [r['seed'] for r in proof['seeds']]==[997,998,999]
        and all(r['maximum_parameter_difference']==0 and r['optimizer_state_exact']
            and r['observation_and_return_normalization_exact'] and r['checkpoint_reload_exact'] for r in proof['seeds']),
        'Require exact three-seed coefficient-zero equivalence')
    return dict(kind='fixed_demonstration_nll_per_actual_joint_optimizer_step',coefficient=.1,batch_size=256,
        sample_rng_offset=200000,sampling='uniform transitions with replacement; independent NumPy Generator',
        source_sha256=digest(ROOT/'src/rl_project/ppo_aux_bc.py'),
        audit_source_sha256=digest(ROOT/'src/rl_project/aux_bc_audit.py'),
        parent_trainer_sha256=digest(ROOT/'src/rl_project/bc_lr_train.py'),
        upstream_ppo_train_sha256=UPSTREAM_TRAIN_SHA256,zero_equivalence_sha256=digest(gate),
        observation_normalization='current online PPO state RMS; demonstrations never update statistics',
        optimizer='single joint PPO+coefficient*NLL step after the original PPO KL check',
        log_std='trainable; no extra clamp or change to initial variance',
        data='same 6369 transitions from 29 successful training-state demonstrations; no additional data',
        accounting='bc_reuse.new_supervised_updates means initialization only; auxiliary batches/exposures recorded separately',
        matched_bc_continuation=dict(required=True,source_sha256=digest(ROOT/'scripts/continue_aux_bc_control.py'),
            batch_rule='same count and same private-RNG sequence as actual joint BC batches for each seed',
            coefficient=.1,learning_rate=3e-5,normalization='frozen original BC normalization',
            ppo_environment_transitions=0,optimizer='fresh saved PPO Adam; NLL only; max_grad_norm 0.5',
            checkpoint_selection='final matched batch; original validation states 30-39',
            limitation='Online normalization also differs; comparison does not isolate PPO loss alone'))


def derive_config(smoke=False):
    path=ROOT/CONTROL;control=read(path);validate_parent(control)
    parent=read(ROOT/'configs/native-5090/bc-learning-rate/smoke.json') if smoke else control
    validate_parent(parent)
    _,hashes=completed_manifests(control,path,ROOT/CONTROL_RUNS)
    result=copy.deepcopy(parent)
    result.update(experiment=EXPERIMENT,experiment_source_sha256=digest(Path(__file__)),
        control_config=CONTROL,control_config_sha256=digest(path),control_runs=CONTROL_RUNS,
        control_manifest_sha256=hashes,auxiliary_bc=auxiliary_spec())
    require({k:v for k,v in result.items() if k not in CHANGED}=={k:v for k,v in parent.items() if k not in CHANGED},
            'An additional intervention changed relative to method15')
    return result


def validate_config(config):
    require(config==derive_config(config['engineering_smoke']),'Frozen auxiliary BC protocol changed')


def compare_initialization_csv(source,replayed):
    a=list(csv.DictReader(source.open()));b=list(csv.DictReader(replayed.open()))
    require(len(a)==len(b)==10,'Incomplete BC-only revalidation')
    for x,y in zip(a,b):
        for key in ('evaluation','step','episode','return','success','initial_state_id','goal_gap'):
            require(abs(float(x[key])-float(y[key]))<=1e-7,'Reused BC-only evaluation differs: '+key)


def load_initializer(run,train,config,seed):
    model=AuxiliaryBCPPO.load(run/'bc_model.zip',env=train,device='cuda',learning_rate=config['learning_rate'])
    # Loading restores Adam parameter groups from the old checkpoint; apply the new constant rate explicitly.
    for group in model.policy.optimizer.param_groups:group['lr']=config['learning_rate']
    require(model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state and model.seed==seed
            and model.n_envs==config['envs'] and tensor_hash(model.policy.state_dict())==config['bc_reuse']['seeds'][str(seed)]['policy_tensor_sha256'],
            'Reused initialization changed policy, seed, counters or optimizer state')
    for key,expected in config['ppo_parameters'].items():
        if key=='device':continue
        actual=getattr(model,key)
        if callable(actual):actual=actual(1.)
        require(actual==expected,'Loaded PPO parameter differs: '+key)
    require(all(model.lr_schedule(x)==config['learning_rate'] for x in (0.,.5,1.)),'Nonconstant learning-rate schedule')
    return model


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    content=args.config.read_bytes();config=json.loads(content);validate_config(config)
    require(args.seed in config['seeds'] and torch.cuda.is_available(),'Require planned seed and CUDA')
    dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip())
    require(not dirty or config['engineering_smoke'],'Commit the formal protocol before starting')
    args.output.mkdir(parents=True,exist_ok=False);params=dict(config['ppo_parameters'],seed=args.seed)
    manifest=dict(config=config,config_sha256=hashlib.sha256(content).hexdigest(),ppo=params,seed=args.seed,fingerprint=fingerprint(),
        reward=config['reward'],observation_mode=config['observation_mode'],observation_dim=8,environment_protocol='v2',image_shape=[3,84,84],
        visual_encoder='Same saved BC-initialized NatureCNNs; fixed auxiliary BC during PPO',test_evaluated=False,
        checkpoint_selection='fixed-budget final',project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=dirty)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copytree(ROOT/'src/rl_project',args.output/'source',ignore=shutil.ignore_patterns('__pycache__'))
    source=ROOT/config['bc_reuse']['source_runs']/f'seed{args.seed}'
    for name in BC_FILES:
        shutil.copy2(source/name,args.output/name)
        require(digest(args.output/name)==config['bc_reuse']['seeds'][str(args.seed)]['files_sha256'][name],'Initialization copy changed')
    torch.set_num_threads(1);train=evaluation=callback=model=None
    try:
        raw=SubprocVecEnv([partial(training_env,config,str(args.output/f'train_{i}')) for i in range(config['envs'])],start_method='spawn')
        train=VecNormalize.load(args.output/'bc_vecnormalize.pkl',raw);train.training=False
        evaluation=VecNormalize(DummyVecEnv([partial(make_env,config['task'],'validation',config['horizon'],True)]),training=False,norm_reward=False,norm_obs_keys=['state'])
        model=load_initializer(args.output,train,config,args.seed)
        evaluate_initialization(model,train,evaluation,args.output/'bc_revalidation.csv',config)
        compare_initialization_csv(args.output/'bc_validation.csv',args.output/'bc_revalidation.csv')
        reuse=dict(source_run=str(source.relative_to(ROOT)),copied_files_sha256=config['bc_reuse']['seeds'][str(args.seed)]['files_sha256'],
            initial_policy_tensor_sha256=tensor_hash(model.policy.state_dict()),initial_norm_count=float(train.obs_rms['state'].count),
            new_supervised_updates=0,inherited_supervised_updates=10000,ppo_optimizer_empty=not bool(model.policy.optimizer.state),
            learning_rate_before_training=config['learning_rate'],bc_revalidation_sha256=digest(args.output/'bc_revalidation.csv'))
        (args.output/'initialization_reuse.json').write_text(json.dumps(reuse,indent=2)+'\n')
        data=load_data(ROOT/config['bc_initialization']['dataset_root'],config['bc_initialization']['selected_state_ids'])
        model.configure_auxiliary(config['auxiliary_bc']['coefficient'],data,train,args.output/'auxiliary_batches.jsonl')
        del data
        train.training=True;torch.cuda.empty_cache();updates=[0];checked=[0];observed=set()
        def before_step(optimizer,*unused):
            for group in optimizer.param_groups:
                require(group['lr']==config['learning_rate'],'Optimizer used an unplanned learning rate')
                observed.add(group['lr'])
            checked[0]+=1
        def after_step(*unused):updates[0]+=1
        pre=model.policy.optimizer.register_step_pre_hook(before_step);post=model.policy.optimizer.register_step_post_hook(after_step)
        model.set_logger(configure(str(args.output),['stdout','csv']))
        callback=NativeEvaluation(evaluation,args.output,config['eval_every'],config['retained_steps'])
        model.learn(config['steps'],callback=callback);pre.remove();post.remove()
        require(checked[0]==updates[0]>0,'Missing optimizer rate checks')
        model.save(args.output/'final_model');train.save(args.output/'final_vecnormalize.pkl')
        (args.output/'optimizer_steps.json').write_text(json.dumps(dict(optimizer_steps=updates[0],target_kl=model.target_kl,
            maximum_without_early_stop=config['steps']//1024*40,sb3_epoch_counter=model._n_updates,
            checked_learning_rate_steps=checked[0],observed_learning_rates=sorted(observed)),indent=2)+'\n')
        require(model.bc_accounting['auxiliary_minibatches']==updates[0]
                and model.bc_accounting['sample_exposures']==256*updates[0], 'Auxiliary steps differ from actual joint optimizer steps')
        accounting=dict(model.bc_accounting,coefficient=model.bc_coefficient,joint_optimizer_steps=updates[0],
            new_initialization_updates=0,inherited_initialization_updates=10000,
            ppo_transitions=model.num_timesteps,auxiliary_log_sha256=digest(args.output/'auxiliary_batches.jsonl'),
            sample_sequence_definition='SHA256 of concatenated little-endian int32 indices in actual update order',
            auxiliary_source_sha256=digest(ROOT/'src/rl_project/ppo_aux_bc.py'))
        (args.output/'auxiliary_accounting.json').write_text(json.dumps(accounting,indent=2)+'\n')
        (args.output/'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if model is not None and hasattr(model,'_bc_stream'):model._bc_stream.close()
        if callback is not None:callback.log_file.close()
        for env in (train,evaluation):
            if env is not None:env.close()


if __name__=='__main__':main()

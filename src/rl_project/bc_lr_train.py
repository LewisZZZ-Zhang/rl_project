"""Reuse the same BC initialization and change only the subsequent PPO rate."""
import argparse
import copy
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
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.bc_train import validate_config as validate_control,evaluate_initialization
from rl_project.bc_initialize import tensor_hash
from rl_project.sparse_kl_train import completed_manifests
from rl_project.grasp_pose_train import training_env
from rl_project.ladder_train import fingerprint,make_env
from rl_project.native_train import NativeEvaluation

EXPERIMENT='bowl_bc_reuse_low_learning_rate_v1'
CONTROL='configs/native-5090/bc-initialization/formal.json'
CONTROL_RUNS='outputs/bc_initialization/formal/runs'
RATE=3e-5
BC_FILES=('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt','bc_initialization.json','bc_validation.csv','bc_metrics.jsonl')
CHANGED={'experiment','experiment_source_sha256','control_config','control_config_sha256','control_runs',
         'control_manifest_sha256','learning_rate','ppo_parameters','bc_reuse'}


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads(path.read_text())

def require(condition,reason):
    if not condition:raise ValueError(reason)


def reuse_spec(smoke):
    archive=ROOT/'doc/results/bc_initialization/final';summary=read(archive/'audit/summary.json')
    campaign=read(archive/'campaign_status.json');proof=read(ROOT/'doc/results/bc_initialization/reuse_preflight/verification.json')
    require(campaign['phase']=='complete' and len(campaign['completed'])==8
            and all(r['exit_code']==0 for r in campaign['completed'])
            and summary['mean_success_rate']<sum(r['bc_initialization']['bc_success_rate'] for r in summary['seeds'])/3
            and proof['passed'] and proof['engineering_ppo_transitions']==6144 and proof['new_supervised_updates']==0
            and [r['seed'] for r in proof['seeds']]==[997,998,999]
            and all(r['policy_parameters_exact'] and r['optimizer_state_exact'] and r['observation_and_return_normalization_exact'] for r in proof['seeds']),
            'Require completed retention failure and exact initialization reuse gate')
    stage=ROOT/'outputs/bc_initialization'/('libero_preflight' if smoke else 'formal')
    source=read(stage/'audit/summary.json');validate_control(source['config'])
    reference=ROOT/'doc/results/bc_initialization'/('libero_preflight' if smoke else 'final')
    require(digest(stage/'audit/summary.json')==digest(reference/'audit/summary.json'),'Source summary differs from published audit')
    require(source['config']['engineering_smoke']==smoke and read(stage/'status.json')['phase']=='complete','Incomplete initializer source')
    seeds={}
    for row in source['seeds']:
        seed=row['seed'];run=stage/'runs'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(manifest['config']==source['config'] and not manifest['project_dirty']
                and read(run/'complete.json')['timesteps']==source['config']['steps'],'Changed initialization source run')
        hashes={name:digest(run/name) for name in BC_FILES}
        require(hashes['bc_model.zip']==row['bc_initialization']['bc_model_sha256']
                and hashes['bc_vecnormalize.pkl']==row['bc_initialization']['bc_normalization_sha256'],'Changed BC checkpoint')
        _,parameters,_=load_from_zip_file(run/'bc_model.zip',device='cpu')
        seeds[str(seed)]=dict(files_sha256=hashes,source_manifest_sha256=digest(run/'manifest.json'),
                             policy_tensor_sha256=tensor_hash(parameters['policy']))
    return dict(source_runs=str((stage/'runs').relative_to(ROOT)),source_summary_sha256=digest(stage/'audit/summary.json'),
        seeds=seeds,new_supervised_updates=0,inherited_supervised_updates_per_seed=10000,
        reuse_gate_sha256=digest(ROOT/'doc/results/bc_initialization/reuse_preflight/verification.json'),
        audit_source_sha256=digest(ROOT/'src/rl_project/bc_lr_audit.py'),
        evaluation='Re-evaluate unchanged BC-only model before PPO reset; source BC files copied byte-for-byte',
        optimization='Identical initializer, optimizer initially empty, constant PPO learning rate 3e-5; all other parameters unchanged')


def check_protocol(control,treatment,smoke=False):
    require(control['experiment']=='bowl_bc_initialized_ppo_v1' and not control['engineering_smoke']
            and control['learning_rate']==3e-4 and treatment['experiment']==EXPERIMENT
            and treatment['learning_rate']==RATE,'Unexpected learning-rate intervention')
    expected=copy.deepcopy(control)
    if smoke:expected.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=250,eval_every=1024,retained_steps=[1024],engineering_smoke=True)
    params=dict(control['ppo_parameters'],learning_rate=RATE)
    require(treatment['ppo_parameters']==params,'A PPO parameter other than learning rate changed')
    require({k:v for k,v in treatment.items() if k not in CHANGED}=={k:v for k,v in expected.items() if k not in CHANGED},'Non-rate experiment field changed')
    require(treatment['bc_reuse']==reuse_spec(smoke),'Changed reused initialization or accounting')


def derive_config(smoke=False):
    path=ROOT/CONTROL;control=read(path);validate_control(control)
    _,hashes=completed_manifests(control,path,ROOT/CONTROL_RUNS)
    result=copy.deepcopy(control)
    result.update(experiment=EXPERIMENT,experiment_source_sha256=digest(Path(__file__)),learning_rate=RATE,
        ppo_parameters=dict(control['ppo_parameters'],learning_rate=RATE),control_config=CONTROL,
        control_config_sha256=digest(path),control_runs=CONTROL_RUNS,control_manifest_sha256=hashes,
        bc_reuse=reuse_spec(smoke),engineering_smoke=smoke)
    if smoke:result.update(phase='engineering',seeds=[997,998,999],steps=2048,horizon=250,eval_every=1024,retained_steps=[1024])
    check_protocol(control,result,smoke);return result


def validate_config(config):
    require(config==derive_config(config['engineering_smoke']),'Frozen reused-BC learning-rate protocol changed')


def compare_initialization_csv(source,replayed):
    a=list(csv.DictReader(source.open()));b=list(csv.DictReader(replayed.open()))
    require(len(a)==len(b)==10,'Incomplete BC-only revalidation')
    for x,y in zip(a,b):
        for key in ('evaluation','step','episode','return','success','initial_state_id','goal_gap'):
            require(abs(float(x[key])-float(y[key]))<=1e-7,'Reused BC-only evaluation differs: '+key)


def load_initializer(run,train,config,seed):
    model=PPO.load(run/'bc_model.zip',env=train,device='cuda',learning_rate=config['learning_rate'])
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
        visual_encoder='Same saved BC-initialized NatureCNNs; no new supervised updates',test_evaluated=False,
        checkpoint_selection='fixed-budget final',project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=dirty)
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copytree(ROOT/'src/rl_project',args.output/'source',ignore=shutil.ignore_patterns('__pycache__'))
    source=ROOT/config['bc_reuse']['source_runs']/f'seed{args.seed}'
    for name in BC_FILES:
        shutil.copy2(source/name,args.output/name)
        require(digest(args.output/name)==config['bc_reuse']['seeds'][str(args.seed)]['files_sha256'][name],'Initialization copy changed')
    torch.set_num_threads(1);train=evaluation=callback=None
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
        (args.output/'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps)))
    finally:
        if callback is not None:callback.log_file.close()
        for env in (train,evaluation):
            if env is not None:env.close()


if __name__=='__main__':main()

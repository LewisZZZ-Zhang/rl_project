"""Require coefficient-zero auxiliary PPO to exactly reproduce method15 engineering."""
import argparse
import csv
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import DummyVecEnv,SubprocVecEnv,VecNormalize
from rl_project.bc_initialize import tensor_hash
from rl_project.bc_train import evaluate_initialization
from rl_project.bc_lr_train import validate_config
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.grasp_pose_train import training_env
from rl_project.ladder_train import make_env
from rl_project.native_train import NativeEvaluation
from rl_project.paths import ROOT

SOURCE = ROOT/'outputs/bc_learning_rate/libero_preflight'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())


def require(condition,reason):
    if not condition:raise ValueError(reason)


def compare_csv(left,right,fields,tolerance=1e-7):
    def rows(p):
        with p.open() as stream:return list(csv.DictReader(line for line in stream if not line.startswith('#')))
    a,b=rows(left),rows(right)
    require(len(a)==len(b),'CSV coverage differs')
    for x,y in zip(a,b):
        for key in fields:
            if key=='is_success':require(x[key]==y[key],'Native training success differs')
            else:require(abs(float(x[key])-float(y[key]))<=tolerance,'CSV field differs: '+key)
    return len(a)


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def run_seed(seed,output,summary):
    cfg=summary['config'];reference=SOURCE/'runs'/f'seed{seed}'
    row=next(r for r in summary['seeds'] if r['seed']==seed)
    require(sha(reference/'bc_model.zip')==row['bc_initialization']['bc_model_sha256']
            and sha(reference/'bc_vecnormalize.pkl')==row['bc_initialization']['bc_normalization_sha256'],'Changed BC initialization')
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    started=time.time();train=evaluation=callback=None
    provenance=dict(engineering_only=True,seed=seed,initialization_reused=True,new_supervised_updates=0,ppo_steps=2048,
        learning_rate=cfg['ppo_parameters']['learning_rate'],source_stage_summary_sha256=sha(SOURCE/'audit/summary.json'),
        source_bc_model_sha256=sha(reference/'bc_model.zip'),source_bc_normalization_sha256=sha(reference/'bc_vecnormalize.pkl'),
        source_sha256=sha(Path(__file__)),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip()),started_at=started)
    (output/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    try:
        raw=SubprocVecEnv([partial(training_env,cfg,str(output/f'train_{i}')) for i in range(cfg['envs'])],start_method='spawn')
        train=VecNormalize.load(reference/'bc_vecnormalize.pkl',raw);train.training=False
        evaluation=VecNormalize(DummyVecEnv([partial(make_env,cfg['task'],'validation',cfg['horizon'],True)]),training=False,norm_reward=False,norm_obs_keys=['state'])
        model=AuxiliaryBCPPO.load(reference/'bc_model.zip',env=train,device='cuda',learning_rate=cfg['learning_rate'])
        for group in model.policy.optimizer.param_groups:group['lr']=cfg['learning_rate']
        model.configure_auxiliary(0.)
        require(model.seed==seed and model.n_envs==4 and model.num_timesteps==model._n_updates==0
                and not model.policy.optimizer.state and model.learning_rate==cfg['ppo_parameters']['learning_rate']
                and model.lr_schedule(1.)==cfg['ppo_parameters']['learning_rate'],'Loaded initializer has different PPO state')
        initial_hash=tensor_hash(model.policy.state_dict())
        evaluate_initialization(model,train,evaluation,output/'bc_validation.csv',cfg)
        compare_csv(reference/'bc_validation.csv',output/'bc_validation.csv',('step','episode','return','success','goal_gap','initial_state_id'))
        train.training=True;torch.cuda.empty_cache();optimizer_steps=[0]
        def count(*unused):optimizer_steps[0]+=1
        hook=model.policy.optimizer.register_step_post_hook(count)
        model.set_logger(configure(str(output),['stdout','csv']))
        callback=NativeEvaluation(evaluation,output,cfg['eval_every'],cfg['retained_steps'])
        model.learn(cfg['steps'],callback=callback);hook.remove()
        model.save(output/'final_model');train.save(output/'final_vecnormalize.pkl')
        result=dict(provenance,initial_policy_tensor_sha256=initial_hash,optimizer_steps=optimizer_steps[0],
                    final_policy_tensor_sha256=tensor_hash(model.policy.state_dict()),ended_at=time.time(),passed=False)
        old=PPO.load(reference/'final_model.zip',device='cpu')
        result['reference_policy_tensor_sha256']=tensor_hash(old.policy.state_dict())
        result['maximum_parameter_difference']=max(float((v.detach().cpu()-old.policy.state_dict()[k].detach().cpu()).abs().max()) for k,v in model.policy.state_dict().items())
        with (reference/'final_vecnormalize.pkl').open('rb') as stream:old_norm=pickle.load(stream)
        result['normalization_exact']=all(np.array_equal(getattr(train.obs_rms['state'],k),getattr(old_norm.obs_rms['state'],k)) for k in ('mean','var','count'))
        (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        require(result['maximum_parameter_difference']==0 and result['normalization_exact'],'Saved BC reuse changed the control training trajectory')
        require(optimizer_steps[0]==read(reference/'optimizer_steps.json')['optimizer_steps']
                and model._n_updates==old._n_updates and model.num_timesteps==cfg['steps'],'PPO update counts differ')
        result['validation_rows_matched']=compare_csv(reference/'validation.csv',output/'validation.csv',('evaluation','step','episode','return','success','goal_gap','initial_state_id'))
        result['training_episodes_matched']=sum(compare_csv(reference/f'train_{i}.monitor.csv',output/f'train_{i}.monitor.csv',('r','l','is_success','goal_gap','native_return'),tolerance=1e-6) for i in range(cfg['envs']))
        result.update(passed=True,final_model_sha256=sha(output/'final_model.zip'),final_normalization_sha256=sha(output/'final_vecnormalize.pkl'))
        require(exact(model.policy.optimizer.state_dict(),old.policy.optimizer.state_dict()), 'Adam state differs')
        require(exact(vars(train.ret_rms),vars(old_norm.ret_rms)), 'Return RMS differs')
        for key in ('norm_obs','norm_reward','clip_obs','clip_reward','gamma','epsilon','norm_obs_keys','training'):
            require(getattr(train,key)==getattr(old_norm,key), 'Normalization setting differs: '+key)
        require(model.bc_coefficient==0 and model.bc_accounting['auxiliary_minibatches']==0
                and not hasattr(model,'_bc_stream'), 'Zero coefficient consumed demonstrations')
        reloaded=AuxiliaryBCPPO.load(output/'final_model.zip',device='cpu')
        require(tensor_hash(reloaded.policy.state_dict())==result['final_policy_tensor_sha256']
                and reloaded.bc_accounting==model.bc_accounting and reloaded.bc_coefficient==0,
                'Reload changed auxiliary configuration or policy')
        result.update(policy_parameters_exact=True,optimizer_state_exact=True,
            observation_and_return_normalization_exact=True,new_supervised_updates=0,
            auxiliary_minibatches=0,auxiliary_coefficient=0.,checkpoint_reload_exact=True)
        (output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
        (output/'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps))+'\n')
        print(json.dumps(result))
    finally:
        if callback is not None:callback.log_file.close()
        for env in (train,evaluation):
            if env is not None:env.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seed',type=int,choices=[997,998,999]);args=parser.parse_args()
    summary=read(SOURCE/'audit/summary.json');cfg=summary['config'];validate_config(cfg)
    require(cfg['engineering_smoke'] and cfg['seeds']==[997,998,999] and cfg['steps']==2048
            and cfg['horizon']==250 and read(SOURCE/'status.json')['phase']=='complete','Engineering control not complete')
    if args.seed is not None:return run_seed(args.seed,args.output,summary)
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Freeze source before probe')
    args.output.mkdir(parents=True,exist_ok=False)
    from run_visual_pilots import run_seed_jobs
    run_seed_jobs(cfg,args.output,3,lambda seed: [sys.executable,str(Path(__file__)),
        '--seed',str(seed),'--output',str(args.output/f'seed{seed}')])
    rows=[read(args.output/f'seed{seed}'/'comparison.json') for seed in cfg['seeds']]
    require(all(r['passed'] and r['maximum_parameter_difference']==0 and r['optimizer_state_exact'] for r in rows),'Incomplete exact gate')
    (args.output/'verification.json').write_text(json.dumps(dict(passed=True,seeds=rows,
        engineering_ppo_transitions=sum(r['ppo_steps'] for r in rows),new_supervised_updates=0,
        source_sha256=sha(Path(__file__)),auxiliary_source_sha256=sha(ROOT/'src/rl_project/ppo_aux_bc.py')),indent=2)+'\n')


if __name__=='__main__':main()

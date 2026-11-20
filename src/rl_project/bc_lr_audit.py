"""Audit byte-identical BC reuse and the actual lower-rate PPO optimizer."""
import csv
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.save_util import load_from_zip_file
from rl_project.paths import ROOT
from rl_project.bc_initialize import tensor_hash
from rl_project.bc_lr_train import digest,read,require,compare_initialization_csv,BC_FILES


def audit_reuse(run,config,seed):
    spec=config['bc_reuse'];source=ROOT/spec['source_runs']/f'seed{seed}';expected=spec['seeds'][str(seed)]
    info=read(run/'initialization_reuse.json')
    require(digest(run/'source/bc_lr_audit.py')==spec['audit_source_sha256']
            and info['source_run']==str(source.relative_to(ROOT))
            and info['copied_files_sha256']==expected['files_sha256']
            and info['new_supervised_updates']==0 and info['inherited_supervised_updates']==10000
            and info['ppo_optimizer_empty'] and info['learning_rate_before_training']==config['learning_rate']
            and abs(info['initial_norm_count']-(config['bc_initialization']['selected_transitions']+1e-4))<1e-7,
            'Changed initialization reuse ledger or source')
    for name in BC_FILES:
        require(digest(run/name)==digest(source/name)==expected['files_sha256'][name],'Initialization is not the same checkpoint: '+name)
    require(digest(source/'manifest.json')==expected['source_manifest_sha256'],'Source manifest changed')
    _,params,_=load_from_zip_file(run/'bc_model.zip',device='cpu')
    require(tensor_hash(params['policy'])==expected['policy_tensor_sha256']==info['initial_policy_tensor_sha256'],'Initial policy parameters differ')
    compare_initialization_csv(source/'bc_validation.csv',run/'bc_revalidation.csv')
    require(digest(run/'bc_revalidation.csv')==info['bc_revalidation_sha256'],'Changed BC revalidation')
    initial_groups=[]
    for folder in (source,run):
        values=list(csv.DictReader((folder/'validation.csv').open()))
        initial=[r for r in values if int(r['evaluation'])==0]
        require(len(initial)==10 and all(int(r['step'])==0 for r in initial),'Missing initial PPO evaluation')
        initial_groups.append(initial)
    for left,right in zip(*initial_groups):
        for key in ('initial_state_id','success','return','goal_gap'):
            require(abs(float(left[key])-float(right[key]))<=1e-7,'Initial PPO evaluation changed before any gradient')

    model=PPO.load(run/'final_model.zip',device='cpu');updates=read(run/'optimizer_steps.json')
    rate=config['learning_rate']
    require(rate==3e-5 and model.learning_rate==rate and all(model.lr_schedule(x)==rate for x in (0.,.5,1.))
            and all(group['lr']==rate for group in model.policy.optimizer.param_groups)
            and updates['observed_learning_rates']==[rate] and updates['checked_learning_rate_steps']==updates['optimizer_steps']
            and {int(v['step']) for v in model.policy.optimizer.state.values()}=={updates['optimizer_steps']}
            and model.num_timesteps==config['steps'],'Actual optimizer learning rate or update ledger differs')
    return dict(verified=True,new_supervised_updates=0,inherited_supervised_updates=10000,
        initial_ppo_evaluation_matches_control=True,
        source_run=str(source.relative_to(ROOT)),source_bc_model_sha256=expected['files_sha256']['bc_model.zip'],
        source_bc_normalization_sha256=expected['files_sha256']['bc_vecnormalize.pkl'],
        initial_policy_tensor_sha256=expected['policy_tensor_sha256'],bc_revalidation_sha256=info['bc_revalidation_sha256'],
        learning_rate=rate,checked_learning_rate_steps=updates['checked_learning_rate_steps'],optimizer_steps=updates['optimizer_steps'])

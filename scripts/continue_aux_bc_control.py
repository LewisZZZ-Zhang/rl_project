"""Continue BC with exactly the treatment's actual auxiliary sample sequence.

No online training environment is created. The original BC RMS is frozen.
Validation interactions are recorded separately from zero PPO transitions.
"""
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

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize,sync_envs_normalization
from rl_project.paths import ROOT
from rl_project.bc_lr_train import BC_FILES,read,digest,require
from rl_project.bc_initialize import ObservationSpaceEnv,load_data,tensor_hash,value_head_hash
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.aux_bc_audit import audit_auxiliary
from rl_project.aux_bc_train import validate_config
from rl_project.ladder_train import make_env,fingerprint


def evaluate(model,norm,config,path):
    evaluation=VecNormalize(DummyVecEnv([partial(make_env,config['task'],'validation',config['horizon'],True)]),
        training=False,norm_reward=False,norm_obs_keys=['state'])
    physical=0
    try:
        sync_envs_normalization(norm,evaluation)
        with path.open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=['evaluation','step','episode','return','success','goal_gap','goal_gap_unit','initial_state_id'])
            writer.writeheader()
            for episode,state in enumerate(config['eval_state_ids']):
                evaluation.seed(10000+episode);evaluation.set_options({'initial_state_id':state});obs=evaluation.reset();total=0.
                while True:
                    action,_=model.predict(obs,deterministic=True);obs,reward,done,info=evaluation.step(action);physical+=1;total+=float(reward[0])
                    if done[0]:
                        row=info[0];writer.writerow(dict(evaluation=0,step=0,episode=episode,**{'return':total},success=float(row['is_success']),
                            **{k:row[k] for k in ('goal_gap','goal_gap_unit','initial_state_id')}));break
    finally:evaluation.close()
    return physical


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    source=args.stage/'runs'/f'seed{args.seed}';manifest=read(source/'manifest.json');cfg=manifest['config'];validate_config(cfg)
    require(args.seed in cfg['seeds'] and read(source/'complete.json')['timesteps']==cfg['steps'], 'Incomplete paired treatment')
    audit=audit_auxiliary(source,cfg,args.seed);count=audit['auxiliary_minibatches']
    dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip())
    require(not dirty or cfg['engineering_smoke'],'Commit formal continuation source')
    require(digest(Path(__file__))==cfg['auxiliary_bc']['matched_bc_continuation']['source_sha256'],'Continuation source changed')
    args.output.mkdir(parents=True,exist_ok=False)
    config=copy.deepcopy(cfg);config.update(experiment='bowl_matched_bc_continuation_v1',steps=0,phase='supervised_continuation',
        matched_treatment_steps=cfg['steps'])
    provenance=dict(config=config,seed=args.seed,supervised_only=True,ppo_transitions=0,
        matched_treatment_run=str(source.relative_to(ROOT)),matched_auxiliary_accounting_sha256=digest(source/'auxiliary_accounting.json'),
        matched_treatment_model_sha256=digest(source/'final_model.zip'),source_sha256=digest(Path(__file__)),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=dirty,
        fingerprint=fingerprint(),started_at=time.time(),checkpoint_selection='final matched supervised minibatch',test_evaluated=False)
    (args.output/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for name in BC_FILES:
        shutil.copy2(source/name,args.output/name)
        require(digest(args.output/name)==cfg['bc_reuse']['seeds'][str(args.seed)]['files_sha256'][name],'Different shared initializer')
    norm=VecNormalize.load(args.output/'bc_vecnormalize.pkl',DummyVecEnv([ObservationSpaceEnv]));norm.training=False
    torch.set_num_threads(1);model=None
    try:
        initial_rms=copy.deepcopy(vars(norm.obs_rms['state']))
        model=AuxiliaryBCPPO.load(args.output/'bc_model.zip',device='cuda',learning_rate=3e-5)
        for group in model.policy.optimizer.param_groups:group['lr']=3e-5
        require(model.seed==args.seed and model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
            and tensor_hash(model.policy.state_dict())==cfg['bc_reuse']['seeds'][str(args.seed)]['policy_tensor_sha256'], 'Wrong initial policy/optimizer')
        value_hash=value_head_hash(model.policy)
        data=load_data(ROOT/cfg['bc_initialization']['dataset_root'],cfg['bc_initialization']['selected_state_ids'])
        model.configure_auxiliary(.1,data,norm,args.output/'auxiliary_batches.jsonl');del data
        model.policy.set_training_mode(True)
        for _ in range(count):
            nll=model._bc_stream.loss(model.policy);loss=.1*nll
            model.policy.optimizer.zero_grad();loss.backward()
            require(all(p.grad is None for name,p in model.policy.named_parameters()
                if name.startswith(('value_net.','mlp_extractor.value_net.'))),'Pure BC updated independent critic heads')
            torch.nn.utils.clip_grad_norm_(model.policy.parameters(),model.max_grad_norm)
            model.policy.optimizer.step();model._bc_stream.record_step(nll,.1,0)
            model.bc_accounting=model._bc_stream.accounting()
        require(model.bc_accounting['indices_sha256']==audit['indices_sha256']
            and model.bc_accounting['auxiliary_minibatches']==count
            and model.num_timesteps==model._n_updates==0 and value_head_hash(model.policy)==value_hash,
            'Unmatched supervised exposures or changed PPO/critic state')
        for key,value in initial_rms.items():require(np.array_equal(value,getattr(norm.obs_rms['state'],key)), 'Frozen BC normalization changed')
        require({int(v['step']) for v in model.policy.optimizer.state.values()}=={count}, 'Wrong actual Adam steps')
        model.save(args.output/'final_model');norm.save(args.output/'final_vecnormalize.pkl')
        physical=evaluate(model,norm,config,args.output/'validation.csv')
        report=dict(model.bc_accounting,verified=True,supervised_only=True,new_initialization_updates=0,
            inherited_initialization_updates=10000,continuation_optimizer_steps=count,ppo_transitions=0,
            validation_environment_actions=physical,independent_critic_heads_unchanged=True,
            frozen_norm_count=float(norm.obs_rms['state'].count),coefficient=.1,learning_rate=3e-5,
            source_sha256=digest(Path(__file__)),auxiliary_log_sha256=digest(args.output/'auxiliary_batches.jsonl'),
            model_sha256=digest(args.output/'final_model.zip'),normalization_sha256=digest(args.output/'final_vecnormalize.pkl'),
            validation_sha256=digest(args.output/'validation.csv'),matched_treatment_audit=audit,ended_at=time.time())
        (args.output/'continuation_accounting.json').write_text(json.dumps(report,indent=2)+'\n')
        (args.output/'complete.json').write_text(json.dumps(dict(timesteps=0,supervised_optimizer_steps=count))+'\n')
    finally:
        if model is not None and hasattr(model,'_bc_stream'):model._bc_stream.close()
        norm.close()


if __name__=='__main__':main()

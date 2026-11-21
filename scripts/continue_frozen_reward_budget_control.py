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
from rl_project.bc_initialize import tensor_hash,value_head_hash
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,load_demonstrations,make_encoder
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_train import encoder_weight_hash
from rl_project.frozen_bc_train import evaluation_env
from audit_frozen_reward_stage import audit_run
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.ladder_train import make_env,fingerprint


def evaluate(model,norm,config,path):
    """Evaluate the fixed model with native224 images and unchanged frozen encoder."""
    encoder=make_encoder(config['visual_input_contract']);before=encoder_weight_hash(encoder.model)
    buffers=tensor_hash(dict(encoder.model.named_buffers()))
    evaluation_norm=VecNormalize(DummyVecEnv([partial(evaluation_env,config)]),training=False,norm_reward=False,norm_obs_keys=['state'])
    sync_envs_normalization(norm,evaluation_norm)
    evaluation=SiglipVectorObservations(evaluation_norm,encoder)
    physical=0
    try:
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
    require(encoder_weight_hash(encoder.model)==before and tensor_hash(dict(encoder.model.named_buffers()))==buffers
        and not encoder.model.training and all(not p.requires_grad and p.grad is None for p in encoder.model.parameters()),'Pure BC replay changed visual backbone')
    return physical


def main():
    """Match all actual M20 auxiliary batches using the frozen initial state RMS."""
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True)
    parser.add_argument('--seed',type=int,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.stage=args.stage.resolve();args.output=args.output.resolve()
    source=args.stage/'runs'/f'seed{args.seed}';manifest=read(source/'manifest.json');cfg=manifest['config'];validate_config(cfg)
    require(args.seed in cfg['seeds'] and read(source/'complete.json')['timesteps']==cfg['steps'], 'Incomplete paired treatment')
    audit=audit_run(source,cfg,args.seed,load_demonstrations(cfg['visual_input_contract']));count=audit['auxiliary_optimizer_steps']
    dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip())
    require(not dirty or cfg['engineering_smoke'],'Commit formal continuation source')
    require(cfg['matched_pure_bc']['required'] and cfg['matched_pure_bc']['same_private_sampling_sequence'],'Missing matched control protocol')
    args.output.mkdir(parents=True,exist_ok=False)
    config=copy.deepcopy(cfg);config.update(experiment='bowl_frozen_siglip_sparse_budget_matched_bc_continuation_v1',steps=0,phase='supervised_continuation',
        matched_treatment_steps=cfg['steps'])
    provenance=dict(config=config,seed=args.seed,supervised_only=True,ppo_transitions=0,
        matched_treatment_run=str(source.relative_to(ROOT)),matched_auxiliary_accounting_sha256=digest(source/'auxiliary_accounting.json'),
        matched_treatment_model_sha256=digest(source/'final_model.zip'),source_sha256=digest(Path(__file__)),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=dirty,
        fingerprint=fingerprint(),started_at=time.time(),checkpoint_selection='final matched supervised minibatch',test_evaluated=False)
    (args.output/'manifest.json').write_text(json.dumps(provenance,indent=2)+'\n')
    for name in BC_FILES:
        shutil.copy2(source/name,args.output/name)
        require(digest(args.output/name)==digest(source/name),'Different shared initializer')
    norm=VecNormalize.load(args.output/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False
    torch.set_num_threads(1);model=None
    try:
        initial_rms=copy.deepcopy(vars(norm.obs_rms['state']))
        model=AuxiliaryBCPPO.load(args.output/'bc_model.zip',device='cuda',learning_rate=3e-5)
        for group in model.policy.optimizer.param_groups:group['lr']=3e-5
        require(model.seed==args.seed and model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
            and tensor_hash(model.policy.state_dict())==read(source/'bc_initialization.json')['bc_policy_tensor_sha256'], 'Wrong initial policy/optimizer')
        value_hash=value_head_hash(model.policy)
        data=load_demonstrations(cfg['visual_input_contract'])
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
            validation_environment_actions=physical,independent_critic_heads_unchanged=True,frozen_native224_visual_pipeline_verified=True,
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

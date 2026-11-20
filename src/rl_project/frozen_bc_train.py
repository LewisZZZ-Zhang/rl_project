"""Frozen native224 SigLIP, new downstream BC initialization, then PPO+BC."""
import argparse
import copy
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import verified_spec, load_demonstrations, make_encoder, learner_parameters, sha, read, require, PARENT_CONFIG
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_train import encoder_weight_hash
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.bc_initialize import fit_actor, tensor_hash, value_head_hash
from rl_project.bc_train import evaluate_initialization
from rl_project.native_train import NativeEvaluation
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.ladder_train import fingerprint

EXPERIMENT='bowl_frozen_siglip_bc_ppo_auxiliary_v1'


def derive_config(smoke=False):
    parent=read(PARENT_CONFIG);vision=verified_spec()
    proof_path=ROOT/'doc/results/frozen_vision_preparation/integration_v1/verification.json';proof=read(proof_path)
    require(proof['passed'] and proof['protocol']['vision']==vision and proof['timeout_features_exact']
        and proof['encoder_excluded_from_optimizer'] and proof['encoder_weights_and_buffers_unchanged']
        and proof['trainable_policy_parameters']==829455 and proof['protocol']['source_sha256']==sha(ROOT/'scripts/check_frozen_bc_integration.py'),
        'Require complete integrated frozen-vision gate')
    parameters=copy.deepcopy(parent['ppo_parameters'])
    parameters['policy_kwargs']=dict(net_arch=dict(pi=[64,64],vf=[64,64]),
        features_extractor_class='rl_project.siglip_features.SiglipProjection',features_extractor_kwargs=dict(camera_features=128))
    sources=['frozen_bc_train.py','frozen_bc_inputs.py','bc_initialize.py','bc_train.py','ppo_aux_bc.py',
        'siglip_resolution.py','siglip_features.py','siglip_resolution_train.py','siglip_train.py','native_train.py',
        'ladder_train.py','ladder_env.py','env.py','proprio.py','grasp_pose_reward.py','grasp_clearance_reward.py',
        'bowl_reward_train.py','reward_train.py','train.py']
    bc=parent['bc_initialization']
    return dict(experiment=EXPERIMENT,engineering_smoke=smoke,phase='engineering' if smoke else 'exploratory',
        task='place_bowl',seeds=[997,998,999] if smoke else [701,702,703],steps=2048 if smoke else 2007040,
        envs=4,horizon=250,eval_every=1024 if smoke else 100352,retained_steps=[1024] if smoke else [100352,501760,1505280],
        eval_state_ids=list(range(30,40)),test_state_ids_reserved=list(range(40,50)),
        reward=parent['reward'],grasp_pose=parent['grasp_pose'],observation_mode='proprio8_frozen_siglip_native224',
        observation_dim=8,action_dim=7,device='cuda',learning_rate=3e-5,target_kl=.02,
        ppo_parameters=parameters,visual_input_contract=vision,fingerprint=fingerprint(),
        control_config=str(PARENT_CONFIG.relative_to(ROOT)),control_config_sha256=sha(PARENT_CONFIG),
        control_summary_sha256=sha(ROOT/'doc/results/aux_bc_budget/final/audit/summary.json'),
        integration_gate_sha256=sha(proof_path),source_sha256={n:sha(ROOT/'src/rl_project'/n) for n in sources},
        bc_initialization={k:bc[k] for k in ('gradient_steps','batch_size','learning_rate','adam_eps','loss',
            'action_std_min','action_std_max','max_grad_norm','sample_rng_offset','selected_state_ids','selected_transitions')},
        initialization='new downstream BC per seed; same training actions and raw states; frozen pretrained backbone',
        auxiliary_bc=dict(coefficient=.1,batch_size=256,sample_rng_offset=200000,
            loss='demonstration NLL on each actual PPO optimizer step',normalization='current online state RMS; demonstrations never update it'),
        matched_pure_bc=dict(required=True,full_actual_auxiliary_batch_count=True,same_private_sampling_sequence=True,
            frozen_initial_state_normalization=True,new_environment_training_steps=0),
        checkpoint_selection='fixed-budget final; no best-checkpoint selection',
        comparison_scope='whole visual representation replacement, including new downstream initialization; not resolution alone')


def validate_config(config):require(config==derive_config(config['engineering_smoke']),'Frozen visual learning protocol changed')


def training_env(config,path):
    raw=Native224LadderEnv(config['task'],'train',config['horizon'],True)
    return Monitor(GraspPoseReward(raw),filename=path,info_keywords=('is_success','goal_gap','native_return'))


def evaluation_env(config):
    return Monitor(Native224LadderEnv(config['task'],'validation',config['horizon'],True),info_keywords=('is_success','goal_gap'))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();cfg=read(a.config);validate_config(cfg)
    require(a.seed in cfg['seeds'] and torch.cuda.is_available(),'Require planned seed and GPU')
    if not cfg['engineering_smoke']:
        # Formal training is intentionally unavailable until the full real-environment gate is implemented and archived.
        from rl_project.frozen_bc_gate import require_formal_gate
        require_formal_gate(cfg)
    dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip());require(not dirty,'Commit the complete protocol before running')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    manifest=dict(config=cfg,config_sha256=sha(a.config),seed=a.seed,project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=dirty,ppo=dict(cfg['ppo_parameters'],seed=a.seed),test_evaluated=False,
        image_shape=[3,224,224],observation_dim=8,parameter_count=829455,frozen_visual_parameter_count=92884224,
        checkpoint_selection='fixed-budget final',visual_encoder='frozen pretrained SigLIP; trainable 128-dimensional camera projections')
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copytree(ROOT/'src/rl_project',a.output/'source',ignore=shutil.ignore_patterns('__pycache__'))
    train=evaluation=callback=model=None
    try:
        encoder=make_encoder(cfg['visual_input_contract']);before=encoder_weight_hash(encoder.model);buffers=tensor_hash(dict(encoder.model.named_buffers()))
        raw=SubprocVecEnv([partial(training_env,cfg,str(a.output/f'train_{i}')) for i in range(cfg['envs'])],start_method='spawn')
        train_norm=VecNormalize(raw,norm_obs_keys=['state'],norm_reward=False)
        eval_norm=VecNormalize(DummyVecEnv([partial(evaluation_env,cfg)]),training=False,norm_obs_keys=['state'],norm_reward=False)
        train=SiglipVectorObservations(train_norm,encoder);evaluation=SiglipVectorObservations(eval_norm,encoder)
        model=AuxiliaryBCPPO('MultiInputPolicy',train,**learner_parameters(a.seed))
        require(sum(p.numel() for p in model.policy.parameters())==829455,'Unexpected trainable architecture')
        visual_ids={id(p) for p in encoder.model.parameters()}
        require(not any(id(p) in visual_ids for g in model.policy.optimizer.param_groups for p in g['params']),'Encoder in PPO optimizer')
        data=load_demonstrations(cfg['visual_input_contract']);critic=value_head_hash(model.policy);initial=tensor_hash(model.policy.state_dict());began=time.time()
        bc,opt=fit_actor(model,train_norm,data,None,steps=10000,seed=a.seed,log_path=a.output/'bc_metrics.jsonl')
        bc.pop('shared_visual_features_trained');bc.update(shared_camera_projections_trained=True,pretrained_visual_backbone_frozen=True)
        model.policy.optimizer.zero_grad(set_to_none=True);model.save(a.output/'bc_model');train_norm.save(a.output/'bc_vecnormalize.pkl');torch.save(opt,a.output/'bc_optimizer.pt');del opt
        bc.update(initial_critic_heads_sha256=critic,bc_critic_heads_sha256=value_head_hash(model.policy),
            initial_policy_tensor_sha256=initial,bc_policy_tensor_sha256=tensor_hash(model.policy.state_dict()),
            model_sha256=sha(a.output/'bc_model.zip'),normalization_sha256=sha(a.output/'bc_vecnormalize.pkl'),
            source_dataset_sha256=cfg['visual_input_contract']['cache_summary_sha256'],selected_state_ids=cfg['bc_initialization']['selected_state_ids'],
            action_std=model.policy.log_std.detach().exp().cpu().tolist(),seconds=time.time()-began,new_initialization_updates=10000)
        evaluate_initialization(model,train,evaluation,a.output/'bc_validation.csv',cfg)
        bc['validation_sha256']=sha(a.output/'bc_validation.csv');(a.output/'bc_initialization.json').write_text(json.dumps(bc,indent=2)+'\n')
        model.configure_auxiliary(.1,data,train_norm,a.output/'auxiliary_batches.jsonl');del data
        train_norm.training=True;steps=[0];rates=set()
        def before_step(optimizer,*unused):
            require(all(g['lr']==3e-5 for g in optimizer.param_groups),'Unexpected optimizer rate');rates.add(3e-5)
        def after_step(*unused):steps[0]+=1
        pre=model.policy.optimizer.register_step_pre_hook(before_step);post=model.policy.optimizer.register_step_post_hook(after_step)
        model.set_logger(configure(str(a.output),['stdout','csv']));callback=NativeEvaluation(evaluation,a.output,cfg['eval_every'],cfg['retained_steps'])
        began=time.time();model.learn(cfg['steps'],callback=callback);elapsed=time.time()-began;pre.remove();post.remove()
        model.save(a.output/'final_model');train_norm.save(a.output/'final_vecnormalize.pkl')
        require(model.num_timesteps==cfg['steps'] and model.bc_accounting['auxiliary_minibatches']==steps[0]>0,'Incomplete joint training')
        accounting=dict(model.bc_accounting,coefficient=.1,joint_optimizer_steps=steps[0],new_initialization_updates=10000,
            ppo_transitions=model.num_timesteps,auxiliary_log_sha256=sha(a.output/'auxiliary_batches.jsonl'))
        (a.output/'auxiliary_accounting.json').write_text(json.dumps(accounting,indent=2)+'\n')
        (a.output/'optimizer_steps.json').write_text(json.dumps(dict(optimizer_steps=steps[0],sb3_epoch_counter=model._n_updates,
            target_kl=.02,observed_learning_rates=sorted(rates)),indent=2)+'\n')
        require(encoder_weight_hash(encoder.model)==before and tensor_hash(dict(encoder.model.named_buffers()))==buffers,
            'Frozen visual state changed')
        require(not encoder.model.training and all(not p.requires_grad and p.grad is None for p in encoder.model.parameters()),'Encoder freeze violated')
        (a.output/'encoder_checks.json').write_text(json.dumps(dict(weights_sha256=before,buffers_sha256=buffers,weights_and_buffers_unchanged=True,
            no_encoder_optimizer_parameters=True,no_encoder_gradients=True,trainable_policy_parameters=829455,
            frozen_parameters=92884224,encoding_calls=encoder.calls,encoded_images=encoder.images,training_seconds=elapsed),indent=2)+'\n')
        (a.output/'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps,new_initialization_updates=10000))+'\n')
    finally:
        if model is not None and hasattr(model,'_bc_stream'):model._bc_stream.close()
        if callback is not None:callback.log_file.close()
        for env in (train,evaluation):
            if env is not None:env.close()


if __name__=='__main__':main()

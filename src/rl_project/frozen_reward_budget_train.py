"""Double the sparse frozen-vision PPO budget while preserving the M19 prefix.

Only the interaction budget changes; initialization and learning settings remain fixed.
"""
import argparse
import copy
import csv
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.save_util import load_from_zip_file
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import load_demonstrations, make_encoder, learner_parameters, sha, read, require
from rl_project.frozen_bc_train import validate_config as validate_parent, evaluation_env
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_train import encoder_weight_hash
from rl_project.grasp_pose_reward import GraspPoseReward
from rl_project.bc_initialize import tensor_hash
from rl_project.bc_train import evaluate_initialization
from rl_project.native_train import NativeEvaluation
from rl_project.budget_prefix import BudgetPrefixPPO
from rl_project.frozen_reward_train import validate_config as validate_reward, training_env, compare_initialization_csv

EXPERIMENT='bowl_frozen_siglip_sparse_double_budget_v1'
CHANGED={'experiment','steps','retained_steps','parent_config','parent_config_sha256',
         'budget_extension','source_sha256','comparison_scope'}


def parent_spec(smoke):
    """Bind the completed M19 archive and actual prefix checkpoints before reuse."""
    stage=ROOT/'outputs/frozen_reward'/('engineering_recovery_v1/sparse' if smoke else 'formal')
    archive=ROOT/'doc/results/frozen_reward'/('engineering_final_v1' if smoke else 'final')
    hashes=read(archive/'archive_sha256.json')
    require(set(hashes)=={str(p.relative_to(archive)) for p in archive.rglob('*') if p.is_file()}-{'archive_sha256.json'},'Incomplete parent archive')
    for name,digest in hashes.items():require(sha(archive/name)==digest,'Changed parent archive: '+name)
    proof=read(archive/'verification.json');audit=read(stage/'audit/summary.json')
    require(proof['passed'] and proof['engineering_only']==smoke and proof['independent_replay_episodes']==360
        and proof['exact_replay_pairs']==180 and proof['videos_verified'],'Require complete M19 parent')
    require(read(stage/'status.json')['phase']=='complete' and audit['config']==proof['config']
        and sha(stage/'audit/summary.json')==sha(archive/'training_audit.json'),'Parent stage and archive differ')
    models={}
    for row in audit['seeds']:
        run=stage/'runs'/f"seed{row['seed']}";manifest=read(run/'manifest.json')
        require(manifest['config']==audit['config'] and not manifest['project_dirty']
            and read(run/'complete.json')['timesteps']==audit['config']['steps'],'Invalid completed parent run')
        models[str(row['seed'])]={name:sha(run/name) for name in ('final_model.zip','final_vecnormalize.pkl')}
        for name,digest in models[str(row['seed'])].items():require(digest==row['checkpoint_sha256'][name],'Parent checkpoint changed')
    return dict(prefix_runs=str((stage/'runs').relative_to(ROOT)),parent_archive=str(archive.relative_to(ROOT)),
        parent_archive_sha256=sha(archive/'archive_sha256.json'),parent_audit_sha256=sha(stage/'audit/summary.json'),
        parent_checkpoint_sha256=models)


def derive_config(smoke=False):
    """Derive a twofold budget extension with a fixed post-update prefix boundary."""
    path=ROOT/'configs/native-5090/frozen-siglip-reward'/('sparse-smoke.json' if smoke else 'formal.json')
    parent=read(path);validate_reward(parent);result=copy.deepcopy(parent);binding=parent_spec(smoke)
    result.update(experiment=EXPERIMENT,steps=parent['steps']*2,
        retained_steps=parent['retained_steps']+[parent['steps']*3//2],
        parent_config=str(path.relative_to(ROOT)),parent_config_sha256=sha(path),
        comparison_scope='double interaction budget only; same sparse reward, shared BC and frozen native224 vision',
        budget_extension=dict(binding,factor=2,prefix_steps=parent['steps'],
            parent_config=str(path.relative_to(ROOT)),parent_config_sha256=sha(path),
            parent_trainer_sha256=sha(ROOT/'src/rl_project/frozen_reward_train.py'),
            capture_source_sha256=sha(ROOT/'src/rl_project/budget_prefix.py'),
            audit_source_sha256=sha(ROOT/'src/rl_project/frozen_reward_budget_audit.py'),
            initialization='fresh replay of the exact shared BC initializer; no resume',
            capture='post-update model, Adam and raw-state normalization; no extra evaluation or RNG use',
            accounting='all repeated-prefix and extension transitions count; pure BC matches the full actual sequence'))
    result['source_sha256']=dict(parent['source_sha256'])
    for name in ['frozen_reward_budget_train.py','frozen_reward_budget_audit.py','budget_prefix.py','budget_audit.py','bc_lr_train.py']:
        result['source_sha256'][name]=sha(ROOT/'src/rl_project'/name)
    require({k:v for k,v in result.items() if k not in CHANGED}=={k:v for k,v in parent.items() if k not in CHANGED},
        'Budget extension changed another learning factor')
    require(result['steps']%1024==0 and result['budget_extension']['prefix_steps']%1024==0,'Unaligned update boundary')
    return result


def validate_config(cfg):
    """Reject any deviation from the fully bound twofold-budget protocol."""
    require(cfg==derive_config(cfg['engineering_smoke']),'Frozen budget-extension protocol changed')


def main():
    """Run one fixed seed and capture the exact original-budget update boundary."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();cfg=read(a.config);validate_config(cfg)
    require(a.seed in cfg['seeds'] and torch.cuda.is_available(),'Require planned seed and GPU')
    if not cfg['engineering_smoke']:
        from rl_project.frozen_reward_budget_gate import require_formal_gate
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
        source=ROOT/cfg['bc_reuse']['source_runs']/f'seed{a.seed}'
        for name,digest in cfg['bc_reuse']['seeds'][str(a.seed)]['files_sha256'].items():
            shutil.copy2(source/name,a.output/name)
            require(sha(a.output/name)==digest,'Initializer copy changed: '+name)
        train_norm=VecNormalize.load(a.output/'bc_vecnormalize.pkl',raw);train_norm.training=False
        eval_norm=VecNormalize(DummyVecEnv([partial(evaluation_env,cfg)]),training=False,norm_obs_keys=['state'],norm_reward=False)
        train=SiglipVectorObservations(train_norm,encoder);evaluation=SiglipVectorObservations(eval_norm,encoder)
        model=BudgetPrefixPPO.load(a.output/'bc_model.zip',env=train,device='cuda')
        expected=cfg['bc_reuse']['seeds'][str(a.seed)]
        require(model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state
            and model.seed==a.seed and model.n_envs==4,'Initializer counters, seed or Adam differ')
        require(tensor_hash(model.policy.state_dict())==expected['policy_tensor_sha256'],'Initializer parameters changed')
        require(sum(p.numel() for p in model.policy.parameters())==829455,'Unexpected trainable architecture')
        for key,value in learner_parameters(a.seed).items():
            actual=getattr(model,key)
            if key=='device':actual=str(actual)
            elif callable(actual):actual=actual(1.)
            require(actual==value,'Loaded PPO parameter changed: '+key)
        visual_ids={id(p) for p in encoder.model.parameters()}
        require(not any(id(p) in visual_ids for g in model.policy.optimizer.param_groups for p in g['params']),'Encoder in PPO optimizer')
        evaluate_initialization(model,train,evaluation,a.output/'bc_revalidation.csv',cfg)
        compare_initialization_csv(a.output/'bc_validation.csv',a.output/'bc_revalidation.csv')
        reuse=dict(source_run=str(source.relative_to(ROOT)),copied_files_sha256=expected['files_sha256'],
            initial_policy_tensor_sha256=tensor_hash(model.policy.state_dict()),
            initial_norm_count=float(train_norm.obs_rms['state'].count),new_supervised_updates=0,
            inherited_supervised_updates=10000,ppo_optimizer_empty=not bool(model.policy.optimizer.state),
            bc_revalidation_sha256=sha(a.output/'bc_revalidation.csv'))
        (a.output/'initialization_reuse.json').write_text(json.dumps(reuse,indent=2)+'\n')
        data=load_demonstrations(cfg['visual_input_contract'])
        model.configure_auxiliary(.1,data,train_norm,a.output/'auxiliary_batches.jsonl');del data
        train_norm.training=True;steps=[0];rates=set()
        def before_step(optimizer,*unused):
            require(all(g['lr']==3e-5 for g in optimizer.param_groups),'Unexpected optimizer rate');rates.add(3e-5)
        def after_step(*unused):steps[0]+=1
        pre=model.policy.optimizer.register_step_pre_hook(before_step);post=model.policy.optimizer.register_step_post_hook(after_step)
        model.set_logger(configure(str(a.output),['stdout','csv']));callback=NativeEvaluation(evaluation,a.output,cfg['eval_every'],cfg['retained_steps'])
        model.configure_boundary(cfg['budget_extension']['prefix_steps'],train_norm,a.output)
        began=time.time();model.learn(cfg['steps'],callback=callback);elapsed=time.time()-began;pre.remove();post.remove()
        require(model._boundary_done,'Missing post-update original-budget capture')
        model.save(a.output/'final_model');train_norm.save(a.output/'final_vecnormalize.pkl')
        require(model.num_timesteps==cfg['steps'] and model.bc_accounting['auxiliary_minibatches']==steps[0]>0,'Incomplete joint training')
        accounting=dict(model.bc_accounting,coefficient=.1,joint_optimizer_steps=steps[0],new_initialization_updates=0,inherited_initialization_updates=10000,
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
        (a.output/'complete.json').write_text(json.dumps(dict(timesteps=model.num_timesteps,new_initialization_updates=0,inherited_initialization_updates=10000))+'\n')
    finally:
        if model is not None and hasattr(model,'_bc_stream'):model._bc_stream.close()
        if callback is not None:callback.log_file.close()
        for env in (train,evaluation):
            if env is not None:env.close()


if __name__=='__main__':main()

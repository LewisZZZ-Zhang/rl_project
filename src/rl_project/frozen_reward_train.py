"""Reuse frozen native224 SigLIP BC initialization; remove only reward shaping.

The shaped mode is an engineering equivalence control, never a new formal group.
Existing M18 trainer and source archives remain unchanged.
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
from rl_project.ppo_aux_bc import AuxiliaryBCPPO

EXPERIMENT='bowl_frozen_siglip_shared_bc_sparse_reward_v1'
BC_FILES=('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt','bc_initialization.json','bc_validation.csv','bc_metrics.jsonl')


def reuse_spec(smoke):
    stage=ROOT/'outputs/frozen_bc'/('libero_preflight_v1' if smoke else 'formal')
    archive=ROOT/'doc/results/frozen_bc'/('libero_preflight' if smoke else 'final')
    index=read(archive/'archive_sha256.json')
    require(set(index)=={str(p.relative_to(archive)) for p in archive.rglob('*') if p.is_file() and p.name!='archive_sha256.json'},'Incomplete source archive coverage')
    for name,digest in index.items():require(sha(archive/name)==digest,'Changed source archive: '+name)
    proof=read(archive/'verification.json');audit=read(stage/'audit/summary.json')
    require(proof['passed'] and proof['engineering_only']==smoke and proof['independent_replay_episodes']==360
        and proof['exact_replay_pairs']==180 and proof['videos_verified'],'Require complete actual M18 source')
    require(sha(stage/'audit/summary.json')==sha(archive/'training_audit.json')
        and read(stage/'status.json')['phase']=='complete','Source stage differs from archive')
    validate_parent(audit['config'])
    seeds={}
    for row in audit['seeds']:
        seed=row['seed'];run=stage/'runs'/f'seed{seed}';manifest=read(run/'manifest.json')
        require(manifest['config']==audit['config'] and not manifest['project_dirty']
            and read(run/'complete.json')['timesteps']==audit['config']['steps'],'Invalid source run')
        hashes={name:sha(run/name) for name in BC_FILES}
        for name in ('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt'):
            require(hashes[name]==row['checkpoint_sha256'][name],'Changed source checkpoint: '+name)
        metadata,parameters,_=load_from_zip_file(run/'bc_model.zip',device='cpu')
        require(metadata['num_timesteps']==metadata['_n_updates']==0 and metadata['seed']==seed
            and not parameters['policy.optimizer']['state'],'Source is not a pristine BC initializer')
        initialization=read(run/'bc_initialization.json')
        require(hashes['bc_model.zip']==initialization['model_sha256']
            and hashes['bc_vecnormalize.pkl']==initialization['normalization_sha256']
            and hashes['bc_validation.csv']==initialization['validation_sha256'],'Changed BC provenance')
        seeds[str(seed)]=dict(files_sha256=hashes,source_manifest_sha256=sha(run/'manifest.json'),
            policy_tensor_sha256=tensor_hash(parameters['policy']))
    return dict(source_runs=str((stage/'runs').relative_to(ROOT)),source_archive=str(archive.relative_to(ROOT)),
        source_archive_sha256=sha(archive/'archive_sha256.json'),source_audit_sha256=sha(stage/'audit/summary.json'),
        seeds=seeds,new_supervised_updates=0,inherited_supervised_updates_per_seed=10000)


def derive_config(smoke=False,reward_mode='sparse'):
    require(reward_mode in ('sparse','shaped') and (smoke or reward_mode=='sparse'),'Shaped mode is engineering-only')
    parent_path=ROOT/'configs/native-5090/frozen-siglip-bc'/('smoke.json' if smoke else 'formal.json')
    parent=read(parent_path);validate_parent(parent);result=copy.deepcopy(parent)
    result.update(experiment=EXPERIMENT,initialization='byte-identical M18 BC policy and normalization; no new fit',
        reward_mode=reward_mode,reward='libero_native_sparse_success' if reward_mode=='sparse' else parent['reward'],
        parent_config=str(parent_path.relative_to(ROOT)),parent_config_sha256=sha(parent_path),bc_reuse=reuse_spec(smoke),
        comparison_scope='remove complete shaping only; same saved BC initialization and visual pipeline',
        reward_diagnostics='Original potential remains diagnostics only; native reward is cumulative native-return difference',
        source_sha256=dict(parent['source_sha256'],**{'frozen_reward_train.py':sha(Path(__file__))}))
    return result


def validate_config(cfg):
    require(cfg==derive_config(cfg['engineering_smoke'],cfg['reward_mode']),'Frozen reward-ablation protocol changed')


class RewardAblation(GraspPoseReward):
    """Keep physical transitions and diagnostic potential; optionally return native reward."""
    def __init__(self,env,mode):
        require(mode in ('sparse','shaped'),'Unknown reward mode')
        super().__init__(env);self.mode=mode

    def step(self,action):
        previous_return=self.native_return
        observation,shaped,terminated,truncated,info=super().step(action)
        native=float(info['native_return']-previous_return)
        require(native in (0.,1.) and native==float(info['is_success']),'Unexpected native task reward')
        info=dict(info,native_step_reward=native,diagnostic_shaped_reward=float(shaped))
        return observation,native if self.mode=='sparse' else shaped,terminated,truncated,info


def training_env(cfg,path):
    raw=Native224LadderEnv(cfg['task'],'train',cfg['horizon'],True)
    return Monitor(RewardAblation(raw,cfg['reward_mode']),filename=path,
        info_keywords=('is_success','goal_gap','native_return'))


def compare_initialization_csv(source,replayed):
    a=list(csv.DictReader(source.open()));b=list(csv.DictReader(replayed.open()))
    require(len(a)==len(b)==10,'Incomplete unchanged BC revalidation')
    for x,y in zip(a,b):
        for key in ('evaluation','step','episode','return','success','initial_state_id','goal_gap'):
            require(abs(float(x[key])-float(y[key]))<=1e-7,'Unchanged BC revalidation differs: '+key)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',type=Path,required=True);ap.add_argument('--seed',type=int,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();cfg=read(a.config);validate_config(cfg)
    require(a.seed in cfg['seeds'] and torch.cuda.is_available(),'Require planned seed and GPU')
    if not cfg['engineering_smoke']:
        from rl_project.frozen_reward_gate import require_formal_gate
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
        model=AuxiliaryBCPPO.load(a.output/'bc_model.zip',env=train,device='cuda')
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
        began=time.time();model.learn(cfg['steps'],callback=callback);elapsed=time.time()-began;pre.remove();post.remove()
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

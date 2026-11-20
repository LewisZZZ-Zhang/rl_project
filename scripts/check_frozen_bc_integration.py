"""Engineering-only real-data BC, online action parity, and auxiliary-gradient gate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import (verified_spec, load_demonstrations, make_encoder, space_pipeline,
    learner_parameters, require, sha, CACHE)
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_train import encoder_weight_hash
from rl_project.bc_initialize import fit_actor, tensor_hash, value_head_hash
from rl_project.ppo_aux_bc import AuxiliaryBCPPO


def distribution(policy, observations):
    tensors,_=policy.obs_to_tensor(observations)
    with torch.no_grad():
        d=policy.get_distribution(tensors).distribution
        return dict(mean=d.mean.detach().cpu().numpy(),std=d.stddev.detach().cpu().numpy(),
            value=policy.predict_values(tensors).detach().cpu().numpy())


def compare(a,b,tolerance=1e-6):
    require(set(a)==set(b),'Different output fields')
    maximum=max(float(np.max(np.abs(a[k]-b[k]))) for k in a)
    require(maximum<=tolerance,'Policy output differs beyond planned absolute tolerance')
    return maximum


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Require clean engineering source')
    spec=verified_spec();torch.set_num_threads(1);encoder=make_encoder(spec)
    weights_before=encoder_weight_hash(encoder.model);buffers_before=tensor_hash(dict(encoder.model.named_buffers()))
    args.output.mkdir(parents=True,exist_ok=False);started=time.time();norm=pipeline=online=timeout=None;model=None
    protocol=dict(engineering_only=True,seed=997,bc_updates=32,auxiliary_updates=1,ppo_transitions=0,
        vision=spec,source_sha256=sha(Path(__file__)),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        action_and_value_absolute_tolerance=1e-6,raw_pixel_and_feature_tolerance=0.,planned_train_state=0,
        compared_observation_indices=[0,1,4,12],new_formal_research_runs=0)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    try:
        data=load_demonstrations(spec);norm,pipeline=space_pipeline(encoder)
        model=AuxiliaryBCPPO('MultiInputPolicy',pipeline,**learner_parameters(997))
        count=sum(p.numel() for p in model.policy.parameters());require(count==829455,'Unexpected downstream parameter count')
        visual_ids={id(p) for p in encoder.model.parameters()}
        require(not any(id(p) in visual_ids for group in model.policy.optimizer.param_groups for p in group['params']), 'Visual weights entered optimizer')
        critic_before=value_head_hash(model.policy);policy_before=tensor_hash(model.policy.state_dict())
        bc,opt=fit_actor(model,norm,data,None,steps=32,seed=997,log_path=args.output/'bc_metrics.jsonl')
        require(value_head_hash(model.policy)==critic_before and tensor_hash(model.policy.state_dict())!=policy_before,'BC gradient scope wrong')
        require(model.num_timesteps==model._n_updates==0 and not model.policy.optimizer.state,'BC changed PPO accounting')
        require(float(norm.obs_rms['state'].count)==6369.0001,'BC fit used incorrect normalization data')
        model.policy.optimizer.zero_grad(set_to_none=True)
        model.save(args.output/'bc_model');norm.save(args.output/'bc_vecnormalize.pkl');torch.save(opt,args.output/'bc_optimizer.pt')
        restored=AuxiliaryBCPPO.load(args.output/'bc_model.zip',device='cuda')
        require(tensor_hash(restored.policy.state_dict())==tensor_hash(model.policy.state_dict()) and not restored.policy.optimizer.state,'Checkpoint reload changed BC policy')
        with np.load(ROOT/'outputs/bowl_demonstrations/native224_v1/state0.npz',allow_pickle=False) as z:raw_data={k:z[k] for k in z.files}
        with np.load(CACHE/'state0.npz',allow_pickle=False) as z:cached={k:z[k] for k in z.files}
        online_norm=VecNormalize.load(args.output/'bc_vecnormalize.pkl',DummyVecEnv([lambda:Native224LadderEnv('place_bowl','train',250,True)]))
        online_norm.training=False;online_norm.norm_reward=False;online=SiglipVectorObservations(online_norm,encoder)
        online.seed(997);online.set_options({'initial_state_id':0});obs=online.reset();checks=[]
        for i in range(13):
            if i in protocol['compared_observation_indices']:
                offline=norm.normalize_obs({k:cached[k][i:i+1] for k in ('state','agentview','wrist')})
                require(all(np.array_equal(offline[k],obs[k]) for k in obs),'Offline/online normalized observations differ')
                action,_=model.predict(obs,deterministic=True);offline_action,_=model.predict(offline,deterministic=True)
                reload_action,_=restored.predict(obs,deterministic=True)
                require(np.array_equal(action,offline_action) and np.array_equal(action,reload_action),'Single-observation actions differ')
                reference=distribution(model.policy,obs);reload_difference=compare(reference,distribution(restored.policy,obs),0.)
                batch={k:np.repeat(v,4,axis=0) for k,v in obs.items()}
                maxdiff=compare({k:np.repeat(v,4,axis=0) for k,v in reference.items()},distribution(model.policy,batch))
                checks.append(dict(observation_index=i,normalized_observations_exact=True,single_action_exact=True,
                    checkpoint_action_and_distribution_exact=True,batch_output_max_abs_difference=maxdiff))
            if i<12:
                obs,_,done,_=online.step(raw_data['actions'][i:i+1]);require(not done[0],'Unexpected early teacher termination')
        require(float(online_norm.obs_rms['state'].count)==6369.0001,'Evaluation changed RMS')
        # Test the separate terminal_observation encoding used for timeout bootstrapping.
        tn=VecNormalize.load(args.output/'bc_vecnormalize.pkl',DummyVecEnv([lambda:Native224LadderEnv('place_bowl','train',1,True)]))
        tn.training=False;tn.norm_reward=False;timeout=SiglipVectorObservations(tn,encoder)
        timeout.seed(997);timeout.set_options({'initial_state_id':0});timeout.reset()
        _,_,done,infos=timeout.step(raw_data['actions'][0:1])
        require(done[0] and infos[0]['TimeLimit.truncated'],'Expected controlled one-step timeout')
        terminal=infos[0]['terminal_observation'];expected=norm.normalize_obs({k:cached[k][1] for k in ('state','agentview','wrist')})
        require(all(np.array_equal(terminal[k],expected[k]) for k in expected),'Timeout bootstrap image/feature path differs')
        # Existing auxiliary stream consumes cached vectors and the same online state RMS.
        model.configure_auxiliary(.1,data,norm,args.output/'auxiliary_batches.jsonl')
        rng=torch.random.get_rng_state().clone();cuda_rng=torch.cuda.get_rng_state().clone();np_rng=np.random.get_state()
        before_count=float(norm.obs_rms['state'].count);loss=model._bc_stream.loss(model.policy)
        indices=np.random.default_rng(200000+997).integers(6369,size=256)
        expected_batch=norm.normalize_obs({k:data[k][indices] for k in ('state','agentview','wrist')})
        tensors={k:torch.as_tensor(v,device='cuda') for k,v in expected_batch.items()}
        manual=-model.policy.get_distribution(tensors).log_prob(torch.as_tensor(data['actions'][indices],device='cuda')).mean()
        require(float(loss)==float(manual),'Auxiliary cache loss differs from manually sampled batch')
        require(torch.equal(rng,torch.random.get_rng_state()) and torch.equal(cuda_rng,torch.cuda.get_rng_state())
            and np_rng[0]==np.random.get_state()[0] and np.array_equal(np_rng[1],np.random.get_state()[1])
            and np_rng[2:]==np.random.get_state()[2:],'Auxiliary features consumed global RNG')
        require(before_count==float(norm.obs_rms['state'].count),'Demonstration sampling changed normalization')
        model.policy.optimizer.zero_grad(set_to_none=True);(.1*loss).backward()
        require(any(p.grad is not None and bool(torch.any(p.grad!=0)) for p in model.policy.features_extractor.parameters()),'No downstream projection gradient')
        require(all(p.grad is None for name,p in model.policy.named_parameters() if name.startswith(('value_net.','mlp_extractor.value_net.'))),'BC updated independent critic heads')
        require(all(p.grad is None and not p.requires_grad for p in encoder.model.parameters()),'Encoder received a gradient')
        torch.nn.utils.clip_grad_norm_(model.policy.parameters(),.5);model.policy.optimizer.step();model._bc_stream.record_step(loss,.1,0)
        model.bc_accounting=model._bc_stream.accounting()
        require(model.bc_accounting['auxiliary_minibatches']==1 and model.bc_accounting['sample_exposures']==256,'Auxiliary engineering accounting differs')
        require(value_head_hash(model.policy)==critic_before,'Auxiliary BC changed independent value heads')
        rejected=[]
        bad=copy.deepcopy(spec);bad['raw_camera_shape']=[3,84,84]
        try:load_demonstrations(bad)
        except ValueError:rejected.append('mismatched_input_contract')
        try:encoder.encode_images(np.zeros((1,3,84,84),np.uint8))
        except ValueError:rejected.append('84_pixels_on_native224_path')
        require(len(rejected)==2,'Invalid visual pipeline accepted')
        require(encoder_weight_hash(encoder.model)==weights_before and tensor_hash(dict(encoder.model.named_buffers()))==buffers_before,'Frozen encoder or buffers changed')
        require(not encoder.model.training and all(p.grad is None and not p.requires_grad for p in encoder.model.parameters()),'Encoder not frozen')
        result=dict(protocol=protocol,passed=True,trainable_policy_parameters=count,frozen_visual_parameters=92884224,
            bc_fit=bc,auxiliary_accounting=model.bc_accounting,checks=checks,timeout_features_exact=True,
            critic_heads_unchanged=True,encoder_weights_and_buffers_unchanged=True,encoder_excluded_from_optimizer=True,
            auxiliary_nll_manual_exact=True,normalization_count=before_count,negative_checks=rejected,
            physical_action_steps=13,ppo_transitions=0,engineering_supervised_updates=33,formal_research_runs=0,
            elapsed_seconds=time.time()-started,checkpoint_sha256={name:sha(args.output/name) for name in ('bc_model.zip','bc_vecnormalize.pkl','bc_optimizer.pt')})
        (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','bc_fit','checks')}))
    finally:
        if model is not None and hasattr(model,'_bc_stream'):model._bc_stream.close()
        for env in (online,timeout,pipeline):
            if env is not None:env.close()


if __name__=='__main__':main()

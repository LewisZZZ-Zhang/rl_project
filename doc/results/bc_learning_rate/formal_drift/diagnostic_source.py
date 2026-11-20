"""Offline fixed-observation BC/PPO drift; no rollout, gradient, or GPU use."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from rl_project.bc_initialize import load_data,tensor_hash
from rl_project.paths import ROOT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition,reason):
    if not condition: raise ValueError(reason)


def moments(model,norm,data,batch_size):
    means=[];stds=[];model.policy.set_training_mode(False)
    with torch.inference_mode():
        for start in range(0,len(data['actions']),batch_size):
            obs=norm.normalize_obs({k:v[start:start+batch_size] for k,v in data.items() if k!='actions'})
            distribution=model.policy.get_distribution({k:torch.as_tensor(v,device='cpu') for k,v in obs.items()}).distribution
            means.append(distribution.mean.cpu().numpy());stds.append(distribution.stddev.cpu().numpy())
    return np.concatenate(means).astype(np.float64),np.concatenate(stds).astype(np.float64)


def gaussian_kl(old_mean,old_std,new_mean,new_std):
    return (np.log(new_std/old_std)+(old_std**2+(old_mean-new_mean)**2)/(2*new_std**2)-.5).sum(axis=1)


def statistics(mean,std,actions,reference_mean,reference_std,mask):
    mean=mean[mask];std=std[mask];actions=actions[mask];reference_mean=reference_mean[mask];reference_std=reference_std[mask]
    divergence=gaussian_kl(reference_mean,reference_std,mean,std)
    require(np.isfinite(divergence).all() and np.min(divergence)>-1e-10,'Invalid Gaussian divergence')
    normal=torch.distributions.Normal(torch.as_tensor(mean),torch.as_tensor(std))
    clipped_probability=(normal.cdf(torch.full_like(normal.loc,-1))+1-normal.cdf(torch.ones_like(normal.loc))).numpy()
    error=(mean-actions)**2;drift=(mean-reference_mean)**2
    return dict(observations=len(mean),teacher_action_mse=float(error.mean()),teacher_action_mse_per_dimension=error.mean(axis=0).tolist(),
        clipped_mean_teacher_action_mse=float(((mean.clip(-1,1)-actions)**2).mean()),
        mean_action_squared_drift_from_bc=float(drift.mean()),mean_action_squared_drift_per_dimension=drift.mean(axis=0).tolist(),
        kl_bc_to_candidate_mean=float(divergence.mean()),kl_bc_to_candidate_median=float(np.median(divergence)),
        kl_bc_to_candidate_p95=float(np.quantile(divergence,.95)),kl_bc_to_candidate_max=float(divergence.max()),
        raw_mean_outside_action_bounds_fraction=float((np.abs(mean)>1).mean()),
        gaussian_sample_outside_action_bounds_fraction=float(clipped_probability.mean()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch-size',type=int,default=64);args=parser.parse_args()
    require(args.batch_size>0,'Positive CPU batch size required')
    status=json.loads((args.stage/'status.json').read_text())
    require(status['phase']=='complete' and all(r['exit_code']==0 for r in status['completed']),'Require a completed stage')
    summary=json.loads((args.stage/'audit/summary.json').read_text());cfg=summary['config'];spec=cfg['bc_initialization']
    root=ROOT/spec['dataset_root'];dataset=json.loads((root/'summary.json').read_text())
    require(sha(root/'summary.json')==spec['dataset_summary_sha256'],'Changed demonstration source')
    data=load_data(root,spec['selected_state_ids'])
    require(len(data['actions'])==spec['selected_transitions'],'Wrong demonstration coverage')
    ids=[];steps=[]
    for state in spec['selected_state_ids']:
        length=next(r['steps'] for r in dataset['episodes'] if r['initial_state_id']==state)
        ids.extend([state]*length);steps.extend(range(length))
    ids=np.asarray(ids);steps=np.asarray(steps);require(len(ids)==len(data['actions']),'Misaligned demonstration rows')
    phase_bounds=[('hover',0,40),('descend',40,80),('close',80,100),('lift',100,160),('transfer',160,200),('lower',200,230),('release',230,250)]
    masks={'all':np.ones(len(ids),dtype=bool),**{name:(steps>=low)&(steps<high) for name,low,high in phase_bounds}}
    require(sum(mask.sum() for name,mask in masks.items() if name!='all')==len(ids),'Phase coverage differs')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    started=time.time();rows=[]
    for row in summary['seeds']:
        seed=row['seed'];run=args.stage/'runs'/f'seed{seed}';files={name:sha(run/name) for name in
            ('bc_model.zip','bc_vecnormalize.pkl','final_model.zip','final_vecnormalize.pkl','bc_initialization.json')}
        require(files['bc_model.zip']==row['bc_initialization']['bc_model_sha256']
                and files['bc_vecnormalize.pkl']==row['bc_initialization']['bc_normalization_sha256']
                and files['final_model.zip']==row['checkpoint_sha256']['final_model.zip']
                and files['final_vecnormalize.pkl']==row['checkpoint_sha256']['final_vecnormalize.pkl'],'Changed audited checkpoint')
        models={kind:PPO.load(run/f'{kind}_model.zip',device='cpu') for kind in ('bc','final')}
        norms={}
        for kind in models:
            with (run/f'{kind}_vecnormalize.pkl').open('rb') as stream:norms[kind]=pickle.load(stream)
            norms[kind].training=False
        require(models['bc'].num_timesteps==0 and models['final'].num_timesteps==cfg['steps'],'Incorrect checkpoint budget')
        original_parameters={kind:tensor_hash(model.policy.state_dict()) for kind,model in models.items()}
        before_counts={kind:float(norm.obs_rms['state'].count) for kind,norm in norms.items()}
        results={};arrays={'initial_state_id':ids,'teacher_step_zero_based':steps}
        for model_kind,norm_kind in [('bc','bc'),('bc','final'),('final','bc'),('final','final')]:
            name=f'{model_kind}_model_{norm_kind}_norm'
            mean,std=moments(models[model_kind],norms[norm_kind],data,args.batch_size)
            arrays[name+'_mean']=mean;arrays[name+'_std']=std
            results[name]={phase:statistics(mean,std,data['actions'],arrays['bc_model_bc_norm_mean'],arrays['bc_model_bc_norm_std'],mask)
                           for phase,mask in masks.items() if mask.any()}
        # Recompute four spread-out rows one at a time to catch batching/index errors.
        selected=np.linspace(0,len(ids)-1,4,dtype=int);single={k:v[selected] for k,v in data.items()}
        mean,std=moments(models['bc'],norms['bc'],single,1)
        require(np.allclose(mean,arrays['bc_model_bc_norm_mean'][selected],atol=2e-6,rtol=1e-5)
                and np.array_equal(std,arrays['bc_model_bc_norm_std'][selected]),'Batch inference mismatch')
        require(all(tensor_hash(model.policy.state_dict())==original_parameters[kind] for kind,model in models.items())
                and all(float(norm.obs_rms['state'].count)==before_counts[kind] for kind,norm in norms.items()),'Offline diagnostic mutated model or normalization')
        for name,digest in files.items():require(sha(run/name)==digest,'Source changed during diagnosis')
        np.savez_compressed(args.output/f'seed{seed}_moments.npz',**arrays)
        normalized={kind:norm.normalize_obs({'state':data['state'],'agentview':data['agentview'][:0],'wrist':data['wrist'][:0]})['state'] for kind,norm in norms.items()}
        state_drift=np.square(normalized['final'].astype(np.float64)-normalized['bc'])
        norm_info={kind:dict(count=float(norm.obs_rms['state'].count),mean=norm.obs_rms['state'].mean.tolist(),
                            variance=norm.obs_rms['state'].var.tolist(),clip_obs=norm.clip_obs) for kind,norm in norms.items()}
        rows.append(dict(seed=seed,source_sha256=files,bc_primary_success_rate=row['bc_initialization']['bc_success_rate'],
            ppo_primary_success_rate=row['success_rate'],conditions=results,normalization=norm_info,
            normalized_state_squared_drift_per_dimension=state_drift.mean(axis=0).tolist(),
            action_std={kind:model.policy.log_std.detach().exp().cpu().tolist() for kind,model in models.items()},
            saved_moments_sha256=sha(args.output/f'seed{seed}_moments.npz'),batch_check_passed=True,model_and_normalization_unchanged=True))
        print(json.dumps(dict(seed=seed,phase='complete',seconds=time.time()-started)),flush=True)
    result=dict(scope='Offline counterfactual inference on the selected successful training demonstrations only',
        engineering_only=bool(cfg['engineering_smoke']),stage_summary_sha256=sha(args.stage/'audit/summary.json'),
        dataset_summary_sha256=spec['dataset_summary_sha256'],selected_state_ids=spec['selected_state_ids'],observations=6369,
        gradient_updates=0,simulator_steps=0,device='cpu',torch_threads=1,batch_size=args.batch_size,
        source_sha256=sha(Path(__file__)),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=bool(subprocess.check_output(['git','status','--porcelain']).strip()),started_at=started,ended_at=time.time(),seeds=rows,
        limitations=['Training-demonstration support only, not a held-out or on-policy success estimate.',
            'Raw seven-dimensional Gaussian KL precedes environment clipping; it is not the executed-action KL.',
            'BC-to-final KL on demonstrations is not the per-minibatch PPO approximate KL used for early stopping.',
            'Crossing saved models and normalization is a counterfactual output diagnostic, not a trained ablation or causal explanation of rollout success.',
            'The four conditions need not add linearly; shared-feature, actor, value-loss and exploration causes are not separated here.'])
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(completed=True,seeds=len(rows),observations=len(ids),seconds=time.time()-started)))


if __name__=='__main__':main()

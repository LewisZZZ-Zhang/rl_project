"""Compare audited offline policy/normalization drift on identical demonstrations."""
import argparse
import json
from pathlib import Path
import statistics
import numpy as np
import torch
from diagnose_bc_drift import sha,require
from rl_project.paths import ROOT

CONDITIONS=('bc_model_bc_norm','bc_model_final_norm','final_model_bc_norm','final_model_final_norm')


def read(p):
    """Decode the JSON artifact at p."""
    return json.loads(p.read_text())


def verify_moments(folder,summary):
    """Recompute Gaussian KL and demonstration action errors from saved policy moments and validate diagnostic provenance."""
    require(summary['gradient_updates']==summary['simulator_steps']==0 and summary['device']=='cpu'
            and summary['observations']==6369 and summary['torch_threads']==1,'Not the frozen offline diagnostic protocol')
    require(summary['source_sha256']==sha(ROOT/'scripts/diagnose_bc_drift.py'),'Changed diagnostic implementation')
    dataset_root=ROOT/'outputs/bowl_demonstrations/frozen_teacher_v1'
    require(sha(dataset_root/'summary.json')==summary['dataset_summary_sha256'],'Changed demonstration manifest')
    dataset=read(dataset_root/'summary.json');action_rows=[];ids=[];steps=[]
    for state in summary['selected_state_ids']:
        record=next(r for r in dataset['episodes'] if r['initial_state_id']==state);path=dataset_root/record['file']
        require(sha(path)==record['file_sha256'],'Changed demonstration file')
        with np.load(path) as data:actions=data['actions'].copy()
        require(actions.shape==(record['steps'],7),'Wrong demonstrated action shape')
        action_rows.append(actions);ids.extend([state]*len(actions));steps.extend(range(len(actions)))
    actions=np.concatenate(action_rows);verified={}
    for row in summary['seeds']:
        path=folder/f"seed{row['seed']}_moments.npz"
        require(sha(path)==row['saved_moments_sha256'] and row['batch_check_passed'] and row['model_and_normalization_unchanged'],'Changed or mutating diagnostic')
        with np.load(path) as data:
            arrays={name:data[name].copy() for name in data.files}
        require(len(arrays['initial_state_id'])==6369 and np.array_equal(arrays['initial_state_id'],ids)
                and np.array_equal(arrays['teacher_step_zero_based'],steps),'Missing or reordered diagnostic observations')
        bc=torch.distributions.Normal(torch.from_numpy(arrays['bc_model_bc_norm_mean']),torch.from_numpy(arrays['bc_model_bc_norm_std']))
        for condition in CONDITIONS:
            mean=arrays[condition+'_mean'];std=arrays[condition+'_std']
            require(mean.shape==std.shape==(6369,7) and np.isfinite(mean).all() and np.isfinite(std).all() and (std>0).all(),'Invalid action moments')
            candidate=torch.distributions.Normal(torch.from_numpy(mean),torch.from_numpy(std))
            kl=torch.distributions.kl_divergence(bc,candidate).sum(-1).numpy()
            actual=row['conditions'][condition]['all']
            require(np.isclose(kl.mean(),actual['kl_bc_to_candidate_mean'],atol=1e-9,rtol=1e-10)
                    and np.isclose(np.quantile(kl,.95),actual['kl_bc_to_candidate_p95'],atol=1e-9,rtol=1e-10),'Independent Torch KL differs')
            require(np.isclose(np.square(mean-actions).mean(),actual['teacher_action_mse'],atol=1e-12,rtol=1e-10)
                    and np.isclose(np.square(mean.clip(-1,1)-actions).mean(),actual['clipped_mean_teacher_action_mse'],atol=1e-12,rtol=1e-10),'Independent demonstrated action error differs')
        verified[row['seed']]=arrays
    return verified


def compare(control_folder,treatment_folder):
    """Compare matched policy/normalization drift diagnostics on the same demonstrations without new simulation or updates."""
    control=read(control_folder/'summary.json');treatment=read(treatment_folder/'summary.json')
    require(control['engineering_only']==treatment['engineering_only']
            and control['dataset_summary_sha256']==treatment['dataset_summary_sha256']
            and control['selected_state_ids']==treatment['selected_state_ids']
            and control['batch_size']==treatment['batch_size']
            and [r['seed'] for r in control['seeds']]==[r['seed'] for r in treatment['seeds']],'Unmatched diagnostic inputs')
    a=verify_moments(control_folder,control);b=verify_moments(treatment_folder,treatment);rows=[]
    for left,right in zip(control['seeds'],treatment['seeds']):
        seed=left['seed']
        for name in ('bc_model.zip','bc_vecnormalize.pkl'):
            require(left['source_sha256'][name]==right['source_sha256'][name],'Different BC initialization')
        for name in ('initial_state_id','teacher_step_zero_based','bc_model_bc_norm_mean','bc_model_bc_norm_std'):
            require(np.array_equal(a[seed][name],b[seed][name]),'Different demonstration order or initial BC inference')
        conditions={}
        for condition in CONDITIONS:
            x=left['conditions'][condition]['all'];y=right['conditions'][condition]['all']
            conditions[condition]=dict(control=x,treatment=y,
                kl_mean_difference=y['kl_bc_to_candidate_mean']-x['kl_bc_to_candidate_mean'],
                teacher_mse_difference=y['teacher_action_mse']-x['teacher_action_mse'])
        rows.append(dict(seed=seed,bc_success_rate=left['bc_primary_success_rate'],
            control_ppo_success_rate=left['ppo_primary_success_rate'],treatment_ppo_success_rate=right['ppo_primary_success_rate'],
            conditions=conditions,initial_bc_inference_exact=True,
            control_action_std=left['action_std'],treatment_action_std=right['action_std']))
    return dict(seeds=rows,engineering_only=treatment['engineering_only'],observations_per_seed=6369,
        control_summary_sha256=sha(control_folder/'summary.json'),treatment_summary_sha256=sha(treatment_folder/'summary.json'),
        source_sha256=sha(Path(__file__)),gradient_updates=0,simulator_steps=0,
        independent_torch_kl_verified=True,
        limitations=treatment['limitations']+['Changes in these training-demonstration diagnostics do not establish a causal explanation for closed-loop validation success.'])


def main():
    """Bind both offline drift analyses to published checkpoints and save the independently checked formal comparison."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',type=Path,default=ROOT/'outputs/bc_initialization/formal_drift_v1')
    parser.add_argument('--treatment',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    torch.set_num_threads(1);result=compare(args.control,args.treatment)
    require(not result['engineering_only'],'Formal comparison requires completed formal diagnostics')
    # Bind both offline analyses to the actual published groups, rather than just matching tensor dimensions.
    for folder,archive in [(args.control,ROOT/'doc/results/bc_initialization/final'),(args.treatment,ROOT/'doc/results/bc_learning_rate/final')]:
        summary=read(folder/'summary.json');formal=read(archive/'audit/summary.json')
        require(summary['stage_summary_sha256']==sha(archive/'audit/summary.json'),'Unpublished or wrong source group')
        for row in summary['seeds']:
            source=next(r for r in formal['seeds'] if r['seed']==row['seed'])
            require(row['source_sha256']['final_model.zip']==source['checkpoint_sha256']['final_model.zip']
                    and row['source_sha256']['final_vecnormalize.pkl']==source['checkpoint_sha256']['final_vecnormalize.pkl']
                    and row['source_sha256']['bc_model.zip']==source['bc_initialization']['bc_model_sha256']
                    and row['source_sha256']['bc_vecnormalize.pkl']==source['bc_initialization']['bc_normalization_sha256']
                    and row['ppo_primary_success_rate']==source['success_rate']
                    and row['bc_primary_success_rate']==source['bc_initialization']['bc_success_rate'],'Wrong diagnostic checkpoint or task score')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,seeds=len(result['seeds']),observations_per_seed=6369,output=str(args.output))))


if __name__=='__main__':main()

"""Verify joint results, requiring one checkpoint identity across all four tasks."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle

import imageio.v2 as imageio
import numpy as np
from stable_baselines3.common.save_util import load_from_zip_file
from rl_project.evaluation_protocol import require_official50
from run_report_ppo import sha,write


def saved_policy_digest(path):
    """Hash actual saved policy tensors rather than trusting evaluation metadata."""
    _,params,_=load_from_zip_file(path,device='cpu',load_data=False)
    digest=hashlib.sha256()
    for name,value in sorted(params['policy'].items()):
        digest.update(name.encode());digest.update(value.cpu().numpy().tobytes())
    return digest.hexdigest()


def audit(run):
    """Check every registered four-by-fifty evaluation, trace and video."""
    run=Path(run);protocol=json.loads((run/'protocol.json').read_text());result=json.loads((run/'result.json').read_text())
    assert not protocol['engineering_only'] and protocol['training_scope']=='joint_four_task_shared_weights'
    assert result['complete'] and result['steps']==protocol['total_timesteps']==4*result['steps_per_task']
    assert protocol['tasks']==['T1','T2','T3','T4']
    entries=[(0,run/'initial_evaluation')]+[(s,run/f'step{s}/evaluation') for s in protocol['evaluation_steps']]+[(result['steps'],run/'evaluation_official50')]
    assert len({s for s,_ in entries})==len(entries)
    videos=traces=0;checkpoints=[]
    with (run/'initial_normalization.pkl').open('rb') as stream:initial_norm=pickle.load(stream)
    for step,folder in entries:
        group=json.loads((folder/'joint_summary.json').read_text())
        assert group['complete'] and group['steps']==step and group['steps_per_task']==step//4
        assert group['same_weights_and_normalizer_verified'] and set(group['tasks'])==set(protocol['tasks'])
        model=(folder.parent/group['model']).resolve();norm_path=(folder.parent/group['normalization']).resolve()
        model.relative_to(run.resolve());norm_path.relative_to(run.resolve())
        identity=dict(model_sha256=sha(model),normalization_sha256=sha(norm_path),policy_tensor_sha256=saved_policy_digest(model))
        assert all(group[k]==v for k,v in identity.items())
        if protocol['freeze_state_normalization']:
            with norm_path.open('rb') as stream:current_norm=pickle.load(stream)
            a,b=initial_norm.obs_rms['state'],current_norm.obs_rms['state']
            assert not current_norm.training and a.count==b.count and np.array_equal(a.mean,b.mean) and np.array_equal(a.var,b.var)
        rates={}
        for task,row in group['tasks'].items():
            assert all(row[k]==v for k,v in identity.items())
            summary=folder/row['summary'];summary.resolve().relative_to(folder.resolve())
            evaluation=json.loads(summary.read_text());require_official50(evaluation)
            assert evaluation['task']==task and evaluation['policy_steps']==step and evaluation['complete']
            assert row['episodes']==50 and row['successes']==evaluation['successes']==sum(e['success'] for e in evaluation['episodes'])
            assert row['success_rate']==evaluation['success_rate']==row['successes']/50
            assert evaluation['action_selection']=='deterministic'
            rates[task]=row['success_rate']
            for episode in evaluation['episodes']:
                path=summary.parent/episode['trace'];assert sha(path)==episode['trace_sha256']
                with np.load(path) as data:
                    assert data['actions'].shape==(episode['steps'],7) and data['state'].shape==(episode['steps']+1,8)
                    assert np.isfinite(data['actions']).all() and np.isfinite(data['state']).all()
                    assert bool(data['success'][-1])==episode['success'] and not data['success'][:-1].any()
                    assert episode['return_value']==float(episode['success'])
                    assert episode['success'] or episode['steps']==protocol['horizon']
                assert episode['seed']==protocol['evaluation_seed']+episode['initial_state_id']
                traces+=1
                if episode['video']:
                    with imageio.get_reader(summary.parent/episode['video']) as reader:assert reader.count_frames()==episode['steps']+1
                    videos+=1
                if step==result['steps']:assert episode['video'] is not None
        assert group['macro_success_rate']==float(np.mean(list(rates.values()))) and group['worst_task_success_rate']==min(rates.values())
        checkpoints.append(dict(steps=step,steps_per_task=step//4,task_success_rates=rates,model_sha256=identity['model_sha256']))
        if step==result['steps']:assert group==result['final']
    assert traces==len(entries)*200
    data=dict(passed=True,scope='all_registered_joint_checkpoints_four_tasks_official50',verified_traces=traces,
              verified_videos=videos,checkpoints=checkpoints,same_saved_policy_verified_for_every_task=True,
              independent_training_seeds=1,official50_includes_training_states=True)
    write(run/'artifact_audit.json',data);print(json.dumps(data))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    audit(parser.parse_args().run)

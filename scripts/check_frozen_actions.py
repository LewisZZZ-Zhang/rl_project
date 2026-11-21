"""Independently recompute action statistics from every archived paired trajectory."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from summarize_frozen_actions import trace_metrics,METRICS


def independent(trace):
    """Use array differences and contact-string runs, independent of the scalar implementation."""
    rows=trace['trajectory'];a=np.asarray([r['action'] for r in rows],dtype=np.float64)
    require(a.shape==(len(rows),7) and len(rows)>=2 and np.isfinite(a).all() and np.abs(a).max()<=1,'Malformed archived commands')
    differences=np.abs(np.diff(a,axis=0));contacts=''.join('1' if r['grasp_contact'] else '0' for r in rows)
    return dict(arm_delta_l1_per_axis=float(differences[:,:6].mean()),translation_delta_l1_per_axis=float(differences[:,:3].mean()),
        rotation_delta_l1_per_axis=float(differences[:,3:6].mean()),arm_boundary_fraction=float((np.abs(a[:,:6])>=.999999).mean()),
        gripper_boundary_fraction=float((np.abs(a[:,6])>=.999999).mean()),gripper_sign_flip_fraction=float((a[:-1,6]*a[1:,6]<0).mean()),
        max_contact_streak_steps=max(map(len,contacts.split('0'))))


def close(left,right,label):
    """Reject numeric differences beyond roundoff between independent summations."""
    require(bool(np.isclose(left,right,rtol=1e-12,atol=1e-12)),label)


def main():
    """Verify all episode metrics, aggregation, provenance, and malformed-input rejection."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis',type=Path,required=True);ap.add_argument('--evidence',type=Path,required=True);a=ap.parse_args()
    require(not a.evidence.exists(),'Do not overwrite checks');summary=read(a.analysis/'summary.json');proof=read(a.analysis/'verification.json')
    require(proof['passed'] and summary['engineering_only']==proof['engineering_only'],'Wrong analysis scope')
    for name,digest in proof['artifacts'].items():require(sha(a.analysis/name)==digest,'Changed output artifact')
    for name,digest in summary['dependencies_sha256'].items():require(sha(ROOT/name)==digest,'Changed analysis dependency')
    archives={side:ROOT/summary[key] for side,key in [('before','parent_archive'),('after','archive')]}
    for side,path in archives.items():
        require(sha(path/'archive_sha256.json')==summary['parent_archive_sha256' if side=='before' else 'archive_sha256'],'Wrong input archive')
        for name,digest in read(path/'archive_sha256.json').items():require(sha(path/name)==digest,'Changed archive payload')
        require(read(path/'verification.json')['engineering_only']==summary['engineering_only'],'Input scope differs')
    seeds=read(archives['after']/'verification.json')['config']['seeds'];key=lambda r:(r['seed'],r['kind'],r['mode'],r['initial_state_id'])
    expected={(seed,kind,mode,sid) for seed in seeds for kind in ('bc','ppo','pure_bc') for mode in ('deterministic','sampled') for sid in range(30,40)}
    require(len(summary['pairs'])==180 and {key(r) for r in summary['pairs']}==expected,'Incomplete paired coverage')
    checked={};fixture=None
    for side,path in archives.items():
        records={key(r):r for r in read(path/'diagnostics.json')['episodes']}
        with zipfile.ZipFile(path/'trajectories.zip') as z:
            for pair in summary['pairs']:
                k=key(pair);seed,kind,mode,sid=k;raw=z.read(f'seed{seed}/{kind}_{mode}_state{sid}_repeat0.json');trace=json.loads(raw)
                require(hashlib.sha256(raw).hexdigest()==pair[side+'_trace_sha256'],'Wrong trace hash')
                row=pair[side];require(row['success']==trace['trajectory'][-1]['is_success']==records[k]['success'] and row['steps']==len(trace['trajectory'])==records[k]['steps'],'Outcome or length differs')
                values=independent(trace)
                for metric in METRICS:close(row[metric],values[metric],'Episode metric differs: '+metric)
                checked[(side,*k)]=dict(values,success=row['success'],steps=row['steps'])
                if fixture is None:fixture=(trace,records[k])
    require(len(summary['groups'])==6 and {(r['kind'],r['mode']) for r in summary['groups']}=={(k,m) for k in ('bc','ppo','pure_bc') for m in ('deterministic','sampled')},'Incomplete groups')
    for group in summary['groups']:
        require([r['seed'] for r in group['by_seed']]==seeds,'Incomplete per-seed groups')
        for side in ('before','after'):
            for seed,stats in [(None,group[side])]+[(r['seed'],r[side]) for r in group['by_seed']]:
                rows=[r for k,r in checked.items() if k[0]==side and k[2]==group['kind'] and k[3]==group['mode'] and (seed is None or k[1]==seed)]
                require(len(rows)==stats['episodes']==(30 if seed is None else 10),'Wrong aggregate count')
                require(sum(r['success'] for r in rows)==stats['successes'],'Wrong success aggregate');close(stats['mean_steps'],np.mean([r['steps'] for r in rows]),'Wrong episode length mean')
                for metric in METRICS:
                    for reducer in ('mean','median'):close(stats[reducer][metric],getattr(np,reducer)([r[metric] for r in rows]),'Wrong aggregation')
    require(all(p['before']==p['after'] and p['before_trace_sha256']==p['after_trace_sha256'] for p in summary['pairs'] if p['kind']=='bc'),'Shared BC metrics or traces changed')
    rejected=[]
    for label in ['out_of_range','nonfinite','wrong_action_dimension','unordered_steps']:
        trace=copy.deepcopy(fixture[0]);record=fixture[1]
        if label=='out_of_range':trace['trajectory'][0]['action'][0]=1.01
        elif label=='nonfinite':trace['trajectory'][0]['action'][0]=float('nan')
        elif label=='wrong_action_dimension':trace['trajectory'][0]['action'].pop()
        else:trace['trajectory'][0]['step']=2
        try:trace_metrics(trace,record)
        except ValueError:rejected.append(label)
        else:raise ValueError('Malformed input accepted: '+label)
    result=dict(passed=True,engineering_only=summary['engineering_only'],study=summary['study'],unique_episode_pairs=180,
        independently_recomputed_trajectories=360,episode_metrics=7,conditions=6,shared_bc_pairs=60,rejected_inputs=rejected,
        numpy_recomputation_matches=True,simulator_steps=0,gradient_updates=0,analysis_verification_sha256=sha(a.analysis/'verification.json'),
        archive_sha256=summary['archive_sha256'],parent_archive_sha256=summary['parent_archive_sha256'],
        check_script_sha256=sha(Path(__file__)),analysis_dependencies_sha256=summary['dependencies_sha256'])
    a.evidence.parent.mkdir(parents=True,exist_ok=True);a.evidence.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()

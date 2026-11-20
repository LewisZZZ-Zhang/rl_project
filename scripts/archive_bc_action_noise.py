"""Audit every fixed training-state noise probe episode and archive compact evidence."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import socket
import statistics
import time
import zipfile
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def require(value,message):
    if not value:raise ValueError(message)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    status=read(args.stage/'status.json');protocol=read(ROOT/'doc/results/bc_action_noise/preparation/protocol.json')
    require(status['phase']=='complete' and len(status['completed'])==3 and {r['seed'] for r in status['completed']}==set(protocol['seeds'])
            and all(r['exit_code']==0 for r in status['completed']),'Incomplete diagnostic')
    source=ROOT/'scripts/probe_bc_action_noise.py';require(sha(source)==protocol['source_sha256'],'Diagnostic implementation changed')
    seeds=[];records=[];files={};expected_conditions=[(r['name'],r['noise_scale']) for r in protocol['conditions']]
    for seed in protocol['seeds']:
        folder=args.stage/f'seed{seed}';data=read(folder/'summary.json');manifest=read(folder/'manifest.json')
        require(manifest==data['manifest'] and manifest['seed']==seed and manifest['training_only'] and not manifest['project_dirty']
                and manifest['source_sha256']==sha(source) and manifest['initial_state_ids']==list(range(30))
                and manifest['conditions']==[list(x) for x in expected_conditions]
                and manifest['gradient_updates']==manifest['ppo_training_transitions']==0
                and data['gradients']==data['ppo_training_transitions']==0 and data['initial_mean_actions_unchanged']
                and data['policy_restored'] and data['normalization_unchanged'],'Changed no-training protocol')
        require(manifest['reset_seed_base']==10000 and manifest['action_seed_base']==20261120,'Changed paired random seeds')
        for name,digest in manifest['checkpoint_sha256'].items():
            require(sha(ROOT/protocol['initial_bc_source']/f'seed{seed}'/name)==digest,'Source checkpoint changed')
        require(len(data['episodes'])==120 and {(r['condition'],r['initial_state_id']) for r in data['episodes']}=={(name,i) for name,_ in expected_conditions for i in range(30)},'Missing condition/state')
        initials={};per_seed=[]
        for row in data['episodes']:
            name=row['condition'];state=row['initial_state_id'];path=folder/name/f'state{state}.json';full=read(path);trace=full['trajectory']
            require(full['result']==row and row['seed']==seed and row['noise_scale']==dict(expected_conditions)[name]
                    and row['bc_fitting_state']==(state!=28) and row['steps']==len(trace) and 1<=len(trace)<=250
                    and [r['step'] for r in trace]==list(range(1,len(trace)+1)),'Wrong episode identity or timing')
            require(full['initial']['initial_state_id']==state and not full['initial']['is_success'],'Wrong original initial state')
            for step in trace:
                require(step['initial_state_id']==state and step['reward']==float(step['is_success'])
                        and step['terminated']==bool(step['is_success']) and len(step['action'])==7
                        and all(math.isfinite(a) and abs(a)<=1 for a in step['action']),'Invalid native transition')
            require(row['success']==trace[-1]['is_success'] and not any(t['terminated'] or t['truncated'] for t in trace[:-1])
                    and (row['success'] or len(trace)==250) and row['native_return']==sum(t['reward'] for t in trace)==float(row['success'])
                    and row['ever_grasp_contact']==any(t['grasp_contact'] for t in trace)
                    and row['max_bowl_lift']==max(t['bowl_lift'] for t in trace)
                    and row['final_goal_gap']==trace[-1]['goal_gap'],'Summary differs from trajectory')
            if state in initials:require(initials[state]==row['initial_observation_sha256'],'Unmatched initial observation')
            initials[state]=row['initial_observation_sha256']
            require(len(row['action_std'])==7 and all(math.isfinite(v) and v>0 for v in row['action_std']),'Invalid action standard deviation')
            records.append(row);files[str(path.relative_to(args.stage))]=dict(bytes=path.stat().st_size,sha256=sha(path))
        base_std=next(r['action_std'] for r in data['episodes'] if r['condition']=='deterministic')
        for name,scale in expected_conditions:
            group=[r for r in data['episodes'] if r['condition']==name];factor=1 if scale is None else scale
            require(all(all(math.isclose(a,b*factor,abs_tol=1e-7,rel_tol=1e-6) for a,b in zip(r['action_std'],base_std)) for r in group),'Wrong noise scaling')
            per_seed.append(dict(condition=name,successes=sum(r['success'] for r in group),episodes=30,environment_action_steps=sum(r['steps'] for r in group)))
        require(data['environment_action_steps']==sum(r['environment_action_steps'] for r in per_seed),'Wrong action cost')
        seeds.append(dict(seed=seed,conditions=per_seed,environment_action_steps=data['environment_action_steps'],manifest_sha256=sha(folder/'manifest.json'),summary_sha256=sha(folder/'summary.json')))
    groups=[];paired=[]
    for name,scale in expected_conditions:
        group=[r for r in records if r['condition']==name]
        scores=[next(c['successes']/30 for c in s['conditions'] if c['condition']==name) for s in seeds]
        groups.append(dict(condition=name,noise_scale=scale,successes=sum(r['success'] for r in group),episodes=90,
            per_seed_success_rate=scores,mean_success_rate=statistics.mean(scores),sample_std_success_rate=statistics.stdev(scores),
            environment_action_steps=sum(r['steps'] for r in group),fitted_states_successes=sum(r['success'] for r in group if r['bc_fitting_state']),
            fitted_states_episodes=87,excluded_state28_successes=sum(r['success'] for r in group if not r['bc_fitting_state']),excluded_state28_episodes=3))
    for seed in protocol['seeds']:
        for state in range(30):
            row=dict(seed=seed,initial_state_id=state,bc_fitting_state=state!=28)
            for name,_ in expected_conditions:row[name]=int(next(r['success'] for r in records if r['seed']==seed and r['initial_state_id']==state and r['condition']==name))
            paired.append(row)
    result=dict(training_only=True,engineering_only=True,formal_ppo_research_runs=0,gradient_updates=0,ppo_training_transitions=0,
        episodes=len(records),environment_action_steps=sum(r['steps'] for r in records),seeds=seeds,conditions=groups,
        protocol_sha256=sha(ROOT/'doc/results/bc_action_noise/preparation/protocol.json'),source_sha256=sha(source),
        limitations=['Training initial states only; no validation/test/generalization claim.',
            'One fixed noise RNG per state, shared across scales. This tests execution sensitivity, not later PPO learning.',
            'Executed concurrently with the end of method15; wall times are not isolated speed benchmarks.'])
    require(result['episodes']==360 and result['environment_action_steps']<=90000,'Wrong diagnostic budget')
    if args.output.exists():raise FileExistsError(args.output)
    staging=args.output.with_name(f'.noise-staging-{time.time_ns()}');staging.mkdir(parents=True,exist_ok=False)
    (staging/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (staging/'paired_training_states.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    for seed in protocol['seeds']:
        folder=staging/f'seed{seed}';folder.mkdir()
        for name in ('manifest.json','summary.json'):shutil.copy2(args.stage/f'seed{seed}'/name,folder/name)
    shutil.copy2(args.stage/'status.json',staging/'status.json');shutil.copy2(source,staging/'source.py')
    for path in sorted(args.stage.rglob('*')):
        if path.is_file():files[str(path.relative_to(args.stage))]=dict(bytes=path.stat().st_size,sha256=sha(path))
    with zipfile.ZipFile(staging/'file_manifest.zip','x',zipfile.ZIP_DEFLATED) as z:z.writestr('files.json',json.dumps(files,indent=2))
    for name,record in files.items():require(sha(args.stage/name)==record['sha256'],'Changed output during archive')
    verified=dict(passed=True,files=len(files),bytes=sum(v['bytes'] for v in files.values()),episodes=360,
        storage_scope='single_host',independent_second_copy=False,verification_host=socket.gethostname(),
        source_sha256=sha(Path(__file__)),verified_at=time.time(),note='Compact trajectory-derived results in Git; all 360 full trajectories retained in server outputs with file hashes.')
    (staging/'verification.json').write_text(json.dumps(verified,indent=2)+'\n')
    (staging/'archive_sha256.json').write_text(json.dumps({str(p.relative_to(staging)):sha(p) for p in sorted(staging.rglob('*')) if p.is_file()},indent=2)+'\n')
    staging.rename(args.output);print(json.dumps(result))


if __name__=='__main__':main()

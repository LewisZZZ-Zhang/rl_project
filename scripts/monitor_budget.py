"""Take a due-only 30-minute auxiliary-BC PPO process and learning snapshot."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):return json.loads(p.read_text())


def process(pid, expected=None):
    p=Path('/proc')/str(pid)
    try:
        fields=(p/'stat').read_text().rsplit(')',1)[1].split()
        cmd=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:return dict(pid=pid,exists=False)
    record=dict(pid=pid,exists=True,state=fields[0],start_ticks=int(fields[19]),cmdline=cmd)
    if expected:
        record['identity_matches']=(record['start_ticks']==expected['start_ticks'] and cmd==expected['cmdline'])
    return record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force',action='store_true',help='Only for requested status or incident checks')
    args=parser.parse_args()
    base=ROOT/'outputs/aux_bc_budget';folder=base/'monitoring';now=time.time()
    previous=read(folder/'last_check.json')
    if not args.force and now<previous['next_training_check_at']:
        print(json.dumps(dict(phase='not_due',next_training_check_at=previous['next_training_check_at'])))
        return
    start=read(base/'startup_verification.json');campaign=read(base/'campaign_status.json')
    result=dict(checked_at=now,checked_at_local=datetime.datetime.fromtimestamp(now).isoformat(),
        next_training_check_at=now+1800,controller=process(start['controller']['pid'],start['controller']),
        campaign=campaign,seeds=[])
    for name in ('formal/status.json','formal/runs/status.json'):
        if (base/name).exists():result[name]=read(base/name)
    result['active_processes']=[]
    for state in (campaign,result.get('formal/status.json',{})):
        pid=state.get('active_pid')
        if pid:
            record=process(pid)
            if record['exists']:
                record['command_matches_status']=record['cmdline'].strip()==' '.join(state.get('command',[]))
            result['active_processes'].append(record)
    for old in start['seeds']:
        seed=old['seed'];run=base/'formal/runs'/f'seed{seed}'
        row=dict(seed=seed,process=process(old['process']['pid'],old['process']))
        path=run/'progress.csv'
        if path.exists():
            rows=list(csv.DictReader(path.open()))
            complete=[r for r in rows if r.get('time/total_timesteps') and r.get('time/time_elapsed')]
            row['progress']={k:v for k,v in complete[-1].items() if k.startswith('time/')} if complete else {}
        path=run/'validation.csv'
        if path.exists():
            groups={}
            for value in csv.DictReader(path.open()):groups.setdefault(int(value['evaluation']),[]).append(value)
            row['validations']=[]
            for evaluation,values in sorted(groups.items()):
                if len(values)!=10 or {int(v['initial_state_id']) for v in values}!=set(range(30,40)):continue
                row['validations'].append(dict(evaluation=evaluation,successes=sum(float(v['success']) for v in values),episodes=len(values)))
        episodes=[]
        for path in run.glob('train_*.monitor.csv'):
            with path.open() as stream:episodes.extend(csv.DictReader(line for line in stream if not line.startswith('#')))
        row['native_training_episodes']=len(episodes)
        row['native_training_successes']=sum(v.get('is_success')=='True' for v in episodes)
        if (run/'bc_initialization.json').exists():
            bc=read(run/'bc_initialization.json')
            row['bc_initialization']={k:bc[k] for k in ('gradient_steps','training_samples','seconds','action_std','norm_observation_count')}
            values=list(csv.DictReader((run/'bc_validation.csv').open()))
            if len(values)!=10 or {int(v['initial_state_id']) for v in values}!=set(range(30,40)):
                raise ValueError('Incomplete BC-only checkpoint evaluation')
            row['bc_initialization']['successes']=sum(float(v['success']) for v in values)
            row['bc_initialization']['episodes']=len(values)
        if (run/'initialization_reuse.json').exists():
            row['initialization_reuse']=read(run/'initialization_reuse.json')
            row['supervision_cost_note']='Initial BC is inherited; auxiliary demonstration batches belong to joint PPO steps, with matched pure BC continuation reported separately'
        auxiliary=run/'auxiliary_batches.jsonl'
        if auxiliary.exists():
            for line in reversed(auxiliary.read_text().splitlines()):
                try:batch=json.loads(line)
                except json.JSONDecodeError:continue
                row['auxiliary_bc']=dict(actual_joint_batches=batch['auxiliary_minibatch'],
                    sample_exposures=batch['auxiliary_minibatch']*256,last_ppo_timesteps=batch['ppo_timesteps'],
                    coefficient=batch['coefficient'],last_nll=batch['nll'],normalization_count=batch['norm_count'])
                break
        if (run/'complete.json').exists():row['complete']=read(run/'complete.json')
        result['seeds'].append(row)
    destination=folder/f'check_{int(now)}.json'
    destination.write_text(json.dumps(result,indent=2)+'\n')
    temporary=folder/'last_check.tmp';temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(folder/'last_check.json')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

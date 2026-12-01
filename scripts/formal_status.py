"""Export a compact, read-only formal queue snapshot for the local Experiment Hub."""
import argparse
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]


def load(path, default=None):
    """Treat absent outputs as absent evidence, never as zero performance."""
    return json.loads(path.read_text()) if path.is_file() else default


def main():
    """Check actual process identity and collect only recorded progress/results."""
    parser=argparse.ArgumentParser();parser.add_argument('--campaign',choices=['formal_v1','formal_extreme_v1','formal_midclip_v1','formal_lowmid_v1'],default='formal_v1');args=parser.parse_args()
    queue=load(ROOT/'.runtime'/args.campaign/'queue_state.json')
    assert queue is not None,'Queue not launched'
    rows=[]
    for entry in queue['runs']:
        folder=ROOT/entry['output'];progress=load(folder/'progress.json',{})
        cfg=load(ROOT/entry['config']);manifest=load(folder/'manifest.json',{})
        cmd=Path(f"/proc/{entry.get('pid',0)}/cmdline")
        command=cmd.read_bytes() if cmd.exists() else b''
        alive=bool(command and entry['output'].encode() in command and b'scripts/train.py' in command)
        record=dict(id=entry['id'],condition=f"{cfg['group']}-{cfg['task']}",seed=cfg['seed'],gpu=entry.get('gpu'),
            status=entry['status'],alive=alive,stage=progress.get('stage','initializing' if alive else entry['status']),
            steps=progress.get('training_steps',progress.get('steps',0)),target=cfg['total_timesteps'],output=entry['output'],
            initial_policy_sha256=manifest.get('initial_policy_sha256'),commit=manifest.get('commit'))
        if entry['status']=='external':record.update(alive=False,stage='assigned_external',assigned_host=entry.get('assigned_host'))
        if entry['status']=='running' and not alive:record['status']='process_exit_pending_review'
        if record['stage']=='evaluation':record['evaluation_checkpoint']=progress.get('steps')
        if entry['status']=='complete':
            result=load(folder/f"step{cfg['total_timesteps']}/evaluation/summary.json")
            record['final_result']={k:result[k] for k in ['successes','success_rate','mean_return','groups','completed_episodes']}
        rows.append(record)
    pid=queue['pid'];cmd=Path(f'/proc/{pid}/cmdline')
    supervisor_alive=cmd.exists() and b'scripts/launch_formal.py' in cmd.read_bytes()
    snapshot=dict(updated=time.time(),host=os.uname().nodename,scheduler_pid=pid,scheduler_alive=supervisor_alive,
        status=queue['status'],groups=queue.get('groups'),managed_runs=queue.get('managed_runs',len(queue['runs'])),protocol_sha256=queue['protocol_sha256'],runs=rows)
    target=ROOT/'outputs'/(args.campaign.removesuffix('_v1')+'_status')/'summary.json';target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(snapshot,indent=2)+'\n')
    print(json.dumps(snapshot))


if __name__=='__main__':main()

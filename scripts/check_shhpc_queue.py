"""Export one scheduled observation of the D-only 4090D queue and syncable artifacts."""
import json
import os
from pathlib import Path
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    """Load an existing status artifact without inferring results from absence."""
    return json.loads(path.read_text())


def live(pid, expected):
    """Check exact process command identity; stale PIDs are not evidence of work."""
    path=Path('/proc')/str(pid)/'cmdline'
    try:
        args=path.read_bytes().split(b'\0')
        return expected.encode() in args
    except (FileNotFoundError,ProcessLookupError):return False


def main():
    """Read real process/step evidence once; do not poll or alter the training queue."""
    state=read(ROOT/'.runtime/formal_extreme_shhpc/queue_state.json');rows=[];files=[]
    for item in state['runs']:
        folder=ROOT/item['output'];cfg=read(ROOT/item['config']);progress=read(folder/'progress.json') if (folder/'progress.json').exists() else {}
        row=dict(id=item['id'],status=item['status'],alive=live(item.get('pid',0),'scripts/train.py'),stage=progress.get('stage',item['status']),steps=progress.get('training_steps',progress.get('steps',0)),target=cfg['total_timesteps'])
        if item['status']=='running' and not row['alive']:row['status']='process_exit_pending_review'
        if row['stage']=='evaluation':row['evaluation_checkpoint']=progress.get('steps')
        if item['status']=='complete':
            audit=read(folder/'artifact_audit.json');assert audit['passed']
            row['final_successes']=audit['evaluations'][-1]['successes']
            for name in ['manifest.json','complete.json','artifact_audit.json','episodes.jsonl','optimizer_updates.jsonl','progress.csv']:
                files.append(str((folder/name).relative_to(ROOT)))
            files.extend(str(p.relative_to(ROOT)) for p in folder.glob('step*/evaluation/summary.json'))
        rows.append(row)
    snapshot=dict(updated=time.time(),host=os.uname().nodename,slurm_job_id=state['slurm_job_id'],scheduler_pid=state['pid'],scheduler_alive=live(state['pid'],'scripts/launch_shhpc_extreme.py'),queue_status=state['status'],completed=sum(r['status']=='complete' for r in rows),remaining_allocation_seconds=state['allocation_end']-time.time(),runs=rows)
    target=ROOT/'outputs/formal_extreme_shhpc_status';target.mkdir(parents=True,exist_ok=True)
    (target/'summary.json').write_text(json.dumps(snapshot,indent=2)+'\n');(target/'files_to_sync.txt').write_text('\n'.join(files)+'\n')
    print(json.dumps(snapshot))


if __name__=='__main__':main()

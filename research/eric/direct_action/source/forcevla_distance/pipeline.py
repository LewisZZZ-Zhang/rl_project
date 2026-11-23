"""Locked, resumable train/final-checkpoint/sharded-evaluation pipeline."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def latest_committed_checkpoint(root):
    paths=[p for p in Path(root).glob('*') if p.is_dir() and p.name.isdigit() and (p/'_CHECKPOINT_METADATA').exists()]
    return max(map(lambda p:int(p.name),paths),default=None)


def final_checkpoint_ready(path,updates):
    path=Path(path)
    if path.name!=str(updates-1) or not all((path/name).exists() for name in ('params','assets','train_state','_CHECKPOINT_METADATA')):return False
    progress=path.parent/'progress.json'
    return progress.exists() and json.loads(progress.read_text()).get('completed_updates')==updates


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--variant',required=True,choices=['text','scalar','history','goalhistory']);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=Path(a.root);run=root/a.variant;run.mkdir(parents=True,exist_ok=True)
    lock=open(run/('smoke_pipeline.lock' if a.smoke else 'pipeline.lock'),'a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not a.smoke and not (run/'PREFLIGHT.json').exists():
        result=subprocess.run([sys.executable,'-m','forcevla_distance.pipeline','--root',str(root),'--variant',a.variant,'--smoke'])
        if result.returncode==75:return 75
        result.check_returncode()
    namespace='smoke' if a.smoke else 'seed42';updates=3 if a.smoke else 30000
    checkpoints=run/'checkpoints'/f'distance_{a.variant}_lora'/namespace;final=checkpoints/str(updates-1)
    if not final_checkpoint_ready(final,updates):
        command=[sys.executable,'scripts/train_distance.py','--variant',a.variant,'--dataset',str(root/'dataset'),'--assets',str(root/'assets'),'--output',str(run)]
        if a.smoke:command.append('--smoke')
        if latest_committed_checkpoint(checkpoints) is not None:command.append('--resume')
        result=subprocess.run(command)
        if result.returncode==75:return 75
        result.check_returncode()
    if not final_checkpoint_ready(final,updates):return 75  # Allocation deadline: resume on the next allocation.
    output=run/('smoke_evaluation' if a.smoke else 'evaluation')
    devices=os.environ['CUDA_VISIBLE_DEVICES'].split(',');devices=devices[:1] if a.smoke else devices
    for regime in (['id'] if a.smoke else ['id','ood']):
        workers=[]
        for rank,device in enumerate(devices):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=device,MUJOCO_EGL_DEVICE_ID=device)
            command=[sys.executable,'-m','forcevla_distance.evaluate','--variant',a.variant,'--checkpoint',str(final),'--assets',str(root/'assets'),'--run-root',str(run),'--output',str(output),'--regime',regime,'--rank',str(rank),'--shards',str(len(devices))]
            if a.smoke:command.extend(['--smoke','--max-steps','4'])
            workers.append(subprocess.Popen(command,env=env))
        codes=[worker.wait() for worker in workers]
        if any(codes):
            if all(code in (0,75) for code in codes):return 75
            raise RuntimeError(f'evaluation workers failed: {codes}')
    if a.smoke:
        from forcevla_distance.gates import write_preflight
        write_preflight(run,a.variant)
    if not a.smoke:subprocess.run([sys.executable,'-m','forcevla_distance.evaluate','--summary','--output',str(output)],check=True)

if __name__=='__main__':sys.exit(main())

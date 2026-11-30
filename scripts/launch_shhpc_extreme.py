"""Run all ten D configurations sequentially inside an allocated 4090D Slurm job."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from launch_formal import verify_result,publish,read

ROOT=Path(__file__).resolve().parents[1]


def allocation_end():
    """Read this allocation's actual deadline rather than assuming another 24 hours."""
    import datetime
    record=subprocess.check_output(['scontrol','show','job',os.environ['SLURM_JOB_ID'],'-o'],text=True)
    value=next(field.split('=',1)[1] for field in record.split() if field.startswith('EndTime='))
    return datetime.datetime.fromisoformat(value).timestamp()


def main():
    """Execute fixed runs once; stop on failure or insufficient time before a new run."""
    parser=argparse.ArgumentParser();parser.add_argument('--continue-queue',action='store_true');args=parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')=='0'
    runtime=ROOT/'.runtime/formal_extreme_shhpc';runtime.mkdir(parents=True,exist_ok=True)
    lock=(runtime/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    protocol=ROOT/'configs/formal_extreme/protocol.json';digest=hashlib.sha256(protocol.read_bytes()).hexdigest()
    gate=read(ROOT/'.runtime/shhpc_extreme_check.json');assert gate['passed'] and gate['protocol_sha256']==digest
    queue=read(ROOT/'configs/formal_extreme/queue.json');assert queue['protocol_sha256']==digest
    runs=[i for i in queue['runs'] if i['id'].startswith('D-')];assert len(runs)==10
    statefile=runtime/'queue_state.json';deadline=allocation_end()
    if args.continue_queue:
        state=read(statefile);assert state['protocol_sha256']==digest
        assert state['status']=='awaiting_allocation',state['status']
        assert [{k:i[k] for k in ['id','config','output','config_sha256']} for i in state['runs']]==runs
        assert all(i['status'] in ['queued','complete'] for i in state['runs'])
        state.setdefault('prior_allocations',[]).append(state['slurm_job_id'])
    else:
        assert not statefile.exists(),'Existing queue; inspect before explicitly continuing'
        assert all(not (ROOT/i['output']).exists() for i in runs)
        state=dict(protocol_sha256=digest,runs=[dict(**i,status='queued') for i in runs],started=time.time(),groups=['D'],host='shhpc')
    state.update(pid=os.getpid(),slurm_job_id=os.environ['SLURM_JOB_ID'],allocation_end=deadline,status='running');publish(statefile,state)
    for item in state['runs']:
        if item['status']=='complete':continue
        assert hashlib.sha256((ROOT/item['config']).read_bytes()).hexdigest()==item['config_sha256']
        cfg=read(ROOT/item['config']);assert cfg['group']=='D'
        prior=[i['elapsed_seconds'] for i in state['runs'] if i['status']=='complete' and i['id'].split('-')[1]==cfg['task']]
        reserve=max(prior)*1.35+1800 if prior else (6*3600 if cfg['task']=='open' else 3*3600)
        if deadline-time.time()<reserve:
            state.update(status='awaiting_allocation',updated=time.time(),reason='Insufficient allocation time to start a full new run',required_seconds=reserve)
            publish(statefile,state);print(json.dumps(state));return
        assert shutil.disk_usage(ROOT).free>15*1024**3,'Insufficient disk reserve'
        assert not (ROOT/item['output']).exists(),item['output']
        path=runtime/(item['id']+'.log')
        with path.open('x') as log:
            proc=subprocess.Popen(['bash','scripts/on_shhpc.sh','python','-u','scripts/train.py','--config',item['config'],'--output',item['output']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            item.update(status='running',pid=proc.pid,started=time.time(),log=str(path.relative_to(ROOT)));publish(statefile,state)
            code=proc.wait()
        item.update(exit_code=code,finished=time.time(),elapsed_seconds=time.time()-item['started'])
        try:
            assert code==0,f'Training/evaluation process exited {code}'
            item['result']=verify_result(item)
            audit_log=runtime/(item['id']+'.audit.log')
            with audit_log.open('x') as log:
                subprocess.run(['bash','scripts/on_shhpc.sh','python','scripts/audit_formal_run.py',item['output']],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
            assert read(ROOT/item['output']/'artifact_audit.json')['passed']
            item['status']='complete'
        except Exception as exc:
            item.update(status='failed',error=str(exc));state.update(status='failure_requires_review',updated=time.time());publish(statefile,state);raise
        state.update(completed_runs=sum(i['status']=='complete' for i in state['runs']),updated=time.time());publish(statefile,state)
    state.update(status='complete',finished=time.time());publish(statefile,state);print('All ten D runs trained, evaluated and audited.')


if __name__=='__main__':main()

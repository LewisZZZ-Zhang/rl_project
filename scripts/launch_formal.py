"""Run the frozen formal queue on user-authorized GPUs without automatic retries."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    """Read an existing JSON artifact, never infer success from a missing file."""
    return json.loads(Path(path).read_text())


def publish(path, value):
    """Atomically expose queue state to the assistant and Hub exporter."""
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def verify_result(item):
    """Require every registered checkpoint and all 50 frozen evaluation episodes."""
    folder=ROOT/item['output'];config=read(ROOT/item['config']);done=read(folder/'complete.json')
    assert done['steps']==config['total_timesteps'] and not done['probe'] and not done['early_stop_reason']
    for step in config['evaluation_steps']:
        checkpoint=folder/f'step{step}';ev=read(checkpoint/'evaluation/summary.json')
        assert ev['complete'] and ev['completed_episodes']==50 and ev['steps']==step
        assert [e['initial_state_id'] for e in ev['episodes']]==list(range(50))
        assert ev['frozen_policy_verified'] and ev['frozen_normalization_verified']
        assert ev['groups']['train']['episodes']==30 and ev['groups']['heldout']['episodes']==20
        for sid in range(50):
            for suffix in ['mp4','npz']:
                assert (checkpoint/f'evaluation/state{sid:02d}.{suffix}').stat().st_size>0
        assert (checkpoint/'model.zip').is_file() and (checkpoint/'normalization.pkl').is_file()
    metrics=[json.loads(line) for line in (folder/'optimizer_updates.jsonl').read_text().splitlines()]
    rollout=config['n_envs']*config['ppo']['n_steps']
    assert [m['steps'] for m in metrics]==list(range(rollout,config['total_timesteps']+1,rollout))
    episodes=[json.loads(line) for line in (folder/'episodes.jsonl').read_text().splitlines()]
    assert episodes and all(e['initial_state_id'] in range(30) for e in episodes)
    return dict(final_successes=read(folder/f"step{config['total_timesteps']}/evaluation/summary.json")['successes'],elapsed_seconds=done['elapsed_seconds'])


class AdoptedProcess:
    """Observe an existing training process without stopping or restarting it."""
    def __init__(self, item):
        """Pin the existing PID to its exact configuration/output and start time."""
        self.pid=item['pid'];self.item=item
        proc=Path(f'/proc/{self.pid}')
        if (proc/'cmdline').exists() and (proc/'cmdline').read_bytes():
            args=(proc/'cmdline').read_bytes().split(b'\0')
            assert item['config'].encode() in args and item['output'].encode() in args,'PID identity mismatch'
            self.start=(proc/'stat').read_text().rsplit(')',1)[1].split()[19]
        else:self.start=None

    def poll(self):
        """Return live status or defer successful completion to the artifact audit."""
        proc=Path(f'/proc/{self.pid}')
        try:
            fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
            if self.start and fields[19]==self.start and fields[0]!='Z':return None
        except (FileNotFoundError,ProcessLookupError):pass
        return 0 if (ROOT/self.item['output']/'complete.json').exists() else 1


def main():
    """Start up to the authorized concurrency per GPU; preserve failures and stop further launches."""
    parser=argparse.ArgumentParser();parser.add_argument('--parallel-per-gpu',type=int,default=2);parser.add_argument('--wait-for-check-pid',type=int);parser.add_argument('--resume-supervisor',action='store_true');parser.add_argument('--gpus',type=int,nargs='+',default=[6,7]);parser.add_argument('--campaign',choices=['formal_v1','formal_extreme_v1'],default='formal_v1');parser.add_argument('--groups',nargs='+',choices=['A','B','C','Z','D']);args=parser.parse_args()
    assert args.parallel_per_gpu in [1,2,3]
    assert args.gpus and len(set(args.gpus))==len(args.gpus) and set(args.gpus)<=set([4,5,6,7])
    config_dir=ROOT/('configs/formal_extreme' if args.campaign=='formal_extreme_v1' else 'configs/formal')
    check_path=ROOT/('.runtime/formal_extreme_check.json' if args.campaign=='formal_extreme_v1' else '.runtime/formal_check.json')
    runtime=ROOT/'.runtime'/args.campaign;runtime.mkdir(parents=True,exist_ok=True)
    lock=(runtime/'scheduler.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.wait_for_check_pid:
        process=Path(f'/proc/{args.wait_for_check_pid}/cmdline')
        if process.exists():
            assert b'scripts/check_formal.py' in process.read_bytes(),'Wrong engineering-check PID'
        publish(runtime/'waiting_for_check.json',dict(scheduler_pid=os.getpid(),check_pid=args.wait_for_check_pid,started=time.time()))
        while process.exists() and b'scripts/check_formal.py' in process.read_bytes():
            time.sleep(30)
        # A failed check never writes formal_check.json, so the assertion below stops launch.
    queue=read(config_dir/'queue.json');protocol=read(config_dir/'protocol.json')
    digest=hashlib.sha256((config_dir/'protocol.json').read_bytes()).hexdigest()
    groups=args.groups or list(protocol['groups'])
    assert groups and set(groups)<=set(protocol['groups'])
    managed_ids={item['id'] for item in queue['runs'] if item['id'].split('-')[0] in groups}
    assert queue['protocol_sha256']==digest
    assert read(check_path)['passed']
    assert read(check_path)['protocol_sha256']==digest
    statefile=runtime/'queue_state.json'
    active={};failed=False
    if args.resume_supervisor:
        state=read(statefile)
        assert state['protocol_sha256']==digest
        assert [{k:item[k] for k in ['id','config','output','config_sha256']} for item in state['runs']]==queue['runs']
        state.setdefault('supervisor_history',[]).append(dict(pid=state['pid'],replaced=time.time()))
        state['pid']=os.getpid()
        for item in state['runs']:
            assert hashlib.sha256((ROOT/item['config']).read_bytes()).hexdigest()==item['config_sha256']
            if item['status']=='running':
                process=AdoptedProcess(item);stream=(ROOT/item['log']).open('a')
                active[process.pid]=(process,item,stream)
            elif item['status']=='queued':assert not (ROOT/item['output']).exists()
            elif item['status']=='failed':failed=True
    else:
        if statefile.exists():raise FileExistsError('Existing queue state; inspect before explicitly recovering')
        for item in queue['runs']:
            assert not (ROOT/item['output']).exists(),item['output']
            assert hashlib.sha256((ROOT/item['config']).read_bytes()).hexdigest()==item['config_sha256']
        state=dict(pid=os.getpid(),started=time.time(),protocol_sha256=digest,status='running',runs=[dict(**item,status='queued') for item in queue['runs']])
    assert all(item['gpu'] in args.gpus for _,item,_ in active.values())
    assert all(item['id'] in managed_ids for _,item,_ in active.values())
    state['groups']=groups
    state['scope']='Only assigned groups; external runs are not claimed complete'
    state['managed_runs']=len(managed_ids)
    state['parallel_per_gpu']=args.parallel_per_gpu
    state['gpus']=args.gpus
    publish(statefile,state)
    while True:
        for pid,(process,item,stream) in list(active.items()):
            code=process.poll()
            if code is None:continue
            stream.close();item['exit_code']=code;item['finished']=time.time()
            try:
                assert code==0,f'Run process exited {code}'
                item['result']=verify_result(item);item['status']='complete'
            except Exception as exc:
                item['status']='failed';item['error']=str(exc);failed=True
            del active[pid]
        # Check identical random initial policies for matched task/seed across clip groups.
        initial={}
        for item in state['runs']:
            manifest=ROOT/item['output']/'manifest.json'
            if not manifest.exists():continue
            record=read(manifest)
            if 'initial_policy_sha256' not in record:continue
            cfg=record['config'];key=(cfg['task'],cfg['seed']);value=record['initial_policy_sha256']
            if key in initial and initial[key]!=value:
                failed=True;state['error']='Paired initial policy hashes differ'
            initial[key]=value
            if protocol.get('baseline_outputs'):
                baseline=read(ROOT/protocol['baseline_outputs']/f"a_{cfg['task']}_seed{cfg['seed']}"/'manifest.json')
                if baseline['initial_policy_sha256']!=value:
                    failed=True;state['error']='Initial policy differs from paired ABC baseline'
        if not failed:
            for gpu in args.gpus:
                while sum(i['gpu']==gpu for _,i,_ in active.values())<args.parallel_per_gpu:
                    pending=next((i for i in state['runs'] if i['status']=='queued' and i['id'] in managed_ids),None)
                    if pending is None:break
                    if shutil.disk_usage(ROOT).free<protocol['execution']['minimum_free_disk_gib']*1024**3:
                        state['resource_wait']='Disk reserve below 15GiB';break
                    memory=dict(line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())
                    available_kib=int(memory['MemAvailable'].split()[0])
                    if available_kib<32*1024**2:
                        state['resource_wait']='Host available memory below32GiB';break
                    free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                    if free<12000:
                        state['resource_wait']=f'GPU{gpu} free memory below12GiB';break
                    command=['bash','scripts/on_145.sh','python','-u','scripts/train.py','--config',pending['config'],'--output',pending['output']]
                    env=dict(os.environ,RL_PHYSICAL_GPU=str(gpu));logpath=runtime/(pending['id']+'.log');stream=logpath.open('w')
                    process=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                    pending.update(status='running',gpu=gpu,pid=process.pid,started=time.time(),log=str(logpath.relative_to(ROOT)))
                    active[process.pid]=(process,pending,stream)
                    # Leave a startup gap for EGL allocation before placing another process.
                    publish(statefile,state);time.sleep(15)
        state['updated']=time.time();state['active_runs']=len(active)
        state['completed_runs']=sum(i['status']=='complete' for i in state['runs'])
        state['failed_runs']=sum(i['status']=='failed' for i in state['runs'])
        state['status']='failure_requires_review' if failed else 'running'
        if not active and (failed or state['completed_runs']==len(managed_ids)):
            state['status']='failed' if failed else 'complete';publish(statefile,state);break
        publish(statefile,state)
        # This local dispatcher only schedules subprocesses; assistant polling stays1800s.
        time.sleep(30)
    if failed:raise RuntimeError('Formal queue stopped launching after a verified failure')


if __name__=='__main__':main()

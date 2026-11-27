"""Prepare three matched BC→PPO arms and bound concurrency on NYUSH145 GPU7."""

import argparse
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

from rl_project.paths import ROOT
from rl_project.report_native_env import task_spec
from run_report_ppo import write


def alive(pid):
    """Validate live ownership and command, rather than trusting a stale pidfile."""
    try:
        path = Path(f'/proc/{pid}')
        command = (path/'cmdline').read_bytes()
        return path.stat().st_uid == os.getuid() and b'run_report_ppo.py' in command
    except (FileNotFoundError, ProcessLookupError):
        return False


def wait_exit(pids):
    """Block on a process exit without repeated GPU/process polling."""
    pidfd_open = getattr(os, 'pidfd_open', None)
    if pidfd_open is None:
        time.sleep(1800)
        return
    handles = []
    try:
        poll = select.poll()
        for pid in pids:
            try:
                handle = pidfd_open(pid)
            except ProcessLookupError:
                return
            handles.append(handle)
            poll.register(handle, select.POLLIN)
        if handles:
            poll.poll()
        else:
            time.sleep(1800)
    finally:
        for handle in handles:
            os.close(handle)


class AdoptedRun:
    """Observe an existing owned training process without relaunching it."""

    def __init__(self, pid, output):
        self.pid, self.output = pid, output

    def poll(self):
        if alive(self.pid):
            return None
        result = self.output/'result.json'
        return 0 if result.exists() and json.loads(result.read_text()).get('complete') else 1

    @property
    def returncode(self):
        return self.poll()

    def wait(self):
        while self.poll() is None:
            wait_exit([self.pid])
        return self.poll()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-pids', nargs=3, type=int, required=True)
    parser.add_argument('--verified-gate', type=Path, required=True)
    parser.add_argument('--resume', action='store_true', help='Recover an exited supervisor, never restart an existing run')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
        raise ValueError('This cohort is authorized on GPU7 only')
    previous = None
    if args.resume:
        previous = json.loads((args.output/'status.json').read_text())
        old_proc = Path(f"/proc/{previous['supervisor_pid']}/cmdline")
        if old_proc.exists() and b'run_base_bc_cohort.py' in old_proc.read_bytes():
            raise RuntimeError('The old supervisor is still live')
        if previous['stage'] != 'error':
            raise ValueError('Resume only an explicitly recorded supervisor failure')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    gate = json.loads(args.verified_gate.read_text())
    if not gate.get('passed') or gate.get('trainable_parameters') != 2324623 or not gate.get('bc_to_ppo'):
        raise ValueError('Require a completed real-data BC-to-PPO engineering gate')
    children, ready, events = [], [], [] if previous is None else previous['events'].copy()
    if previous:
        events.append(dict(event='supervisor_recovered',previous_pid=previous['supervisor_pid'],
                           reason=previous.get('error'),time=time.time()))

    def status(stage, **extra):
        write(args.output/'status.json', dict(stage=stage, supervisor_pid=os.getpid(),
              children=[dict(id=e,pid=p.pid,returncode=p.poll()) for e,p in children],
              baseline_pids=args.baseline_pids, events=events, **extra))

    def run(command, logname):
        status('preparation', command=command)
        with (args.output/logname).open('x') as log:
            subprocess.run([sys.executable,'-u',*command],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)

    def dispatch():
        running = [pid for pid in args.baseline_pids if alive(pid)] + [p.pid for _,p in children if p.poll() is None]
        free = int(subprocess.check_output(['nvidia-smi','-i','7','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if ready and len(running) < 4 and free >= 12*1024:
            i = ready.pop(0)
            eid = f'E0{i+3}'
            config = f'configs/base_exploration/e0{i+3}_t{i}_bc_ppo_200704.json'
            output = ROOT/f'outputs/base_exploration_e0{i+3}_t{i}_bc_ppo_200704_seed1101_145_v1'
            if output.exists():
                raise FileExistsError(f'Refusing to overwrite or silently resume {output}')
            with Path(str(output)+'.log').open('x') as log:
                process = subprocess.Popen([sys.executable,'-u','scripts/run_report_ppo.py','--config',config,
                            '--output',str(output)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            Path(str(output)+'.pid').write_text(str(process.pid)+'\n')
            children.append((eid,process))
            events.append(dict(event='launched',id=eid,pid=process.pid,time=time.time()))
            status('running', ready=ready)
            return True
        return False

    try:
        for i in range(1,4):
            task = f'T{i}'
            spec = task_spec(task)
            source = str(ROOT/'data/libero_official'/spec['suite']/(spec['name']+'_demo.hdf5'))
            cache = ROOT/f'outputs/base_bc_cache_t{i}_native224_v1'
            if args.resume:
                cached = json.loads((cache/'dataset.json').read_text())
                if not cached['complete'] or cached['task'] != task or cached['engineering_only']:
                    raise ValueError('Resume requires intact completed research caches')
                output = ROOT/f'outputs/base_exploration_e0{i+3}_t{i}_bc_ppo_200704_seed1101_145_v1'
                if output.exists():
                    pid = int(Path(str(output)+'.pid').read_text())
                    recorded = [row for row in previous['children'] if row['id']==f'E0{i+3}' and row['pid']==pid]
                    if not recorded:
                        raise ValueError('Cannot adopt an unregistered existing run')
                    adopted = AdoptedRun(pid,output)
                    if adopted.poll() == 1:
                        raise RuntimeError('Existing experiment failed; do not silently restart it')
                    children.append((f'E0{i+3}',adopted))
                    continue
            else:
                run(['scripts/prepare_multimodal_bc.py','--task',task,'--source',source,
                     '--output',str(cache)],f'prepare_t{i}.log')
            ready.append(i)
            dispatch()
        while ready:
            if dispatch():
                continue
            pids = [p for p in args.baseline_pids if alive(p)] + [p.pid for _,p in children if p.poll() is None]
            status('waiting_for_slot',ready=ready)
            wait_exit(pids)
        status('all_launched')
        for eid, process in children:
            result = process.wait()
            events.append(dict(event='finished',id=eid,returncode=result,time=time.time()))
        status('children_finished',complete=all(p.returncode==0 for _,p in children),
               note='Independent result/video audit still required before publishing scores')
    except BaseException as exc:
        status('error',error=repr(exc),note='Existing training children are left running; do not blindly restart')
        raise


if __name__ == '__main__':
    main()

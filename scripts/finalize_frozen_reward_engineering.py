"""Wait for engineering postprocessing, independently archive, then exercise the launch gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    if not ok:raise ValueError(message)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--launch',type=Path,required=True)
    ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--finish',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    launch=read(a.launch);finish=a.finish.resolve();stage=a.stage.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    require(hasattr(os,'pidfd_open'),'Use system Python with pidfd support')
    dependencies=dict(read(finish/'status.json')['dependencies_sha256'])
    for name in ['scripts/archive_frozen_reward_results.py','src/rl_project/frozen_reward_gate.py',
        'scripts/check_frozen_reward_launch_gate.py','scripts/check_frozen_reward_transitions.py',
        'configs/native-5090/frozen-siglip-reward/formal.json',str(Path(__file__).relative_to(ROOT))]:dependencies[name]=sha(ROOT/name)
    state=dict(phase='waiting',pid=os.getpid(),started_at=time.time(),expected_postprocessor=launch,dependencies_sha256=dependencies,
        completed=[],active_pid=None,project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    def record():
        temp=out/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(out/'status.json')
    record()
    try:
        fd=None
        try:
            fd=os.pidfd_open(launch['pid']);proc=Path('/proc')/str(launch['pid'])
            require(int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])==launch['start_ticks'],'Postprocessor PID identity differs')
            state['postprocessor_identity_verified']=True;record()
            while not select.select([fd],[],[],60)[0]:pass
        except (ProcessLookupError,FileNotFoundError):state['postprocessor_already_ended']=True
        finally:
            if fd is not None:os.close(fd)
        require(read(finish/'status.json')['phase']=='complete','Engineering postprocessing did not complete')
        python=str(ROOT/'.runtime/envs/rl-siglip-5090/bin/python');archive=ROOT/'doc/results/frozen_reward/engineering_final_v1'
        commands=[('independent_archive',[python,'scripts/archive_frozen_reward_results.py','--stage',str(stage),'--finish',str(finish),
            '--progress',str(finish/'progress_videos'),'--demos',str(finish/'demos'),'--output',str(archive),'--engineering-validation']),
            ('launch_gate_checks',[python,'scripts/check_frozen_reward_launch_gate.py','--output',str(ROOT/'doc/results/frozen_reward/launch_gate_checks_v1.json')])]
        for phase,command in commands:
            for name,digest in dependencies.items():require(sha(ROOT/name)==digest,'Delivery dependency changed: '+name)
            state['phase']=phase
            with (out/(phase+'.log')).open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                state['active_pid']=child.pid;record();code=child.wait()
            state['completed'].append(dict(phase=phase,command=command,exit_code=code));state['active_pid']=None;record()
            require(code==0,'Engineering delivery failed: '+phase)
        state.update(phase='complete',ended_at=time.time(),archive_sha256=sha(archive/'archive_sha256.json'),
            launch_checks_sha256=sha(ROOT/'doc/results/frozen_reward/launch_gate_checks_v1.json'),
            remaining=['Review full engineering evidence, commit it, and launch formal study with 30-minute monitoring'])
        record()
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

"""Wait for the exact formal postprocessor, then archive and render the verified results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
def read(p):
    """Read frozen input or atomic delivery state."""
    return json.loads(Path(p).read_text())
def sha(p):
    """Hash an actual input file."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    """Reject missing or changed delivery evidence."""
    if not ok:raise ValueError(message)


def main():
    """Wait for every formal postprocessing phase, then independently archive and report."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    require(hasattr(os,'pidfd_open'),'Use system Python with pidfd support')
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Require committed delivery code')
    base=ROOT/'outputs/frozen_reward_budget';stage=base/'formal';finish=base/'formal_finish';launch=read(base/'formal_finish_launch_v1.json')
    previous=read(finish/'status.json');dependencies=dict(previous['dependencies_sha256'])
    for name in ['archive_frozen_reward_budget_results.py','write_frozen_reward_budget_report.py','write_frozen_reward_report.py','write_frozen_bc_report.py','write_budget_report.py','write_aux_bc_report.py',Path(__file__).name]:
        dependencies['scripts/'+name]=sha(ROOT/'scripts'/name)
    dependencies['src/rl_project/frozen_reward_budget_gate.py']=sha(ROOT/'src/rl_project/frozen_reward_budget_gate.py')
    config=ROOT/'configs/native-5090/frozen-siglip-reward-budget/formal.json';config_sha=sha(config)
    cfg=read(config);require(not cfg['engineering_smoke'] and cfg['steps']==4014080 and cfg['seeds']==[701,702,703],'Formal M20 delivery only')
    a.output.mkdir(parents=True,exist_ok=False)
    state=dict(phase='waiting',pid=os.getpid(),started_at=time.time(),expected_postprocessor=launch,
        dependencies_sha256=dependencies,config_sha256=config_sha,completed=[],active_pid=None,
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    def record():
        """Publish the current child and phase completion atomically."""
        temp=a.output/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(a.output/'status.json')
    def run(name,command):
        """Execute one phase against frozen source and preserve its exit status."""
        require(sha(config)==config_sha,'Configuration changed')
        for path,digest in dependencies.items():require(sha(ROOT/path)==digest,'Delivery dependency changed: '+path)
        state['phase']=name;record()
        with (a.output/(name+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
            state['active_pid']=child.pid;record();code=child.wait()
        state['completed'].append(dict(phase=name,command=command,exit_code=code));state['active_pid']=None;record()
        require(code==0,'Delivery phase failed: '+name)
    record()
    try:
        fd=None
        try:
            fd=os.pidfd_open(launch['pid']);stat=(Path('/proc')/str(launch['pid'])/'stat').read_text().rsplit(')',1)[1].split()
            require(int(stat[19])==launch['start_ticks'],'Wrong postprocessing process identity')
            state['postprocessor_identity_verified']=True;record()
            while not select.select([fd],[],[],55)[0]:pass
        except (ProcessLookupError,FileNotFoundError):state['postprocessor_already_ended']=True
        finally:
            if fd is not None:os.close(fd)
        finished=read(finish/'status.json')
        require(finished['phase']=='complete' and len(finished['completed'])==8 and all(x['exit_code']==0 for x in finished['completed']),
            'Postprocessing ended without all planned outputs')
        python=str(ROOT/'.runtime/envs/rl-siglip-5090/bin/python');archive=ROOT/'doc/results/frozen_reward_budget/final';report=ROOT/'doc/results/frozen_reward_budget/report'
        run('independent_archive',[python,'scripts/archive_frozen_reward_budget_results.py','--stage',str(stage),'--finish',str(finish),
            '--progress',str(finish/'progress_videos'),'--demos',str(finish/'demos'),'--output',str(archive)])
        run('report',[python,'scripts/write_frozen_reward_budget_report.py','--archive',str(archive),'--output',str(report)])
        proof=read(archive/'verification.json');publication=read(report/'verification.json')
        require(proof['passed'] and not proof['engineering_only'] and publication['passed'] and not publication['engineering_only'], 'Not formal results')
        state.update(phase='complete',ended_at=time.time(),archive_sha256=sha(archive/'archive_sha256.json'),
            report_verification_sha256=sha(report/'verification.json'),remaining=['Review findings, update main research narrative, matrix and publication artifacts, commit results'])
        record()
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

"""Finish M20 engineering delivery after the exact postprocessor exits successfully."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def read(path):
    """Read an input artifact or atomic process status."""
    return json.loads(Path(path).read_text())


def sha(path):
    """Hash the exact bytes used by a delivery phase."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition,message):
    """Stop on missing evidence or changed inputs."""
    if not condition:raise ValueError(message)


def main():
    """Wait for verified postprocessing, then archive, render, check and gate real evidence."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--reuse-archive',action='store_true');a=ap.parse_args();base=a.base.resolve();output=a.output.resolve()
    require(hasattr(os,'pidfd_open'),'Use system Python with pidfd support')
    certificate=ROOT/'outputs/frozen_reward_budget/engineering_delivery_complete_v1.json'
    require(not certificate.exists(),'Engineering delivery already complete; reuse its evidence')
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Require committed delivery source')
    stage=base/'stage';finish=base/'finish';launch=read(base/'finish_launch.json');post=read(finish/'status.json')
    config=ROOT/'configs/native-5090/frozen-siglip-reward-budget/smoke.json';cfg=read(config)
    require(cfg['engineering_smoke'] and cfg['seeds']==[997,998,999] and cfg['steps']==4096,'Engineering delivery only')
    dependencies=dict(post['dependencies_sha256'])
    extra=['scripts/archive_frozen_reward_budget_results.py','scripts/write_frozen_reward_budget_report.py',
        'scripts/check_frozen_reward_budget_report.py','scripts/check_frozen_reward_budget_launch_gate.py','scripts/verify_frozen_reward_budget_archive.py',
        'src/rl_project/frozen_reward_budget_gate.py','src/rl_project/frozen_reward_gate.py',
        'scripts/write_frozen_reward_report.py','scripts/write_frozen_bc_report.py','scripts/write_budget_report.py','scripts/write_aux_bc_report.py',
        str(Path(__file__).resolve().relative_to(ROOT))]
    dependencies.update({name:sha(ROOT/name) for name in extra});output.mkdir(parents=True,exist_ok=False)
    state=dict(phase='waiting',pid=os.getpid(),started_at=time.time(),expected_postprocessor=launch,
        config_sha256=sha(config),dependencies_sha256=dependencies,completed=[],active_pid=None,
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),engineering_only=True,archive_reused=a.reuse_archive)
    def record():
        """Publish delivery state atomically after every process transition."""
        temp=output/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(output/'status.json')
    def run(name,command):
        """Require frozen inputs, retain a phase log, and propagate its actual exit code."""
        require(sha(config)==state['config_sha256'],'Engineering config changed')
        for path,digest in dependencies.items():require(sha(ROOT/path)==digest,'Delivery dependency changed: '+path)
        state['phase']=name;record()
        with (output/(name+'.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',
                PYTHONPATH=str(ROOT/'.runtime/report-review-tools')))
            state['active_pid']=child.pid;record();code=child.wait()
        state['completed'].append(dict(phase=name,command=command,exit_code=code));state['active_pid']=None;record()
        require(code==0,'Engineering delivery failed: '+name)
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
        post=read(finish/'status.json')
        require(post['phase']=='complete' and len(post['completed'])==8 and all(r['exit_code']==0 for r in post['completed']),
            'Postprocessing did not complete all required phases')
        python=str(ROOT/'.runtime/envs/rl-siglip-5090/bin/python');results=ROOT/'doc/results/frozen_reward_budget'
        archive=results/'engineering_final_v1';report=results/'engineering_report_v1'
        if a.reuse_archive:
            run('independent_archive',[python,'scripts/verify_frozen_reward_budget_archive.py'])
        else:
            run('independent_archive',[python,'scripts/archive_frozen_reward_budget_results.py','--stage',str(stage),'--finish',str(finish),
                '--progress',str(finish/'progress_videos'),'--demos',str(finish/'demos'),'--output',str(archive),'--engineering-validation'])
        run('engineering_report',[python,'scripts/write_frozen_reward_budget_report.py','--archive',str(archive),'--output',str(report),'--engineering-validation'])
        run('report_checks',[python,'scripts/check_frozen_reward_budget_report.py','--archive',str(archive),'--report',str(report),
            '--output',str(results/'report_tools_checks_v1.json')])
        run('launch_gate_checks',[python,'scripts/check_frozen_reward_budget_launch_gate.py','--output',str(results/'launch_gate_checks_v1.json')])
        require(read(archive/'verification.json')['engineering_only'] and read(results/'launch_gate_checks_v1.json')['passed'],
            'Engineering or launch scope changed')
        state.update(phase='complete',ended_at=time.time(),archive_sha256=sha(archive/'archive_sha256.json'),
            report_checks_sha256=sha(results/'report_tools_checks_v1.json'),launch_checks_sha256=sha(results/'launch_gate_checks_v1.json'),
            remaining=['Review actual engineering results, complete formal orchestration and monitoring, commit and launch all formal seeds'])
        record()
        receipt=dict(passed=True,engineering_only=True,delivery_status=str((output/'status.json').relative_to(ROOT)),
            delivery_status_sha256=sha(output/'status.json'),archive_sha256=state['archive_sha256'],
            report_checks_sha256=state['report_checks_sha256'],launch_checks_sha256=state['launch_checks_sha256'],
            archive_reused=a.reuse_archive,completed_at=state['ended_at'])
        temp=certificate.with_suffix('.tmp');temp.write_text(json.dumps(receipt,indent=2)+'\n');temp.replace(certificate)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

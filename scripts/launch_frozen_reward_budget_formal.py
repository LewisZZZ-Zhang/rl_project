"""Launch one fully gated M20 formal campaign with postprocessing and 30-minute checks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.frozen_reward_budget_gate import require_formal_gate

BASE=ROOT/'outputs/frozen_reward_budget'
CONFIG=ROOT/'configs/native-5090/frozen-siglip-reward-budget/formal.json'


def atomic(path,value):
    """Publish a coordinator record without exposing partial JSON."""
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def preflight():
    """Require actual complete engineering delivery, gate probes and report checks."""
    cfg=read(CONFIG);gate=require_formal_gate(cfg)
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Commit all protocol and engineering evidence before launch')
    receipt=read(BASE/'engineering_delivery_complete_v1.json')
    require(receipt['passed'] and receipt['engineering_only'] and receipt['archive_sha256']==gate['archive_sha256']
        and sha(ROOT/receipt['delivery_status'])==receipt['delivery_status_sha256'],'Engineering completion receipt changed')
    delivery=read(ROOT/receipt['delivery_status'])
    require(delivery['phase']=='complete' and [r['phase'] for r in delivery['completed']]==['independent_archive','engineering_report','report_checks','launch_gate_checks']
        and all(r['exit_code']==0 for r in delivery['completed']),'Complete real engineering delivery is required')
    results=ROOT/'doc/results/frozen_reward_budget';checks=read(results/'report_tools_checks_v1.json')
    require(checks['passed'] and checks['engineering_only'] and checks['archive_sha256']==gate['archive_sha256']
        and checks['source_sha256']==sha(ROOT/'scripts/check_frozen_reward_budget_report.py')
        and checks['report_verification_sha256']==sha(results/'engineering_report_v1/verification.json'),'Actual engineering report checks changed')
    require(sha(results/'report_tools_checks_v1.json')==receipt['report_checks_sha256']
        and sha(results/'launch_gate_checks_v1.json')==receipt['launch_checks_sha256'],'Completed gate/report proof changed')
    proof=read(results/'engineering_report_v1/verification.json')
    for name,digest in proof['artifacts'].items():require(sha(results/'engineering_report_v1'/name)==digest,'Engineering report artifact changed')
    return cfg,gate


def main():
    """Start each controller once; startup failure preserves all processes and evidence."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--check-only',action='store_true');a=ap.parse_args()
    cfg,gate=preflight()
    if a.check_only:
        print(json.dumps(dict(passed=True,launch_performed=False,steps_per_seed=cfg['steps'],seeds=cfg['seeds'],gate=gate)));return
    require(not (BASE/'formal').exists() and not (BASE/'formal_launch_status_v1.json').exists(),'Formal campaign already exists; inspect existing identities instead of restarting')
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    state=dict(phase='starting',pid=os.getpid(),started_at=time.time(),project_commit=commit,config_sha256=sha(CONFIG),gate=gate,controllers=[])
    def record():
        """Retain every actual spawned process even if a later startup action fails."""
        atomic(BASE/'formal_launch_status_v1.json',state)
    def launch(name,command,status_path):
        """Detach one controller, persist its PID identity, and wait for its first status."""
        with (BASE/(name+'_coordinator_v1.log')).open('x') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
        try:fields=(Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()
        except FileNotFoundError:raise RuntimeError('Controller exited before identity capture: '+name)
        item=dict(pid=child.pid,start_ticks=int(fields[19]),command=command,started_at=time.time(),project_commit=commit)
        atomic(BASE/(name+'_launch_v1.json'),item);state['controllers'].append(dict(name=name,**item));record()
        while not status_path.exists():
            require(child.poll() is None,'Controller exited before status creation: '+name)
            time.sleep(.2)
        require(read(status_path)['phase']!='error','Controller reported startup failure: '+name)
        print(json.dumps(dict(started=name,pid=child.pid,start_ticks=item['start_ticks'])),flush=True)
        return item
    record()
    try:
        python=str(ROOT/'.runtime/envs/rl-siglip-5090/bin/python')
        training=launch('formal',[python,'scripts/run_frozen_reward_budget_stage.py','--config',str(CONFIG),'--output',str(BASE/'formal')],BASE/'formal/status.json')
        launch('formal_finish',['/usr/bin/python3','scripts/finish_frozen_reward_budget_stage.py','--stage',str(BASE/'formal'),
            '--output',str(BASE/'formal_finish'),'--launch',str(BASE/'formal_launch_v1.json'),'--config',str(CONFIG)],BASE/'formal_finish/status.json')
        launch('formal_delivery',['/usr/bin/python3','scripts/finalize_frozen_reward_budget_formal.py','--output',str(BASE/'formal_delivery')],BASE/'formal_delivery/status.json')
        atomic(BASE/'monitor_schedule_v1.json',dict(interval_seconds=1800,started_at=training['started_at'],
            next_training_check_at=training['started_at']+1800,training_launch_sha256=sha(BASE/'formal_launch_v1.json')))
        launch('scheduled_monitor',['/usr/bin/python3','scripts/monitor_frozen_reward_budget_campaign.py','--output',str(BASE/'scheduled_monitor_v1')],BASE/'scheduled_monitor_v1/status.json')
        state.update(phase='launched',ended_at=time.time(),next_training_check_at=training['started_at']+1800,
            note='Controller startup only; verify all learner manifests separately. Fixed final budget and all seeds remain unchanged.')
        record();print(json.dumps(dict(phase='launched',controllers=len(state['controllers']),next_training_check_at=state['next_training_check_at'])))
    except BaseException as error:
        state.update(phase='startup_error',error=str(error),ended_at=time.time(),recovery='Preserve and inspect every recorded controller; never restart merely because observation timed out.')
        record();raise


if __name__=='__main__':main()

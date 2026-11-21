"""Record scheduled training checks without changing, restarting, or selecting runs."""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'outputs/frozen_reward_budget'


def read(path):
    """Read one immutable input or atomic status file."""
    return json.loads(path.read_text())

def atomic(path,data):
    """Atomically write a monitor record without touching learner state."""
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)


def identity(launch):
    """Confirm PID and start ticks, treating zombies as exited."""
    proc=Path('/proc')/str(launch['pid'])
    try:
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        return dict(live=int(fields[19])==launch['start_ticks'] and fields[0]!='Z',state=fields[0],pid=launch['pid'])
    except FileNotFoundError:return dict(live=False,state=None,pid=launch['pid'])


def csv_rows(path):
    """Read only complete appended CSV lines."""
    if not path.exists():return []
    text=path.read_text()
    # Ignore only an unfinished trailing line while the trainer is appending.
    if text and not text.endswith('\n'):text=text[:text.rfind('\n')+1]
    return list(csv.DictReader(io.StringIO(text)))


def summarize_seed(job):
    """Summarize a fixed seed with the full 4,014,080-step denominator."""
    run=BASE/'formal/runs'/f"seed{job['seed']}";out=dict(seed=job['seed'],**identity(job),exit_code=job['exit_code'])
    points=[r for r in csv_rows(run/'progress.csv') if r.get('time/total_timesteps')]
    out.update(bc_reuse_verified=(run/'initialization_reuse.json').exists(),final_complete=(run/'complete.json').exists(),
        prefix_capture_present=(run/'post_update_prefix/capture.json').exists(),budget_steps=4014080)
    if points:
        row=points[-1];out['latest_progress']=row;out['nonfinite_metrics']=[k for k,v in row.items() if v and not math.isfinite(float(v))]
        steps=int(row['time/total_timesteps']);elapsed=float(row['time/time_elapsed']);fps=steps/elapsed if elapsed else None
        out.update(steps=steps,progress_percent=100*steps/4014080,average_fps=fps,
            estimated_remaining_training_hours=(4014080-steps)/fps/3600 if fps else None)
    evaluations={}
    for row in csv_rows(run/'validation.csv'):evaluations.setdefault(int(row['evaluation']),[]).append(row)
    complete=[rows for _,rows in sorted(evaluations.items()) if len(rows)==10 and [int(r['initial_state_id']) for r in rows]==list(range(30,40))]
    if complete:
        rows=complete[-1];out.update(intermediate_validation_step=int(rows[0]['step']),intermediate_success_rate=sum(float(r['success']) for r in rows)/10)
    bc=csv_rows(run/'bc_validation.csv')
    if len(bc)==10:out['bc_success_rate']=sum(float(r['success']) for r in bc)/10
    log=BASE/'formal'/f"seed{job['seed']}.log"
    if log.exists():
        with log.open('rb') as f:f.seek(max(0,log.stat().st_size-2000));out['log_tail']=f.read().decode(errors='replace')
    return out


def snapshot():
    """Collect scheduled metrics, process identities and resource snapshots."""
    status=read(BASE/'formal/status.json');seeds=[summarize_seed(job) for job in status['jobs']]
    coordinator=identity(read(BASE/'formal_launch_v1.json'));waiters={}
    for name in ['formal_finish','formal_delivery']:
        launch=read(BASE/(name+'_launch_v1.json'));state=read(BASE/name/'status.json')
        waiters[name]=dict(**identity(launch),phase=state['phase'],error=state.get('error'))
    result=dict(checked_at=time.time(),training_phase=status['phase'],coordinator=coordinator,seeds=seeds,waiters=waiters,
        estimate_scope='Training only; extrapolated from elapsed PPO time including evaluation; controls and replays excluded')
    for name,command in [('gpu',['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw','--format=csv,noheader']),('cpu',['vmstat','1','2'])]:
        try:result[name]=subprocess.check_output(command,text=True,timeout=10).strip()
        except (OSError,subprocess.SubprocessError) as error:result[name+'_error']=str(error)
    result['alerts']=[]
    if status['phase']=='error':result['alerts'].append('training controller reports error')
    if status['phase']=='running' and not coordinator['live']:result['alerts'].append('training controller missing while status running')
    for row in seeds:
        if row['exit_code'] not in (None,0):result['alerts'].append(f"seed{row['seed']}: nonzero process exit")
        if row.get('nonfinite_metrics'):result['alerts'].append(f"seed{row['seed']}: nonfinite metrics")
        if not row['live'] and not row['final_complete']:result['alerts'].append(f"seed{row['seed']}: process missing without completed final model")
    for name,row in waiters.items():
        if row['phase']=='error' or (row['phase']!='complete' and not row['live']):result['alerts'].append(name+': error or missing process')
    return result


def main():
    """Observe the campaign every 1800 seconds without selecting or restarting runs."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);schedule_path=BASE/'monitor_schedule_v1.json'
    schedule=read(schedule_path);require_interval=schedule['interval_seconds'];assert require_interval==1800
    state=dict(phase='waiting',pid=os.getpid(),started_at=time.time(),next_check_at=schedule['next_training_check_at'],checks=0)
    atomic(args.output/'status.json',state)
    try:
        while True:
            while time.time()<state['next_check_at']:time.sleep(max(0,min(55,state['next_check_at']-time.time())))
            observation=snapshot();path=args.output/f"{int(observation['checked_at'])}.json";atomic(path,observation)
            schedule.update(last_training_check_at=observation['checked_at'],next_training_check_at=observation['checked_at']+1800,last_snapshot=str(path.relative_to(ROOT)))
            atomic(schedule_path,schedule)
            state.update(checks=state['checks']+1,last_snapshot=str(path.relative_to(ROOT)),last_check_at=observation['checked_at'],next_check_at=schedule['next_training_check_at'],alerts=observation['alerts'])
            terminal=observation['training_phase'] in ('complete','error') or not observation['coordinator']['live']
            if terminal:
                state.update(phase='complete',ended_at=time.time(),reason='training is terminal; follow postprocessing separately')
                atomic(args.output/'status.json',state);break
            atomic(args.output/'status.json',state)
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());atomic(args.output/'status.json',state);raise


if __name__=='__main__':main()

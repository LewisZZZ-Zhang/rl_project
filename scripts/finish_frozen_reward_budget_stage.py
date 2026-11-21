"""Finish a frozen-vision budget study with exact-prefix and full replay/video checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]


def read(p):
    """Read an immutable input or atomic status JSON file."""
    return json.loads(Path(p).read_text())
def sha(p):
    """Hash the actual artifact or executable source bytes."""
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
    """Stop the pipeline on any missing or inconsistent required evidence."""
    if not ok:raise ValueError(message)


def main():
    """Wait for the exact learner, freeze dependencies, and complete all prescribed postprocessing."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--launch',type=Path,required=True);ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();stage=a.stage.resolve();output=a.output.resolve()
    require(hasattr(os,'pidfd_open'),'Use system python with pidfd support')
    launch=read(a.launch);cfg_path=a.config.resolve();cfg=read(cfg_path)
    python=str(ROOT/'.runtime/envs/rl-siglip-5090/bin/python')
    output.mkdir(parents=True,exist_ok=False)
    scripts=['audit_frozen_reward_budget_stage.py','continue_frozen_reward_budget_control.py','run_frozen_reward_budget_controls.py','verify_frozen_reward_budget_replays.py',
        'render_frozen_reward_budget_progress.py','build_frozen_reward_budget_demos.py','run_aux_bc_controls.py','run_visual_pilots.py','diagnose_bowl_policy.py','collect_bowl_demonstrations.py','build_frozen_bc_demos.py','audit_frozen_bc_stage.py',Path(__file__).name]
    scripts+=['verify_frozen_reward_budget_prefix.py','audit_frozen_reward_stage.py','continue_frozen_reward_control.py']
    paths=[ROOT/'scripts'/n for n in scripts]+[ROOT/'src/rl_project'/n for n in cfg['source_sha256']]
    dependencies={str(p.relative_to(ROOT)):sha(p) for p in paths}
    state=dict(phase='waiting',pid=os.getpid(),started_at=time.time(),expected_training_process=launch,
        dependencies_sha256=dependencies,completed=[],active_pids=[],configuration_sha256=sha(cfg_path))
    def record():
        """Atomically publish process identities and completed phase exit codes."""
        p=output/'status.tmp';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(output/'status.json')
    def frozen():
        """Require unchanged configuration and every bound postprocessing dependency."""
        require(sha(cfg_path)==state['configuration_sha256'],'Formal config changed')
        for name,h in dependencies.items():require(sha(ROOT/name)==h,'Frozen postprocessing dependency changed: '+name)
    def phase(commands,name):
        """Run independent commands together, retain their logs, and require all to succeed."""
        frozen();state.update(phase=name,active_pids=[]);record();children=[]
        for index,command in enumerate(commands):
            log=(output/f'{name}_{index}.log').open('x')
            p=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,
                OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
            state['active_pids'].append(p.pid);children.append((p,log,command));record()
        failures=[]
        for p,log,command in children:
            code=p.wait();log.close();state['completed'].append(dict(phase=name,command=command,exit_code=code));state['active_pids'].remove(p.pid);record()
            if code:failures.append(code)
        require(not failures,'Postprocessing phase failed: '+name)
    record()
    try:
        fd=None
        try:
            fd=os.pidfd_open(launch['pid']);proc=Path('/proc')/str(launch['pid'])
            require(int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])==launch['start_ticks'],'Wrong training process identity')
            state['training_identity_verified']=True;record()
            while not select.select([fd],[],[],60)[0]:pass
        except (ProcessLookupError,FileNotFoundError):state['training_already_ended']=True
        finally:
            if fd is not None:os.close(fd)
        training=read(stage/'status.json')
        require(training['phase']=='complete' and all(r['exit_code']==0 for r in training['jobs']),'Training ended without all successful seeds')
        phase([[python,'scripts/audit_frozen_reward_budget_stage.py','--stage',str(stage),'--config',str(cfg_path),'--output',str(output/'training_audit')]],'training_audit')
        if (stage/'audit/summary.json').exists():
            prior=read(stage/'audit/summary.json');current=read(output/'training_audit/summary.json')
            require(prior['config']==current['config'] and prior['seeds']==current['seeds'],'Existing audit differs from actual re-audit')
        else:shutil.copytree(output/'training_audit',stage/'audit')
        prefix=output/'prefix_replay'
        phase([[python,'scripts/verify_frozen_reward_budget_prefix.py','--stage',str(stage),'--output',str(prefix)]],'independent_prefix_replay')
        prefix_proof=read(prefix/'verification.json')
        require(prefix_proof['passed'] and len(prefix_proof['seeds'])==3
            and all(r['independent_final_evaluation_rows_matched']==10 for r in prefix_proof['seeds']),'Incomplete independent prefix replay')
        continued=output/'continued_bc'
        phase([[python,'scripts/run_frozen_reward_budget_controls.py','--stage',str(stage),'--output',str(continued)]],'matched_controls')
        phase([[python,'scripts/verify_frozen_reward_budget_replays.py','--stage',str(stage),'--continued',str(continued),
            '--seed',str(seed),'--output',str(output/f'replays_seed{seed}')] for seed in cfg['seeds']],'independent_replays')
        records=[read(output/f'replays_seed{seed}'/'verification.json') for seed in cfg['seeds']]
        require(all(r['passed'] and r['repeated_episodes']==120 and r['exact_pairs']==60 and len(r['models'])==3 for r in records),'Incomplete replay coverage')
        progress=output/'progress_videos';demos=output/'demos'
        phase([[python,'scripts/render_frozen_reward_budget_progress.py','--stage',str(stage),'--output',str(progress),'--prefix-replay',str(prefix)]],'progress_videos')
        phase([[python,'scripts/build_frozen_reward_budget_demos.py','--stage',str(stage),'--finish',str(output),
            '--progress',str(progress),'--output',str(demos)]],'comparison_demos')
        mid=read(progress/'verification.json');panels=read(demos/'index.json')
        require(mid['passed'] and len(mid['episodes'])==6*(len(cfg['retained_steps'])+1) and panels['passed'] and len(panels['demos'])==8+len(cfg['retained_steps']),'Incomplete formal video set')
        result=dict(passed=True,engineering_only=cfg['engineering_smoke'],independent_replay_episodes=360,exact_replay_pairs=180,probability_checked_models=9,
            independent_prefix_replay_episodes=30,prefix_replay_physical_actions=prefix_proof['independent_validation_actions'],
            prefix_replay_verification_sha256=sha(prefix/'verification.json'),raw_final_videos=sum(len(r['videos']) for r in records),raw_progress_videos=len(mid['episodes']),demos=len(panels['demos']),
            publication_ready=False,remaining=['Independent formal archive and research report update'],
            source_sha256=sha(Path(__file__)),training_audit_sha256=sha(stage/'audit/summary.json'),
            continued_audit_sha256=sha(continued/'audit/summary.json'),
            progress_verification_sha256=sha(progress/'verification.json'),demo_index_sha256=sha(demos/'index.json'),
            replay_verification_sha256={str(s):sha(output/f'replays_seed{s}'/'verification.json') for s in cfg['seeds']})
        (output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');state.update(phase='complete',ended_at=time.time());record()
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

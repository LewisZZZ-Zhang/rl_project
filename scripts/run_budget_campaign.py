"""Run fixed-budget method17 doubled budget, matched pure BC, native diagnostics and videos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from rl_project.budget_train import validate_config
from rl_project.budget_gate import require_formal_gate
from rl_project.bc_lr_train import read,digest,require

PREFLIGHT=ROOT/'doc/results/aux_bc_budget/libero_preflight'
CONFIG=ROOT/'configs/native-5090/auxiliary-bc-budget/formal.json'


def validate_preflight():
    require_formal_gate(read(CONFIG))
    summary=read(PREFLIGHT/'audit/summary.json');validate_config(summary['config'])
    backup=read(PREFLIGHT/'backup_verified.json');comparison=read(PREFLIGHT/'comparison/summary.json')
    require(backup['verified_sha256'] and backup['engineering_ppo_transitions']==12288
        and backup['raw_videos']==27 and backup['demos']==8
        and backup['continued_bc_optimizer_steps']==backup['joint_optimizer_steps']
        and backup['auxiliary_sample_exposures']==backup['joint_optimizer_steps']*256
        and comparison['verified'] and comparison['engineering_only']
        and set(comparison['conditions'])=={'bc_only','short_ppo_bc','long_ppo_bc','short_matched_bc','long_matched_bc'}
        and all(r['joint_optimizer_steps']==r['matched_pure_bc_optimizer_steps'] for r in comparison['costs']),
        'Missing matched-budget engineering evidence')
    return digest(PREFLIGHT/'archive_sha256.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    cfg=read(CONFIG);validate_config(cfg);gate=validate_preflight()
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703] and cfg['steps']==2007040
        and cfg['auxiliary_bc']['coefficient']==.1,'Unexpected formal method17 doubled budget protocol')
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Commit all formal sources before launch')
    args.output=args.output.resolve();stage=args.output/'formal';continued=args.output/'continued_bc'
    status_path=args.output/'campaign_status.json'
    require(not status_path.exists() and not stage.exists() and not continued.exists(),'Refuse to overwrite/restart an existing campaign')
    args.output.mkdir(parents=True,exist_ok=True)
    commands=[
        [sys.executable,'scripts/run_kl_experiment.py','--config',str(CONFIG),'--output',str(stage)],
        [sys.executable,'scripts/verify_budget_prefix.py','--stage',str(stage),'--output',str(args.output/'prefix_checks')],
        [sys.executable,'scripts/run_budget_bc_controls.py','--stage',str(stage),'--output',str(continued)],
        [sys.executable,'scripts/compare_budget_bc.py','--stage',str(stage),'--continued',str(continued),'--output',str(stage/'comparison')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_sampled'),'--sampled'],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(continued),'--output',str(continued/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(continued),'--output',str(continued/'diagnosis_sampled'),'--sampled'],
        [sys.executable,'scripts/replay_ladder.py','--run',str(continued/'runs/seed701'),'--output',str(continued/'replay'),'--video'],
        [sys.executable,'scripts/replay_ladder.py','--run',str(continued/'runs/seed701'),'--output',str(continued/'replay_sampled'),'--video','--action-seed','20261119'],
        [sys.executable,'scripts/build_budget_formal_demo.py','--stage',str(stage),'--continued',str(continued)],
        [sys.executable,'scripts/diagnose_bc_drift.py','--stage',str(stage),'--output',str(args.output/'formal_drift')],
    ]
    dependencies=[ROOT/p for p in ('scripts/run_budget_campaign.py','scripts/run_kl_experiment.py','scripts/run_visual_pilots.py',
        'scripts/run_budget_bc_controls.py','scripts/continue_budget_bc_control.py','scripts/compare_budget_bc.py',
        'scripts/build_budget_formal_demo.py','scripts/diagnose_bowl_policy.py','scripts/replay_ladder.py',
        'scripts/diagnose_bc_drift.py','scripts/audit_kl_pair.py','scripts/summarize_ladder.py','scripts/build_drawer_demo.py')]
    dependencies+=[ROOT/'scripts'/name for name in ('verify_budget_prefix.py','archive_budget_results.py','run_rebaseline_5090.py',
        'run_aux_bc_controls.py','continue_aux_bc_control.py','compare_aux_bc.py','compare_bc_lr_drift.py')]
    dependencies+=list((ROOT/'src/rl_project').glob('*.py'))
    frozen={str(p.relative_to(ROOT)):digest(p) for p in dependencies}
    state=dict(phase='running',coordinator_pid=os.getpid(),started_at=time.time(),completed=[],
        config_sha256=digest(CONFIG),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        engineering_archive_sha256=gate,runner_sha256=digest(Path(__file__)),dependencies_sha256=frozen,
        new_initialization_updates=0,auxiliary_coefficient=.1,matched_bc_continuation_required=True)
    def record():
        tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(status_path)
    record()
    try:
        for index,command in enumerate(commands):
            require(all(digest(ROOT/p)==v for p,v in frozen.items()),'Frozen campaign dependency changed between phases')
            with (args.output/f'campaign_{index}.log').open('x') as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
                state.update(command_index=index,active_pid=child.pid,command=command);record();code=child.wait()
            require(code==0,f'Formal phase {index} failed; preserve evidence')
            state['completed'].append(dict(command=command,exit_code=code));record()
        summary=read(stage/'audit/summary.json');comparison=read(stage/'comparison/summary.json')
        require(summary['config']==cfg and comparison['verified'] and not comparison['engineering_only'],'Unmatched formal results')
        state.update(phase='complete',active_pid=None,ended_at=time.time(),summary_sha256=digest(stage/'audit/summary.json'),
            comparison_sha256=digest(stage/'comparison/summary.json'),stable_pass=summary['stable_pass'],
            observed_feasible=summary['observed_feasible'],continued_bc_summary_sha256=digest(continued/'audit/summary.json'),
            prefix_verification_sha256=digest(args.output/'prefix_checks/verification.json'))
        record()
    except BaseException as error:state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

"""Run fixed-budget method16, matched pure BC, native diagnostics and videos."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from rl_project.aux_bc_train import validate_config
from rl_project.bc_lr_train import read,digest,require

PREFLIGHT=ROOT/'doc/results/aux_bc/libero_preflight'
CONFIG=ROOT/'configs/native-5090/auxiliary-bc/formal.json'


def validate_preflight():
    hashes=read(PREFLIGHT/'archive_sha256.json')
    actual={str(p.relative_to(PREFLIGHT)) for p in PREFLIGHT.rglob('*') if p.is_file() and p.name!='archive_sha256.json'}
    require(set(hashes)==actual and all(digest(PREFLIGHT/p)==v for p,v in hashes.items()),'Incomplete or changed engineering archive')
    verify=read(PREFLIGHT/'verification.json');backup=read(PREFLIGHT/'backup_verified.json');summary=read(PREFLIGHT/'audit/summary.json')
    validate_config(summary['config'])
    require(verify['passed'] and verify['total_repeated_policy_episodes']==360 and verify['total_exact_pairs']==180
        and len(verify['continued_bc_models'])==3 and backup['verified_sha256']
        and backup['storage_scope']=='single_host' and not backup['independent_second_copy']
        and backup['new_initialization_updates']==0 and backup['engineering_ppo_transitions']==6144
        and backup['raw_videos']==21 and backup['demos']==7
        and backup['continued_bc_optimizer_steps']==backup['joint_optimizer_steps']
        and backup['auxiliary_bc_minibatches']==backup['joint_optimizer_steps']
        and backup['auxiliary_sample_exposures']==backup['joint_optimizer_steps']*256,
        'Missing replay, video or sample-matched pure BC gate')
    require(summary['config']['engineering_smoke'] and summary['config']['seeds']==[997,998,999]
        and summary['config']['steps']==2048 and all(r['auxiliary_bc']['verified'] for r in summary['seeds']),
        'Incomplete actual auxiliary-engineering accounting')
    comparison=read(PREFLIGHT/'comparison/summary.json')
    require(comparison['verified'] and comparison['engineering_only'] and len(comparison['paired_original_validation_states'])==30
        and set(comparison['conditions'])=={'bc_only','ppo_only','ppo_plus_bc','matched_bc_continuation'}
        and all(r['joint_optimizer_steps']==r['matched_pure_bc_optimizer_steps'] for r in comparison['costs']),
        'Incomplete four-condition engineering comparison')
    return digest(PREFLIGHT/'archive_sha256.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    cfg=read(CONFIG);validate_config(cfg);gate=validate_preflight()
    require(not cfg['engineering_smoke'] and cfg['seeds']==[701,702,703] and cfg['steps']==1003520
        and cfg['auxiliary_bc']['coefficient']==.1,'Unexpected formal method16 protocol')
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Commit all formal sources before launch')
    args.output=args.output.resolve();stage=args.output/'formal';continued=args.output/'continued_bc'
    status_path=args.output/'campaign_status.json'
    require(not status_path.exists() and not stage.exists() and not continued.exists(),'Refuse to overwrite/restart an existing campaign')
    args.output.mkdir(parents=True,exist_ok=True)
    commands=[
        [sys.executable,'scripts/run_kl_experiment.py','--config',str(CONFIG),'--output',str(stage)],
        [sys.executable,'scripts/run_aux_bc_controls.py','--stage',str(stage),'--output',str(continued)],
        [sys.executable,'scripts/compare_aux_bc.py','--stage',str(stage),'--continued',str(continued),'--output',str(stage/'comparison')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_sampled'),'--sampled'],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(continued),'--output',str(continued/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(continued),'--output',str(continued/'diagnosis_sampled'),'--sampled'],
        [sys.executable,'scripts/replay_ladder.py','--run',str(continued/'runs/seed701'),'--output',str(continued/'replay'),'--video'],
        [sys.executable,'scripts/replay_ladder.py','--run',str(continued/'runs/seed701'),'--output',str(continued/'replay_sampled'),'--video','--action-seed','20261119'],
        [sys.executable,'scripts/build_aux_bc_formal_demo.py','--stage',str(stage),'--continued',str(continued)],
        [sys.executable,'scripts/diagnose_bc_drift.py','--stage',str(stage),'--output',str(args.output/'formal_drift')],
    ]
    dependencies=[ROOT/p for p in ('scripts/run_aux_bc_campaign.py','scripts/run_kl_experiment.py','scripts/run_visual_pilots.py',
        'scripts/run_aux_bc_controls.py','scripts/continue_aux_bc_control.py','scripts/compare_aux_bc.py',
        'scripts/build_aux_bc_formal_demo.py','scripts/diagnose_bowl_policy.py','scripts/replay_ladder.py',
        'scripts/diagnose_bc_drift.py','scripts/audit_kl_pair.py','scripts/summarize_ladder.py','scripts/build_drawer_demo.py')]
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
            observed_feasible=summary['observed_feasible'],continued_bc_summary_sha256=digest(continued/'audit/summary.json'))
        record()
    except BaseException as error:state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

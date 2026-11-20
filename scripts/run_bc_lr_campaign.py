"""Run the frozen shared-BC learning-rate intervention and paired diagnostics."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from rl_project.bc_lr_train import validate_config
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    config_path=ROOT/'configs/native-5090/bc-learning-rate/formal.json';config=json.loads(config_path.read_text());validate_config(config)
    preflight=ROOT/'doc/results/bc_learning_rate/libero_preflight'
    verify=json.loads((preflight/'verification.json').read_text());backup=json.loads((preflight/'backup_verified.json').read_text())
    engineering=json.loads((preflight/'audit/summary.json').read_text());validate_config(engineering['config'])
    if (not verify['passed'] or verify['repeated_policy_episodes']!=240 or verify['exact_pairs']!=120
            or len(verify['models'])!=6 or not engineering['config']['engineering_smoke']
            or verify['stage_summary_sha256']!=sha(preflight/'audit/summary.json')
            or verify['source_sha256']!=sha(ROOT/'scripts/verify_bc_preflight.py')
            or verify['replay_bc_source_sha256']!=sha(ROOT/'scripts/replay_bc_initialization.py')
            or verify['diagnostic_source_sha256']!=sha(ROOT/'scripts/diagnose_bowl_policy.py')
            or not backup['verified_sha256'] or backup['storage_scope']!='single_host' or backup['independent_second_copy']
            or backup['raw_videos']!=15 or backup['demos']!=4):parser.error('Require complete real BC/PPO replay, probability, accounting and video gates')
    expected={(seed,kind) for seed in (997,998,999) for kind in ('bc','final')}
    if {(r['seed'],r['checkpoint']) for r in verify['models']}!=expected:parser.error('Missing engineering checkpoint')
    for item in verify['models']:
        row=next(r for r in engineering['seeds'] if r['seed']==item['seed']);accounting=row['bc_initialization']
        expected_hash=row['checkpoint_sha256']['final_model.zip'] if item['checkpoint']=='final' else accounting['bc_model_sha256']
        if (item['model_sha256']!=expected_hash or not math.isfinite(item['frozen_logprob_approx_kl_4_to_256']) or abs(item['frozen_logprob_approx_kl_4_to_256'])>=1e-4
                or not accounting['verified'] or accounting['supervised_gradient_steps']!=10000
                or accounting['demonstration_transitions']!=6369 or accounting['ppo_transitions']!=2048):parser.error('Engineering model or separated accounting mismatch')
    if (not backup.get('initialization_reused') or backup.get('new_supervised_updates')!=0
            or any(not r['bc_reuse']['verified'] or r['bc_reuse']['new_supervised_updates']!=0
                   or not r['bc_reuse']['initial_ppo_evaluation_matches_control'] for r in engineering['seeds'])):
        parser.error('Require byte-identical BC reuse with zero additional supervised fitting')
    if subprocess.check_output(['git','status','--porcelain']).strip():parser.error('Require clean frozen sources')
    status_path=args.output/'campaign_status.json';stage=args.output/'formal'
    if status_path.exists() or stage.exists():parser.error('Refuse to overwrite or restart an existing formal campaign')
    args.output.mkdir(parents=True,exist_ok=True);control=(ROOT/config['control_runs']).parent
    commands=[
        [sys.executable,'scripts/run_kl_experiment.py','--config',str(config_path),'--output',str(stage)],
        [sys.executable,'scripts/compare_kl_experiment.py','--control',str(control),'--treatment',str(stage),'--output',str(stage/'comparison')],
        [sys.executable,'scripts/compare_bc_lr.py','--stage',str(stage),'--output',str(stage/'lr_comparison')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_deterministic')],
        [sys.executable,'scripts/diagnose_bowl_policy.py','--stage',str(stage),'--output',str(stage/'diagnosis_sampled'),'--sampled'],
        [sys.executable,'scripts/build_bc_lr_demo.py','--stage',str(stage)],
    ]
    state=dict(phase='running',coordinator_pid=os.getpid(),started_at=time.time(),completed=[],
        new_supervised_updates=0,shared_bc_source_runs=config['bc_reuse']['source_runs'],
        config_sha256=sha(config_path),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        engineering_verification_sha256=sha(preflight/'verification.json'),runner_sha256=sha(Path(__file__)))
    def record():
        tmp=status_path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(status_path)
    record()
    try:
        for index,command in enumerate(commands):
            with (args.output/f'campaign_{index}.log').open('x') as log:
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,
                    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
                state.update(command_index=index,active_pid=child.pid,command=command);record();code=child.wait()
            if code:raise RuntimeError(f'Phase {index} failed with {code}; evidence retained')
            state['completed'].append(dict(command=command,exit_code=code));record()
        summary=json.loads((stage/'audit/summary.json').read_text())
        if summary['config']!=config or [r['seed'] for r in summary['seeds']]!=config['seeds']:raise ValueError('Unmatched formal results')
        state.update(phase='complete',active_pid=None,ended_at=time.time(),summary_sha256=sha(stage/'audit/summary.json'),
            observed_feasible=summary['observed_feasible'],stable_pass=summary['stable_pass'],
            bc_mean_success_rate=statistics.mean(r['bc_initialization']['bc_success_rate'] for r in summary['seeds']))
        record()
    except BaseException as error:state.update(phase='error',error=str(error));record();raise


if __name__=='__main__':main()

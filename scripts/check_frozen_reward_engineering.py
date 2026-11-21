"""Run shared-BC shaped-equivalence then sparse-reward engineering training.

This is a training-path check, not the complete formal launch gate.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import require, sha


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--shaped-stage',type=Path);args=ap.parse_args()
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Commit engineering sources first')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    dependencies=['src/rl_project/frozen_reward_train.py','scripts/run_frozen_reward_stage.py','scripts/audit_frozen_reward_stage.py',
        'scripts/check_frozen_reward_engineering.py','configs/native-5090/frozen-siglip-reward/shaped-smoke.json',
        'configs/native-5090/frozen-siglip-reward/sparse-smoke.json']
    state=dict(phase='starting',pid=os.getpid(),started_at=time.time(),completed=[],active_pid=None,
        source_sha256={p:sha(ROOT/p) for p in dependencies},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    def record():
        temp=out/'status.tmp';temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(out/'status.json')
    record()
    try:
        modes=('shaped','sparse')
        if args.shaped_stage:
            from audit_frozen_reward_stage import audit_run
            from rl_project.frozen_reward_train import validate_config
            from rl_project.frozen_bc_inputs import read,load_demonstrations
            import torch
            torch.set_num_threads(1)
            source=args.shaped_stage.resolve();proof=read(source/'audit/summary.json');cfg=proof['config']
            validate_config(cfg)
            require(proof['passed'] and proof['engineering_only'] and proof['shaped_equivalence_verified']
                and proof['source_sha256']==sha(ROOT/'scripts/audit_frozen_reward_stage.py'),'Invalid reused engineering proof')
            data=load_demonstrations(cfg['visual_input_contract'])
            rows=[audit_run(source/'runs'/f'seed{s}',cfg,s,data) for s in cfg['seeds']]
            require(rows==proof['seeds'],'Actual shaped models no longer match audit')
            state.update(reused_shaped_stage=str(source),reused_shaped_audit_sha256=sha(source/'audit/summary.json'),
                reused_shaped_transitions=6144)
            record();modes=('sparse',)
        for mode in modes:
            config=ROOT/f'configs/native-5090/frozen-siglip-reward/{mode}-smoke.json'
            stage=out/mode
            commands=[(mode+'_training',[sys.executable,'scripts/run_frozen_reward_stage.py','--config',str(config),'--output',str(stage)]),
                (mode+'_audit',[sys.executable,'scripts/audit_frozen_reward_stage.py','--config',str(config),'--stage',str(stage),'--output',str(stage/'audit')])]
            for phase,command in commands:
                for path,digest in state['source_sha256'].items():require(sha(ROOT/path)==digest,'Engineering source changed: '+path)
                state['phase']=phase
                with (out/(phase+'.log')).open('x') as log:
                    child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                    state['active_pid']=child.pid;state['active_start_ticks']=int((Path('/proc')/str(child.pid)/'stat').read_text().rsplit(')',1)[1].split()[19]);record()
                    code=child.wait()
                state['completed'].append(dict(phase=phase,command=command,exit_code=code));state['active_pid']=None;record()
                require(code==0,'Engineering phase failed: '+phase)
        state.update(phase='complete',ended_at=time.time(),engineering_ppo_transitions=12288,new_initialization_updates=0,
            new_engineering_ppo_transitions=6144 if args.shaped_stage else 12288,
            remaining=['Independent replay, matched controls and media checks','Complete formal launch gate'])
        record()
    except BaseException as error:
        state.update(phase='error',error=str(error),ended_at=time.time());record();raise


if __name__=='__main__':main()

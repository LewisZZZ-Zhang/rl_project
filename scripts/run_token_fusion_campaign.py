"""M31 fixed-budget initialization, VFE PPO and official50 video evaluations."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from rl_project.paths import ROOT
from run_capacity_campaign import write


def main():
    """Advance only after each engineering or experiment stage succeeds."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gate',type=Path,required=True)
    a=p.parse_args();out=a.output.resolve()
    gate=json.loads((a.gate/'gate.json').read_text());assert gate['passed'] and gate['ppo_batch_size']==256
    out.mkdir(parents=True,exist_ok=False)
    initial=out/'initial';runner=ROOT/'scripts/run_token_fusion_pilot.py'
    stages=[('bc_initialization',['fit','--output',str(initial)]),
            ('ppo_smoke',['train','--output',str(out/'engineering'),'--initial',str(initial),'--smoke']),
            ('bc_official50',['evaluate-initial','--output',str(out/'bc_evaluation'),'--initial',str(initial)]),
            ('ppo',['train','--output',str(out/'ppo'),'--initial',str(initial)]),
            ('final_official50',['evaluate-final','--output',str(out/'ppo')]),
            ('midpoint_videos',['evaluate-midpoint','--output',str(out/'ppo')])]
    state=dict(complete=False,started_at=time.time(),current_stage=None,completed_stages=[],error=None)
    try:
        for name,args in stages:
            state['current_stage']=name;write(out/'pipeline.json',state)
            with (out/(name+'.log')).open('xb') as log:
                subprocess.run([sys.executable,str(runner),*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
            state['completed_stages'].append(name)
        groups={}
        for name,path in [('bc',out/'bc_evaluation/evaluation_official50/summary.json'),
                          ('ppo',out/'ppo/evaluation_official50/summary.json')]:
            d=json.loads(path.read_text());assert d['complete'] and d['completed_episodes']==50
            groups[name]=dict(successes=d['successes'],episodes=50,success_rate=d['success_rate'],source=str(path.relative_to(ROOT)))
        result=dict(complete=True,method=31,control=30,seed=901,groups=groups,
                    ppo_improvement=groups['ppo']['success_rate']-groups['bc']['success_rate'],
                    scope='full patches plus attention is a combined architecture intervention; fresh matched-budget BC; official50 includes training states')
        write(out/'results.json',result)
        archive=ROOT/'doc/results/token_fusion';archive.mkdir(exist_ok=True)
        write(archive/'results.json',result)
        state.update(complete=True,current_stage='complete',finished_at=time.time())
    except BaseException as exc:
        state['error']=repr(exc)
        raise
    finally:write(out/'pipeline.json',state)


if __name__=='__main__':
    main()

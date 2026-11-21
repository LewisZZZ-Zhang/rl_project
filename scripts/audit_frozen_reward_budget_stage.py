"""Audit complete M20 learning, initialization reuse and exact M19 prefix."""
import argparse
import json
from pathlib import Path
import statistics
import time
import torch
from rl_project.frozen_bc_inputs import read,sha,require,load_demonstrations
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.frozen_reward_budget_audit import audit_prefix
from audit_frozen_reward_stage import audit_run


def main():
    """Require all planned runs, audit actual saved models, then verify each prefix."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True)
    ap.add_argument('--config',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.config);validate_config(cfg);status=read(a.stage/'status.json')
    require(status['phase']=='complete' and [r['seed'] for r in status['jobs']]==cfg['seeds']
        and all(r['exit_code']==0 for r in status['jobs']),'Require every successful planned seed')
    torch.set_num_threads(1);data=load_demonstrations(cfg['visual_input_contract']);rows=[];prefixes=[]
    for seed in cfg['seeds']:
        run=a.stage/'runs'/f'seed{seed}';rows.append(audit_run(run,cfg,seed,data));prefixes.append(audit_prefix(run,cfg,seed))
    a.output.mkdir(parents=True,exist_ok=False)
    result=dict(passed=True,engineering_only=cfg['engineering_smoke'],config=cfg,seeds=rows,prefixes=prefixes,
        mean_success_rate=statistics.mean(r['success_rate'] for r in rows),ppo_transitions=sum(r['ppo_steps'] for r in rows),
        new_bc_initialization_updates=0,exact_prefix_verified=True,repeated_prefix_transitions=len(rows)*cfg['budget_extension']['prefix_steps'],
        source_sha256=sha(Path(__file__)),reward_audit_source_sha256=sha(Path(__file__).with_name('audit_frozen_reward_stage.py')),
        verified_at=time.time(),limitations=['Training and exact-prefix audit only; independent boundary replay, matched BC, final replays and videos remain required.'])
    (a.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('config','seeds','prefixes')}))


if __name__=='__main__':main()

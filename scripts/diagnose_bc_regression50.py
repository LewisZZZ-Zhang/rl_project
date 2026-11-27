"""Fixed-checkpoint 50-episode diagnostics of sampling noise and state normalization."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.evaluation_protocol import require_official50
from reevaluate_base_official50 import RawSpace
from run_report_ppo import evaluate, make_encoder, sha, write


CASES = [
    ('bc_std1_stochastic','initial_model.zip','initial_normalization.pkl',None,False),
    ('bc_std01_stochastic','initial_model.zip','initial_normalization.pkl',0.1,False),
    ('bc_weights_ppo_norm','initial_model.zip','step50176/normalization.pkl',None,True),
    ('ppo_weights_bc_norm','step50176/model.zip','initial_normalization.pkl',None,True),
]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    source=json.loads((args.run/'protocol.json').read_text())
    result=json.loads((args.run/'result.json').read_text())
    audit=json.loads((args.run/'artifact_audit.json').read_text())
    if source['initialization']!='bc' or not result['complete'] or not audit['passed']:
        raise ValueError('Require an audited completed BC→PPO source experiment')
    references=[]
    for relative in ['initial_evaluation/summary.json','step50176/evaluation/summary.json']:
        data=json.loads((args.run/relative).read_text());require_official50(data)
        references.append(dict(summary=relative,successes=data['successes'],episodes=50,
                               sha256=sha(args.run/relative)))
    specification=dict(task=source['task'],source_run=str(args.run),source_protocol_sha256=sha(args.run/'protocol.json'),
                       references=references,seed=source['evaluation_seed'],horizon=source['horizon'],
                       episodes_per_case=50,initial_states=list(range(50)),cases=CASES,
                       scope='fixed-policy causal diagnostics; no PPO training, no reward/model-architecture changes')
    write(args.output/'protocol.json',specification)
    encoder=make_encoder('cuda')
    rows=[]
    try:
        for name,model_relative,norm_relative,std,deterministic in CASES:
            write(args.output/'status.json',dict(stage='evaluating',case=name,pid=os.getpid(),episodes=50))
            model_file,norm_file=args.run/model_relative,args.run/norm_relative
            model_hash,norm_hash=sha(model_file),sha(norm_file)
            model=PPO.load(model_file,device='cuda')
            original_std=model.policy.log_std.detach().exp().cpu().tolist()
            if std is not None:
                with torch.no_grad():
                    model.policy.log_std.fill_(np.log(std))
            norm=VecNormalize.load(norm_file,DummyVecEnv([RawSpace]));norm.training=False
            rms=norm.obs_rms['state'];before=(rms.count,rms.mean.copy(),rms.var.copy())
            try:
                outcome=evaluate(model,norm,encoder,source['task'],source['horizon'],args.output/name,
                                 list(range(50)),[30,31,32],source['evaluation_seed'],deterministic=deterministic,
                                 scope='official50 fixed-checkpoint diagnosis; not the normal baseline score')
                require_official50(outcome)
                assert rms.count==before[0] and np.array_equal(rms.mean,before[1]) and np.array_equal(rms.var,before[2])
                assert sha(model_file)==model_hash and sha(norm_file)==norm_hash
                rows.append(dict(case=name,model=model_relative,normalization=norm_relative,
                     model_sha256=model_hash,normalization_sha256=norm_hash,original_std=original_std,
                     std_override=std,deterministic=deterministic,successes=outcome['successes'],episodes=50,
                     summary=f'{name}/summary.json',source_files_unchanged=True,normalization_unchanged=True))
                write(args.output/'result.json',dict(complete=len(rows)==len(CASES),cases=rows,references=references))
            finally:
                norm.close();del model;torch.cuda.empty_cache()
        write(args.output/'status.json',dict(stage='complete',complete=True,pid=os.getpid()))
    except BaseException as exc:
        write(args.output/'error.json',dict(error=repr(exc),pid=os.getpid()))
        raise


if __name__=='__main__':
    main()

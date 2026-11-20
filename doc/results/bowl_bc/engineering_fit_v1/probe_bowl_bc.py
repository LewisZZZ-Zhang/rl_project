"""Train-only BC engineering: fit, save/reload and check unchanged PPO accounting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.bc_initialize import ObservationSpaceEnv,load_data,fit_actor,tensor_data
from rl_project.paths import ROOT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,choices=(997,998,999),required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if subprocess.check_output(['git','status','--porcelain']).strip():parser.error('Require a clean engineering start')
    data=ROOT/'outputs/bowl_demonstrations/frozen_teacher_v1'
    archive=ROOT/'doc/results/bowl_demonstrations/frozen_teacher_v1'
    if sha(data/'summary.json')!=sha(archive/'summary.json'):raise ValueError('Dataset differs from published evidence')
    verification=json.loads((archive/'verification.json').read_text())
    if not verification['passed'] or verification['independent_repeated_episodes']!=60:raise ValueError('Unverified dataset')
    config=json.loads((ROOT/'configs/native-5090/grasp-pose/formal.json').read_text())
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    protocol=dict(engineering_only=True,seed=args.seed,gradient_steps=1000,batch_size=256,learning_rate=.0003,
        loss='negative log likelihood of original seven-dimensional demonstration actions',
        log_std_bounds=[float(np.log(.1)),0.],gradient_norm_clip=.5,adam_eps=1e-5,
        training_state_ids=list(range(24)),development_state_ids=[24,25,26,27,29],
        excluded_failure_state_ids=[28],failure_data_retained=True,development_used_for_gradients=False,
        checkpoint_selection='fixed final supervised update; no early stopping',
        control_config_sha256=sha(ROOT/'configs/native-5090/grasp-pose/formal.json'),ppo_parameters=config['ppo_parameters'],
        dataset_summary_sha256=sha(data/'summary.json'),ppo_transitions=0,simulator_rollouts=0,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/rl_project/bc_initialize.py']},
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=False)
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    status=dict(phase='running',pid=os.getpid(),started_at=time.time())
    (args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    norm=VecNormalize(DummyVecEnv([ObservationSpaceEnv]),norm_reward=False,norm_obs_keys=['state'])
    try:
        model=PPO('MultiInputPolicy',norm,**dict(config['ppo_parameters'],seed=args.seed))
        if sum(p.numel() for p in model.policy.parameters())!=997711:raise ValueError('Changed architecture')
        training=load_data(data,protocol['training_state_ids']);dev=load_data(data,protocol['development_state_ids'])
        result,optimizer=fit_actor(model,norm,training,dev,steps=1000,seed=args.seed,log_path=args.output/'metrics.jsonl')
        model.save(args.output/'bc_model');norm.save(args.output/'bc_vecnormalize.pkl');torch.save(optimizer,args.output/'bc_optimizer.pt')
        observations,_=tensor_data({k:v[:4] for k,v in training.items()},norm,model.device)
        with torch.no_grad():
            before=model.policy.get_distribution(observations).distribution.mean.clone()
            log4=model.policy.get_distribution(observations).log_prob(before)
            log256=model.policy.get_distribution({k:v.repeat(64,*([1]*(v.ndim-1))) for k,v in observations.items()}).log_prob(before.repeat(64,1))[:4]
            difference=log256-log4;approx_kl=float((torch.exp(difference)-1-difference).mean())
        reloaded=PPO.load(args.output/'bc_model.zip',device='cuda')
        restored=VecNormalize.load(args.output/'bc_vecnormalize.pkl',DummyVecEnv([ObservationSpaceEnv]));restored.training=False
        try:
            after_obs,_=tensor_data({k:v[:4] for k,v in training.items()},restored,reloaded.device)
            with torch.no_grad():after=reloaded.policy.get_distribution(after_obs).distribution.mean
            if (not torch.equal(before,after) or abs(approx_kl)>=1e-4 or reloaded.num_timesteps!=0
                    or reloaded._n_updates!=0 or reloaded.policy.optimizer.state):raise ValueError('Reload/probability/accounting check failed')
        finally:restored.close()
        result.update(protocol=protocol,passed=True,reloaded_mean_actions_exact=True,frozen_logprob_approx_kl_4_to_256=approx_kl,
                      model_sha256=sha(args.output/'bc_model.zip'),normalization_sha256=sha(args.output/'bc_vecnormalize.pkl'),trainable_parameters=997711)
        (args.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
        status.update(phase='complete',ended_at=time.time());(args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
        print(json.dumps(result),flush=True)
    except BaseException as error:
        status.update(phase='error',error=str(error),ended_at=time.time());(args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n');raise
    finally:norm.close()


if __name__=='__main__':main()

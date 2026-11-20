"""Training-state-only BC action-noise sensitivity; no optimizer or PPO training."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.bc_initialize import tensor_hash
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from rl_project.paths import ROOT
from diagnose_bowl_policy import measure

CONDITIONS=[('deterministic',None),('sampled_scale1',1.),('sampled_scale03',.3),('sampled_scale01',.1)]
STATE_IDS=list(range(30))
SEEDS=[701,702,703]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
def require(value,reason):
    if not value:raise ValueError(reason)


def probe(seed,output):
    stage=ROOT/'outputs/bc_initialization/formal';summary=read(stage/'audit/summary.json');cfg=summary['config']
    require(seed in SEEDS and cfg['fingerprint']==fingerprint() and read(stage/'status.json')['phase']=='complete'
            and sha(stage/'audit/summary.json')==sha(ROOT/'doc/results/bc_initialization/final/audit/summary.json'),'Changed completed source group')
    require(not subprocess.check_output(['git','status','--porcelain']).strip(),'Commit engineering protocol before running')
    row=next(r for r in summary['seeds'] if r['seed']==seed);run=stage/'runs'/f'seed{seed}'
    files={name:sha(run/name) for name in ('bc_model.zip','bc_vecnormalize.pkl')}
    require(files['bc_model.zip']==row['bc_initialization']['bc_model_sha256']
            and files['bc_vecnormalize.pkl']==row['bc_initialization']['bc_normalization_sha256'],'Changed BC initializer')
    output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);start=time.time()
    manifest=dict(seed=seed,training_only=True,initial_state_ids=STATE_IDS,conditions=CONDITIONS,source_sha256=sha(Path(__file__)),
        source_summary_sha256=sha(stage/'audit/summary.json'),checkpoint_sha256=files,gradient_updates=0,ppo_training_transitions=0,
        reset_seed_base=10000,action_seed_base=20261120,project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),project_dirty=False,
        note='Same frozen BC mean network; only temporary log standard deviation changes. Training states 0-29, including BC-excluded state28; no validation/test states.')
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    raw=LadderEnv('place_bowl','train',250,True)
    env=VecNormalize.load(run/'bc_vecnormalize.pkl',DummyVecEnv([lambda:raw]));env.training=False;env.norm_reward=False
    model=PPO.load(run/'bc_model.zip',device='cuda')
    require(model.num_timesteps==model._n_updates==0 and round(env.obs_rms['state'].count)==6369,'Not the saved pre-PPO initializer')
    original_std=model.policy.log_std.detach().clone();original_hash=tensor_hash(model.policy.state_dict())
    network_hash=tensor_hash({k:v for k,v in model.policy.state_dict().items() if k!='log_std'})
    norm_count=float(env.obs_rms['state'].count);norm_mean=env.obs_rms['state'].mean.copy();norm_var=env.obs_rms['state'].var.copy()
    records=[];means={};initials={};first_predictions={}
    try:
        for name,scale in CONDITIONS:
            with torch.no_grad():model.policy.log_std.copy_(original_std if scale is None else original_std+math.log(scale))
            require(tensor_hash({k:v for k,v in model.policy.state_dict().items() if k!='log_std'})==network_hash,'Non-noise policy parameter changed')
            std=model.policy.log_std.detach().exp().cpu().tolist();folder=output/name;folder.mkdir()
            for state in STATE_IDS:
                env.seed(10000+state);env.set_options({'initial_state_id':state});obs=env.reset()
                torch.manual_seed(20261120+state)
                initial_z=float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2])
                initial=dict(raw._info(),**measure(raw,initial_z))
                digest=hashlib.sha256(b''.join(obs[k].tobytes() for k in sorted(obs))).hexdigest()
                prediction=model.predict(obs,deterministic=True)[0]
                if name=='deterministic':initials[state]=digest;first_predictions[state]=prediction.copy()
                else:require(digest==initials[state] and np.array_equal(prediction,first_predictions[state]),'Changed initial observation or deterministic mean')
                trajectory=[];total=0.
                for step in range(250):
                    action,_=model.predict(obs,deterministic=scale is None)
                    observation,reward,terminated,truncated,info=raw.step(action[0]);total+=reward
                    require(reward==float(info['is_success']) and terminated==bool(info['is_success']),'Changed native task reward')
                    trajectory.append(dict(step=step+1,action=action[0].tolist(),reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),**info,**measure(raw,initial_z)))
                    if terminated or truncated:break
                    obs=env.normalize_obs({k:v[None] for k,v in observation.items()})
                final=trajectory[-1]
                record=dict(seed=seed,condition=name,noise_scale=scale,action_std=std,initial_state_id=state,
                    initial_observation_sha256=digest,steps=len(trajectory),success=bool(final['is_success']),native_return=float(total),
                    ever_grasp_contact=any(r['grasp_contact'] for r in trajectory),max_bowl_lift=max(r['bowl_lift'] for r in trajectory),
                    final_goal_gap=final['goal_gap'],bc_fitting_state=state!=28)
                records.append(record)
                (folder/f'state{state}.json').write_text(json.dumps(dict(initial=initial,trajectory=trajectory,result=record),indent=2)+'\n')
            print(json.dumps(dict(seed=seed,condition=name,episodes=30,successes=sum(r['success'] for r in records if r['condition']==name),elapsed_seconds=time.time()-start)),flush=True)
        with torch.no_grad():model.policy.log_std.copy_(original_std)
        require(tensor_hash(model.policy.state_dict())==original_hash and model.num_timesteps==model._n_updates==0
                and float(env.obs_rms['state'].count)==norm_count and np.array_equal(env.obs_rms['state'].mean,norm_mean)
                and np.array_equal(env.obs_rms['state'].var,norm_var),'Diagnostic mutated persistent policy or normalization')
        require(all(sha(run/name)==digest for name,digest in files.items()),'Saved checkpoint changed')
        result=dict(manifest=manifest,episodes=records,environment_action_steps=sum(r['steps'] for r in records),
                    gradients=0,ppo_training_transitions=0,initial_mean_actions_unchanged=True,policy_restored=True,normalization_unchanged=True,
                    started_at=start,ended_at=time.time(),limitations=['Training initial states only, not a validation or generalization estimate.',
                    'One fixed action RNG per state, paired across noise scales; not a claim over all noise realizations.',
                    'Noise intervention changes sampled actions; this does not demonstrate subsequent PPO learning or identify other failure mechanisms.'])
        (output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    finally:
        with torch.no_grad():model.policy.log_std.copy_(original_std)
        env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.seed is not None:probe(args.seed,args.output);return
    args.output.mkdir(parents=True,exist_ok=False)
    state=dict(phase='running',pid=os.getpid(),started_at=time.time(),completed=[],active=[])
    def record():
        tmp=args.output/'status.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(args.output/'status.json')
    children=[];record()
    try:
        for seed in SEEDS:
            command=[__import__('sys').executable,str(Path(__file__)),'--seed',str(seed),'--output',str(args.output/f'seed{seed}')]
            log=(args.output/f'seed{seed}.log').open('x');child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl'))
            children.append((seed,child,log));state['active'].append(dict(seed=seed,pid=child.pid,command=command));record()
        failures=[]
        for seed,child,log in children:
            code=child.wait();log.close();state['completed'].append(dict(seed=seed,exit_code=code));record()
            if code:failures.append((seed,code))
        require(not failures,'Engineering probe failed: '+str(failures))
        state.update(phase='complete',active=[],ended_at=time.time());record()
    except BaseException as error:state.update(phase='error',error=str(error));record();raise


if __name__=='__main__':main()

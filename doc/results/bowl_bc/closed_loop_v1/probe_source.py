"""Closed-loop BC engineering on training states, with exact independent repeats."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.ladder_env import LadderEnv
from rl_project.paths import ROOT
from probe_bowl_grasp_geometry import record

STATES=[0,1,2,3,24,25,26,27,28,29]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def observation_hash(obs):
    h=hashlib.sha256()
    for key in sorted(obs):h.update(key.encode());h.update(np.asarray(obs[key]).tobytes())
    return h.hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    if subprocess.check_output(['git','status','--porcelain']).strip():parser.error('Require clean frozen engineering source')
    source=ROOT/'outputs/bowl_bc_engineering/v1'
    models={}
    for seed in (997,998,999):
        run=source/f'seed{seed}';verification=json.loads((run/'verification.json').read_text())
        if (not verification['passed'] or verification['gradient_steps']!=1000 or verification['ppo_transitions']!=0
                or verification['model_sha256']!=sha(run/'bc_model.zip')
                or verification['normalization_sha256']!=sha(run/'bc_vecnormalize.pkl')):
            raise ValueError('Require completed engineering BC checkpoints')
        models[str(seed)]=dict(model_sha256=verification['model_sha256'],normalization_sha256=verification['normalization_sha256'])
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    protocol=dict(engineering_only=True,initial_state_split='train',initial_state_ids=STATES,seeds=[997,998,999],
        repeats=2,modes=['deterministic','sampled'],sample_seed_base=20261120,reset_seed_rule='997 + state_id',
        data_fit_states=[0,1,2,3],data_development_states=[24,25,26,27,29],excluded_teacher_failure_states=[28],
        original_initialization=True,teacher_prefix_steps=0,ppo_transitions=0,policy_updates=0,
        models=models,source_sha256=sha(Path(__file__)),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        project_dirty=False,note='Engineering closed-loop replay on train-split states only; not formal validation success.')
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    status=dict(phase='running',pid=os.getpid(),started_at=time.time(),completed=[])
    def write_status():
        tmp=args.output/'status.tmp';tmp.write_text(json.dumps(status,indent=2)+'\n');tmp.replace(args.output/'status.json')
    write_status();episodes=[];hashes={}
    try:
        for seed in protocol['seeds']:
            run=source/f'seed{seed}'
            for mode in protocol['modes']:
                for repeat in range(2):
                    raw=LadderEnv('place_bowl','train',250,True,render_mode='rgb_array')
                    env=VecNormalize.load(run/'bc_vecnormalize.pkl',DummyVecEnv([lambda:raw]));env.training=False;env.norm_reward=False
                    model=PPO.load(run/'bc_model.zip',device='cuda')
                    norm_count=float(env.obs_rms['state'].count)
                    try:
                        for state in STATES:
                            env.seed(997+state);env.set_options({'initial_state_id':state});obs=env.reset()
                            if mode=='sampled':torch.manual_seed(protocol['sample_seed_base']+state)
                            initial_z=float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2])
                            initial=record(raw,initial_z);trace=[];name=f'seed{seed}_{mode}_state{state}_repeat{repeat}'
                            video=args.output/f'{name}.mp4'
                            writer=imageio.get_writer(video,fps=20) if seed==997 and repeat==0 and state in (0,24,28) else None
                            try:
                                if writer is not None:writer.append_data(raw.render())
                                for step in range(250):
                                    before=observation_hash(obs);action,_=model.predict(obs,deterministic=mode=='deterministic')
                                    new,reward,terminal,truncated,info=raw.step(action[0])
                                    if reward!=float(info['is_success']) or terminal!=bool(info['is_success']):raise ValueError('Native semantics changed')
                                    trace.append(dict(step=step+1,normalized_observation_sha256=before,action=action[0].tolist(),
                                        reward=float(reward),terminated=bool(terminal),truncated=bool(truncated),**record(raw,initial_z)))
                                    if writer is not None:writer.append_data(raw.render())
                                    if terminal or truncated:break
                                    obs=env.normalize_obs({k:v[None] for k,v in new.items()})
                            finally:
                                if writer is not None:writer.close()
                            payload=json.dumps(dict(initial=initial,trajectory=trace),indent=2)+'\n'
                            path=args.output/f'{name}_trajectory.json';path.write_text(payload)
                            if repeat and path.read_bytes()!=path.with_name(path.name.replace('repeat1','repeat0')).read_bytes():
                                raise ValueError('Independent closed-loop repeat differs')
                            row=dict(seed=seed,mode=mode,repeat=repeat,initial_state_id=state,steps=len(trace),
                                success=trace[-1]['is_success'],ever_grasp=any(r['grasp_contact'] for r in trace),
                                maximum_lift=max(r['bowl_lift'] for r in trace),final_goal_gap=trace[-1]['goal_gap'],
                                trajectory_sha256=sha(path),video=video.name if writer is not None else None)
                            hashes[path.name]=sha(path);episodes.append(row);status['completed'].append(row);write_status();print(json.dumps(row),flush=True)
                        if float(env.obs_rms['state'].count)!=norm_count:raise ValueError('Evaluation changed normalization')
                    finally:env.close()
        result=dict(protocol=protocol,all_repeats_exact=True,episodes=episodes,trajectory_sha256=hashes,
                    unique_policy_episodes=60,repeated_policy_episodes=120,ppo_transitions=0)
        (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
        status.update(phase='complete',ended_at=time.time(),summary_sha256=sha(args.output/'summary.json'));write_status()
        print(json.dumps({k:v for k,v in result.items() if k not in ('protocol','episodes','trajectory_sha256')}),flush=True)
    except BaseException as error:
        status.update(phase='error',error=str(error),ended_at=time.time());write_status();raise


if __name__=='__main__':main()

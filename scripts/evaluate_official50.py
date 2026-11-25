"""Fifty official initial states, native LIBERO success, immediate stop, 400 actions."""
import argparse,json,time
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,make_encoder,sha
from rl_project.official_success_env import OfficialSuccessEnv

def evaluate(run,midpoint=False):
    protocol=json.loads((run/'protocol.json').read_text())
    training=json.loads((run/'training.json').read_text())
    assert protocol['official_success'] and training['complete'] and not training['engineering_only']
    checkpoint=run/('step10240_preupdate.zip' if midpoint else 'final_model.zip')
    digest=sha(checkpoint)
    if not midpoint:assert digest==training['final_model_sha256']
    target=run/('midpoint_official' if midpoint else 'evaluation_official50')
    target.mkdir(exist_ok=False)
    ids=[30,31,32] if midpoint else list(range(50))
    torch.set_num_threads(2)
    encoder=make_encoder();env=OfficialSuccessEnv(split='evaluation')
    norm=VecNormalize.load(run/'fixed_raw_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    model=PPO.load(checkpoint,device='cuda');rows=[];started=time.time()
    def save(complete):
        result=dict(complete=complete,episodes=rows,successes=sum(x['success'] for x in rows),
            success_rate=sum(x['success'] for x in rows)/len(rows) if rows else None,
            planned_episodes=len(ids),completed_episodes=len(rows),seed=7,max_policy_steps=400,settling_steps=10,
            policy_action_steps=sum(x['steps'] for x in rows),gradient_updates=0,checkpoint_sha256=digest,
            checkpoint_selection='fixed midpoint for video only' if midpoint else 'fixed final',
            elapsed_seconds=time.time()-started,success_definition='Native LIBERO done returned by env.step; stop immediately',
            scope='One LIBERO-90 task, official states0-49 include training states; shared native224 RL vision, not a pi0 policy evaluation')
        temp=target/'summary.tmp';temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(target/'summary.json')
    def frame(obs,sid,step,success):
        canvas=Image.new('RGB',(448,256),'white');draw=ImageDraw.Draw(canvas)
        draw.text((6,6),f"{protocol['reward_kind']} PPO | state {sid} | step {step} | success {success}",fill='black')
        for i,key in enumerate(['agentview','wrist']):canvas.paste(Image.fromarray(obs[key].transpose(1,2,0)),(224*i,32))
        return np.asarray(canvas)
    try:
        for index,sid in enumerate(ids):
            obs,_=env.reset(seed=7 if index==0 else None,options={'initial_state_id':sid})
            actions=[];states=[obs['state'].copy()];simstates=[env.native.sim.get_state().flatten().copy()];successes=[False]
            video=target/f'state{sid}.mp4'
            with imageio.get_writer(video,fps=20) as writer:
                writer.append_data(frame(obs,sid,0,False))
                for step in range(1,401):
                    features=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                    action=model.predict(features,deterministic=True)[0][0]
                    obs,_,terminated,truncated,info=env.step(action)
                    assert terminated==info['is_success']==bool(env.control.check_success())
                    actions.append(action.copy());states.append(obs['state'].copy());simstates.append(env.native.sim.get_state().flatten().copy());successes.append(terminated)
                    writer.append_data(frame(obs,sid,step,terminated))
                    if terminated or truncated:break
            assert terminated or (truncated and step==400)
            assert not any(successes[:-1])
            trace=target/f'state{sid}.npz'
            np.savez_compressed(trace,actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(simstates),success=np.asarray(successes))
            with imageio.get_reader(video) as reader:frames=sum(1 for _ in reader)
            assert frames==step+1
            rows.append(dict(initial_state_id=sid,steps=step,success=bool(terminated),timeout=bool(truncated),
                first_success_step=step if terminated else None,frames=frames,video=video.name,video_sha256=sha(video),trace_sha256=sha(trace)))
            save(False);print(json.dumps(rows[-1]),flush=True)
        assert sha(checkpoint)==digest and len(rows)==len(ids)
        save(True)
    finally:env.close();norm.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--midpoint',action='store_true');a=p.parse_args()
    evaluate(a.run,a.midpoint)

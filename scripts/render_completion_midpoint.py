"""Predeclared visualization of the10,240-step pre-update policy; never used for selection."""
import argparse,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha,make_encoder
from rl_project.siglip_resolution import Native224LadderEnv

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    protocol=json.loads((a.run/'protocol.json').read_text());training=json.loads((a.run/'training.json').read_text())
    assert protocol.get('reward_kind','vfe') in ('vfe','handcrafted','learned_completion') and training['complete'] and not training['engineering_only']
    label={'handcrafted':'Handcrafted PPO','learned_completion':'Completion PPO','vfe':'VFE PPO'}[protocol.get('reward_kind','vfe')]
    metadata=json.loads((a.run/'step10240_metadata.json').read_text());assert metadata['step']==10240
    checkpoint=a.run/'step10240_preupdate.zip';digest=sha(checkpoint)
    output=a.run/'midpoint_visualization';output.mkdir(exist_ok=False);torch.set_num_threads(2)
    encoder=make_encoder();env=Native224LadderEnv('place_bowl','validation',250,True)
    norm=VecNormalize.load(a.run/'fixed_raw_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    model=PPO.load(checkpoint,device='cuda');rows=[]
    try:
        for sid in [30,31,32]:
            obs,_=env.reset(seed=10000+sid-30,options={'initial_state_id':sid});actions=[];states=[];native=[];success=[]
            video=output/f'state{sid}.mp4'
            with imageio.get_writer(video,fps=20) as writer:
                for step in range(251):
                    states.append(obs['state'].copy());native.append(env.native.sim.get_state().flatten().copy());success.append(bool(env.control.check_success()))
                    canvas=Image.new('RGB',(448,256),'white');draw=ImageDraw.Draw(canvas)
                    draw.text((5,5),f'{label} | 10240 pre-update | state{sid}',fill='black')
                    draw.text((5,18),f'Step{step} | success {success[-1]} | visualization only',fill='black')
                    for i,key in enumerate(['agentview','wrist']):canvas.paste(Image.fromarray(obs[key].transpose(1,2,0)),(224*i,32))
                    writer.append_data(np.asarray(canvas))
                    if step==250:break
                    encoded=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                    action=model.predict(encoded,deterministic=True)[0][0];actions.append(action.copy());env.control.step(action);obs=env._observation()
            trace=output/f'state{sid}.npz';np.savez_compressed(trace,actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(native),success=np.asarray(success))
            rows.append(dict(initial_state_id=sid,frames=251,ever_success=any(success),end_success=success[-1],video_sha256=sha(video),trace_sha256=sha(trace)))
    finally:env.close();norm.close()
    assert sha(checkpoint)==digest
    (output/'summary.json').write_text(json.dumps(dict(complete=True,checkpoint_sha256=digest,checkpoint_metadata=metadata,episodes=rows,
        action_steps=750,reset_settling_steps=15,gradient_updates=0,selection='Predeclared states30,31,32, no checkpoint or trajectory selection based on outcome',
        scope='Visualization only; fixed final20,480-step model remains the primary evaluation'),indent=2)+'\n')
    print(json.dumps(dict(complete=True,midpoint_visualization_episodes=3)),flush=True)

if __name__=='__main__':main()

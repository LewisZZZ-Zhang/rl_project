"""Collect training-side rollout endpoints for visual weak labels, without outcome queries."""
import argparse,json,hashlib
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image,ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha
from rl_project.learned_progress_env import FixedHorizonProgressEnv
from rl_project.shared_rl_vision import SharedRLVision

INITIAL=ROOT/'outputs/official_bc_shared_rl224_seed901'


def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    for name in ['public','private','cache']:(a.output/name).mkdir()
    torch.set_num_threads(2);horizon=8 if a.smoke else 250
    pairs=[(sid,repeat) for sid in ([0] if a.smoke else range(30)) for repeat in range(2)]
    order=np.random.default_rng(20261125).permutation(len(pairs))
    mapping=[dict(clip_id=f'C{int(order[i]):03d}',initial_state_id=sid,repeat=repeat,
        label_split='train' if sid<24 else 'validation',reset_seed=120000+sid,action_seed=2026112500+sid*2+repeat) for i,(sid,repeat) in enumerate(pairs)]
    baseline=json.loads((INITIAL/'training.json').read_text())
    assert sha(INITIAL/'bc_model.zip')==baseline['model_sha256']
    protocol=dict(engineering_only=a.smoke,task='put the black bowl in the top drawer of the cabinet',
        source_policy='Official45-demo BC, seed901, final10000 updates; stochastic action distribution unchanged',
        source_model_sha256=baseline['model_sha256'],norm_sha256=sha(INITIAL/'bc_vecnormalize.pkl'),
        episodes=len(pairs),horizon=horizon,action_steps=len(pairs)*horizon,reset_settling_steps=5*len(pairs),
        training_initial_states=list(range(24)),reward_label_validation_initial_states=list(range(24,30)),
        forbidden_initial_states=list(range(30,50)),oracle_labels_collected=False,policy_gradient_updates=0,
        vision='Same native224 upright two-camera RL path; endpoint frozen tokens cached',
        annotation='Terminal completion only, based on raw terminal images and optional last40-frame context; complete/incomplete/uncertain',
        label_source='Planned assistant visual weak labels, not human ground truth; no native success or VFE scores shown',
        uncertainty='Retain uncertain items without forcing binary labels or inferring from time',
        split='Grouped by initial state; all labels frozen before looking at oracle audit on validation24..29',
        caveat='These training-side states and the BC policy are not new to prior research; this is a new annotation dataset, not a pristine final benchmark',
        source_sha256=sha(__file__),environment_sha256=sha(ROOT/'src/rl_project/learned_progress_env.py'),started_at=time.time())
    write(a.output/'protocol.json',protocol);write(a.output/'private/mapping.json',mapping)
    norm=VecNormalize.load(INITIAL/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    model=PPO.load(INITIAL/'bc_model.zip',device='cuda');model.policy.set_training_mode(False);model.policy.requires_grad_(False)
    vision=SharedRLVision();env=FixedHorizonProgressEnv(horizon=horizon);public=[];records=[]
    try:
      for index,item in enumerate(mapping):
        name=item['clip_id'];obs,_=env.reset(seed=item['reset_seed'],options={'initial_state_id':item['initial_state_id']})
        torch.manual_seed(item['action_seed']);torch.cuda.manual_seed_all(item['action_seed'])
        actions=[];states=[];native=[];shots={}
        selected=sorted(set([max(0,horizon-40),max(0,horizon-20),horizon])) if not a.smoke else [0,4,8]
        video=a.output/'public'/(name+'.mp4')
        with imageio.get_writer(video,fps=20) as writer:
          for step in range(horizon+1):
            state=obs['state'].copy();states.append(state);native.append(env.native.sim.get_state().flatten().copy())
            images=np.stack([obs['agentview'],obs['wrist']]);display=np.concatenate([image.transpose(1,2,0) for image in images],axis=1)
            writer.append_data(display)
            if step in selected:shots[step]=images.copy()
            if step==horizon:
                tokens,pooled=vision.encode_images(images)
                cache=a.output/'cache'/(name+'.pt');torch.save(dict(tokens=tokens,state=torch.from_numpy(state),pooled=torch.from_numpy(pooled)),cache)
                Image.fromarray(display).save(a.output/'public'/(name+'_endpoint.png'))
                break
            encoded=vision.encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
            action=model.predict(encoded,deterministic=False)[0][0];actions.append(action.copy())
            obs,reward,terminated,truncated,info=env.step(action)
            assert reward==0 and terminated==(step+1==horizon) and not truncated and info=={}
        trace=a.output/'private'/(name+'.npz')
        np.savez_compressed(trace,actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(native))
        canvas=Image.new('RGB',(224*len(selected),480),'white');draw=ImageDraw.Draw(canvas)
        draw.text((6,5),name+' | agent view (top), wrist (bottom) | final column is endpoint',fill='black')
        for col,step in enumerate(selected):
            for camera in range(2):canvas.paste(Image.fromarray(shots[step][camera].transpose(1,2,0)),(224*col,32+224*camera))
        context=a.output/'public'/(name+'_context.png');canvas.save(context)
        public.append(dict(clip_id=name,endpoint=name+'_endpoint.png',context=name+'_context.png',video=video.name,
            endpoint_sha256=sha(a.output/'public'/(name+'_endpoint.png')),context_sha256=sha(context),video_sha256=sha(video)))
        records.append(dict(clip_id=name,trace_sha256=sha(trace),cache_sha256=sha(cache),frames=horizon+1))
        write(a.output/'public/items.json',sorted(public,key=lambda r:r['clip_id']))
        write(a.output/'private/records.json',records)
        if (index+1)%10==0 or a.smoke:print(json.dumps(dict(collected=index+1,total=len(mapping),outcome_queries=0)),flush=True)
    finally:env.close();norm.close()
    assert sha(INITIAL/'bc_model.zip')==baseline['model_sha256']
    # Contact sheets reveal only shuffled clip IDs and original terminal camera views.
    public=sorted(public,key=lambda r:r['clip_id'])
    sheets=[]
    for first in range(0,len(public),6):
        batch=public[first:first+6];canvas=Image.new('RGB',(896,252*3),'white');draw=ImageDraw.Draw(canvas)
        for j,item in enumerate(batch):
            x=(j%2)*448;y=(j//2)*252;draw.text((x+6,y+6),item['clip_id'],fill='black')
            with Image.open(a.output/'public'/item['endpoint']) as image:canvas.paste(image,(x,y+28))
        name=f'endpoints_{first//6:02d}.png';canvas.save(a.output/'public'/name);sheets.append(name)
    write(a.output/'summary.json',dict(complete=True,engineering_only=a.smoke,episodes=len(public),
        oracle_labels_collected=False,policy_gradient_updates=0,action_steps=len(pairs)*horizon,
        protocol_sha256=sha(a.output/'protocol.json'),public_items_sha256=sha(a.output/'public/items.json'),
        private_mapping_sha256=sha(a.output/'private/mapping.json'),private_records_sha256=sha(a.output/'private/records.json'),
        contact_sheets=sheets,finished_at=time.time()))
    print(json.dumps(dict(complete=True,episodes=len(public),oracle_labels_collected=False)),flush=True)


if __name__=='__main__':main()

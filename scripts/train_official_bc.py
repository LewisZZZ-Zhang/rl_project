"""Official-demo BC initializer for subsequent learned-progress PPO pilots."""
import argparse
import json
from pathlib import Path
import subprocess
import time

import h5py
import numpy as np
import torch
from stable_baselines3 import PPO
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import space_pipeline,learner_parameters,sha,make_encoder
from rl_project.bc_initialize import fit_actor,tensor_data

CACHE=ROOT/'outputs/vfe_shared_rl224_v1'
TEST={'demo_6','demo_9','demo_26','demo_45','demo_47'}


def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def load_data(test=False):
    summary=json.loads((CACHE/'summary.json').read_text())
    assert summary['complete'] and summary['frames']==6208 and len(summary['episodes'])==50
    assert sha(CACHE/'demonstrations.hdf5')==summary['hdf5_sha256']
    values={k:[] for k in ['state','agentview','wrist','actions']};ids=[]
    with h5py.File(CACHE/'demonstrations.hdf5') as source:
      for row in summary['episodes']:
        name=row['demo']
        if (name in TEST)!=test:continue
        path=CACHE/(name+'.pt');assert sha(path)==row['cache_sha256']
        data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
        group=source['data'][name];n=row['frames']
        assert torch.equal(data['frame_indices'],torch.arange(n))
        state=data['state'].numpy().copy()
        assert np.array_equal(state,np.concatenate([group['obs/ee_states'][:],group['obs/gripper_states'][:]],axis=1))
        values['state'].append(state)
        values['agentview'].append(data['pooled'][:,0].numpy().copy())
        values['wrist'].append(data['pooled'][:,1].numpy().copy())
        values['actions'].append(group['actions'][:].astype(np.float32));ids.append(name)
    arrays={k:np.concatenate(v) for k,v in values.items()}
    assert len(ids)==(5 if test else 45) and len(arrays['state'])==(624 if test else 5584)
    assert arrays['state'].shape[1:]==(8,) and arrays['actions'].shape[1:]==(7,)
    assert all(np.isfinite(v).all() for v in arrays.values())
    assert np.abs(arrays['actions']).max()<=1.000001
    return arrays,ids


def fit(out,smoke):
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    data,ids=load_data()
    params=learner_parameters(901)
    protocol=dict(seed=901,engineering_only=smoke,gradient_steps=2 if smoke else 10000,batch_size=256,
        learning_rate=3e-4,adam_eps=1e-5,loss='Gaussian action negative log likelihood',
        train_demo_ids=ids,test_demo_ids=sorted(TEST),training_frames=5584,
        source='Official LIBERO human demonstration actions, paired with re-observed stored simulator states',
        visual_encoder='Frozen historical RL SigLIP-base16-224; cached 2x2 pooled features',
        observation='8D robot state, two 3072D visual vectors; actor projects each view to128',
        initialization='Fresh PPO actor and critic; no rule-teacher or historical PPO warmstart',
        sampling='256 training frames with replacement per update, fixed seed; no test-driven selection',
        normalization='Fit state RMS only on 5584 training frames; freeze for evaluation',
        evaluation='After final fixed update only; 5 held-out demos, then validation initial states30..39, fixed250 actions',
        checkpoint_selection='fixed-budget final',ppo_transitions=0,
        cache_summary_sha256=sha(CACHE/'summary.json'),script_sha256=sha(__file__),
        bc_helper_sha256=sha(ROOT/'src/rl_project/bc_initialize.py'),
        project_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip())
    write(out/'protocol.json',protocol)
    norm,env=space_pipeline(None,envs=1)
    model=PPO('MultiInputPolicy',env,**params,verbose=0)
    started=time.time()
    result,optimizer=fit_actor(model,norm,data,None,steps=protocol['gradient_steps'],seed=901,log_path=out/'bc_metrics.jsonl')
    result['training_seconds']=time.time()-started
    model.save(out/'bc_model.zip');norm.save(out/'bc_vecnormalize.pkl');torch.save(optimizer,out/'bc_optimizer.pt')
    assert model.num_timesteps==0 and model._n_updates==0
    if not smoke:
        heldout,heldout_ids=load_data(test=True)
        observations,actions=tensor_data(heldout,norm,model.device)
        mse=nll=0.
        with torch.inference_mode():
          for first in range(0,len(actions),256):
            batch={k:v[first:first+256] for k,v in observations.items()};target=actions[first:first+256]
            distribution=model.policy.get_distribution(batch)
            mse+=float((distribution.distribution.mean-target).square().sum())
            nll+=float(-distribution.log_prob(target).sum())
        result['heldout']=dict(demo_ids=heldout_ids,frames=len(actions),action_mse=mse/(len(actions)*7),nll=nll/len(actions),
            caveat='Same historical held-out demonstrations; action fit is not task success')
    result.update(complete=True,engineering_only=smoke,model_sha256=sha(out/'bc_model.zip'),
        norm_sha256=sha(out/'bc_vecnormalize.pkl'),peak_gpu_bytes=torch.cuda.max_memory_allocated())
    write(out/'training.json',result);env.close();print(json.dumps(result),flush=True)


def evaluate(out):
    import av
    from PIL import Image,ImageDraw
    from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
    from rl_project.siglip_resolution import Native224LadderEnv
    protocol=json.loads((out/'protocol.json').read_text());training=json.loads((out/'training.json').read_text())
    assert training['complete'] and not protocol['engineering_only']
    assert sha(out/'bc_model.zip')==training['model_sha256']
    target=out/'evaluation';target.mkdir(exist_ok=False);torch.set_num_threads(2)
    encoder=make_encoder();raw=Native224LadderEnv('place_bowl','validation',250,True)
    norm=VecNormalize.load(out/'bc_vecnormalize.pkl',DummyVecEnv([lambda:raw]));norm.training=False;norm.norm_reward=False
    model=PPO.load(out/'bc_model.zip',device='cuda');rows=[]
    try:
      for sid in range(30,40):
        obs,_=raw.reset(seed=10000+sid-30,options={'initial_state_id':sid});actions=[];states=[];success=[];simstates=[]
        with av.open(str(target/f'state{sid}.mp4'),'w') as container:
            stream=container.add_stream('libx264',rate=20);stream.width=448;stream.height=256;stream.pix_fmt='yuv420p'
            for step in range(251):
                states.append(obs['state'].copy());simstates.append(raw.native.sim.get_state().flatten().copy())
                success.append(bool(raw.control.check_success()))
                canvas=Image.new('RGB',(448,256),'white');draw=ImageDraw.Draw(canvas)
                draw.text((6,6),f'Official-demo BC | state {sid} | step {step} | success {success[-1]}',fill='black')
                for i,key in enumerate(['agentview','wrist']):canvas.paste(Image.fromarray(obs[key].transpose(1,2,0)),(224*i,32))
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(canvas),format='rgb24')):container.mux(packet)
                if step==250:break
                features=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                action=model.predict(features,deterministic=True)[0][0];actions.append(action.copy())
                # The native reward/done is discarded. Success does not stop a rollout.
                raw.control.step(action);obs=raw._observation()
            for packet in stream.encode():container.mux(packet)
        np.savez_compressed(target/f'state{sid}.npz',actions=np.stack(actions),state=np.stack(states),
            simulator_states=np.stack(simstates),success=np.asarray(success))
        row=dict(initial_state_id=sid,steps=250,ever_success=any(success),end_success=success[-1],
            first_success=next((i for i,x in enumerate(success) if x),None))
        rows.append(row);print(json.dumps(row),flush=True)
    finally:norm.close()
    assert sha(out/'bc_model.zip')==training['model_sha256']
    write(target/'summary.json',dict(complete=True,episodes=rows,success_rate=sum(x['ever_success'] for x in rows)/len(rows),
        evaluation_only_action_steps=2500,ppo_training_transitions=0,gradient_updates=0,
        endpoint_success_rate=sum(x['end_success'] for x in rows)/len(rows),scope='Historical validation initial states30..39; fixed final model, not untouched final test'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['fit','evaluate']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.stage=='fit':fit(args.output,args.smoke)
    else:evaluate(args.output)

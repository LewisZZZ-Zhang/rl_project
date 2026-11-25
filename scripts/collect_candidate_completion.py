"""Collect fresh candidate-policy observations for visual completion labels, without scores/outcomes."""
import argparse,json,time
from pathlib import Path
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

POLICY=ROOT/'outputs/learned_completion_ppo_reference_kl_seed901_v1'
RESET_SEED=130000
ACTION_SEED=2026112700
SAMPLING_SEED=2026112701
SHUFFLE_SEED=2026112702

def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--smoke',action='store_true');a=parser.parse_args()
    a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=False)
    for name in ['public','private','cache','videos']:(a.output/name).mkdir()
    torch.set_num_threads(2);horizon=8 if a.smoke else 250
    pairs=[(sid,rep) for sid in ([0] if a.smoke else range(30)) for rep in range(2)]
    rng=np.random.default_rng(SAMPLING_SEED);order=np.random.default_rng(SHUFFLE_SEED).permutation(len(pairs)*3)
    episode_order=np.random.default_rng(SHUFFLE_SEED+1).permutation(len(pairs))
    episodes=[];mapping=[]
    for index,(sid,rep) in enumerate(pairs):
        episode=dict(episode_id=f'E{int(episode_order[index]):03d}',initial_state_id=sid,repeat=rep,
            label_split='train' if sid<24 else 'validation',reset_seed=RESET_SEED+sid,action_seed=ACTION_SEED+2*sid+rep)
        episodes.append(episode)
        frames=[2,6,8] if a.smoke else [int(rng.integers(1,125)),int(rng.integers(125,250)),250]
        for offset,frame in enumerate(frames):mapping.append(dict(**episode,clip_id=f'N{int(order[3*index+offset]):03d}',frame=frame,
            cohort='endpoint' if frame==horizon else 'intermediate'))
    result=json.loads((POLICY/'training.json').read_text());policy_protocol=json.loads((POLICY/'protocol.json').read_text())
    assert result['complete'] and not result['engineering_only'] and result['transitions']==20480
    assert policy_protocol['bc_reference_kl_coefficient']==.1
    model_path=POLICY/'final_model.zip';norm_path=POLICY/'fixed_raw_vecnormalize.pkl'
    assert sha(model_path)==result['final_model_sha256'];norm_digest=sha(norm_path)
    write(a.output/'protocol.json',dict(engineering_only=a.smoke,source_policy=str(POLICY.relative_to(ROOT)),
        source_model_sha256=result['final_model_sha256'],norm_sha256=norm_digest,source_sha256=sha(__file__),
        task='put the black bowl in the top drawer of the cabinet',horizon=horizon,episodes=len(episodes),observations=len(mapping),
        action_steps=len(episodes)*horizon,reset_settling_steps=5*len(episodes),
        reset_seed_base=RESET_SEED,action_seed_base=ACTION_SEED,sampling_seed=SAMPLING_SEED,blind_id_seed=SHUFFLE_SEED,
        sampling='Per episode: one uniform frame1..124, one125..249, endpoint250; time used only for sampling, not a target',
        training_initial_states=list(range(24)),reward_validation_initial_states=list(range(24,30)),forbidden_initial_states=list(range(30,50)),
        vision='Exact native224 upright two-camera frozen RL SigLIP, fixed8 padded inference batch; tokens and pooled features cached',
        annotation='Shuffled current images and past40/past20/current visual context; label current completion only: complete/incomplete/uncertain',
        public_fields='Random sample ID, image/context filenames and hashes only; no episode ID/frame/state/split/score/outcome',
        videos='Unannotated dual-camera videos stored separately; not included in annotation package before label freeze',
        scores_computed=False,native_success_queried=False,gradient_updates=0,
        split='Group by initial state0..23 train/24..29 validation; freeze visual labels before opening mapping or validation native audit',
        caveat='Assistant weak labels, not human GT; same task/states and source policy studied earlier; new seeds do not make a pristine benchmark',
        started_at=time.time()))
    write(a.output/'private/mapping.json',mapping);write(a.output/'private/episodes.json',episodes)
    norm=VecNormalize.load(norm_path,DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    rms=(norm.obs_rms['state'].mean.copy(),norm.obs_rms['state'].var.copy(),norm.obs_rms['state'].count)
    model=PPO.load(model_path,device='cuda');model.policy.set_training_mode(False);model.policy.requires_grad_(False)
    initial_parameters={k:v.detach().cpu().clone() for k,v in model.policy.state_dict().items()}
    vision=SharedRLVision();env=FixedHorizonProgressEnv(horizon=horizon)
    public=[];records=[];episode_records=[];visual_checks=0
    try:
        for index,episode in enumerate(episodes):
            selected=[r for r in mapping if r['episode_id']==episode['episode_id']]
            needed={s for r in selected for s in [max(0,r['frame']-40),max(0,r['frame']-20),r['frame']]}
            snapshots={};actions=[];states=[];simulators=[];caches={}
            obs,_=env.reset(seed=episode['reset_seed'],options={'initial_state_id':episode['initial_state_id']})
            torch.manual_seed(episode['action_seed']);torch.cuda.manual_seed_all(episode['action_seed'])
            video=a.output/'videos'/(episode['episode_id']+'.mp4')
            with imageio.get_writer(video,fps=20) as writer:
                for step in range(horizon+1):
                    state=obs['state'].copy();states.append(state);simulators.append(env.native.sim.get_state().flatten().copy())
                    images=np.stack([obs['agentview'],obs['wrist']]);display=np.concatenate([image.transpose(1,2,0) for image in images],axis=1)
                    writer.append_data(display)
                    if step in needed:snapshots[step]=images.copy()
                    # Standard actor encoding stays exactly the established RL path.
                    encoded=vision.encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                    for row in selected:
                        if row['frame']!=step:continue
                        tokens,pooled=vision.encode_images(images)
                        assert np.array_equal(pooled,np.stack([encoded['agentview'][0],encoded['wrist'][0]]))
                        visual_checks+=1;path=a.output/'cache'/(row['clip_id']+'.pt')
                        torch.save(dict(tokens=tokens,pooled=torch.from_numpy(pooled),state=torch.from_numpy(state)),path)
                        caches[row['clip_id']]=sha(path)
                    if step==horizon:break
                    action=model.predict(encoded,deterministic=False)[0][0];actions.append(action.copy())
                    obs,reward,done,truncated,info=env.step(action)
                    assert reward==0 and done==(step+1==horizon) and not truncated and info=={}
            trace=a.output/'private'/(episode['episode_id']+'.npz')
            np.savez_compressed(trace,actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(simulators))
            trace_digest=sha(trace)
            episode_records.append(dict(episode_id=episode['episode_id'],trace_sha256=trace_digest,video=video.relative_to(ROOT).as_posix(),video_sha256=sha(video),frames=horizon+1))
            for row in selected:
                name=row['clip_id'];frame=row['frame'];images=snapshots[frame]
                observation=a.output/'public'/(name+'_observation.png')
                Image.fromarray(np.concatenate([image.transpose(1,2,0) for image in images],axis=1)).save(observation)
                context=a.output/'public'/(name+'_context.png');canvas=Image.new('RGB',(672,480),'white');draw=ImageDraw.Draw(canvas)
                draw.text((6,5),name+' | agent view (top), wrist (bottom) | label final column only',fill='black')
                for col,t in enumerate([max(0,frame-40),max(0,frame-20),frame]):
                    for camera in range(2):canvas.paste(Image.fromarray(snapshots[t][camera].transpose(1,2,0)),(224*col,32+224*camera))
                canvas.save(context)
                public.append(dict(clip_id=name,observation=observation.name,context=context.name,observation_sha256=sha(observation),context_sha256=sha(context)))
                records.append(dict(clip_id=name,cache_sha256=caches[name],source_trace_sha256=trace_digest,pooled_actor_features_bitwise_equal=True))
            write(a.output/'public/items.json',sorted(public,key=lambda r:r['clip_id']))
            write(a.output/'private/records.json',records);write(a.output/'private/episode_records.json',episode_records)
            if (index+1)%10==0 or a.smoke:print(json.dumps(dict(collected_episodes=index+1,observations=len(public),outcome_queries=0,scores_computed=False)),flush=True)
    finally:env.close();norm.close()
    assert sha(model_path)==result['final_model_sha256'] and sha(norm_path)==norm_digest
    assert all(torch.equal(v.detach().cpu(),initial_parameters[k]) for k,v in model.policy.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in model.policy.parameters())
    assert np.array_equal(norm.obs_rms['state'].mean,rms[0]) and np.array_equal(norm.obs_rms['state'].var,rms[1]) and norm.obs_rms['state'].count==rms[2]
    assert visual_checks==len(mapping)==len(public)
    public=sorted(public,key=lambda r:r['clip_id']);sheets=[]
    for first in range(0,len(public),6):
        canvas=Image.new('RGB',(896,756),'white');draw=ImageDraw.Draw(canvas)
        for j,item in enumerate(public[first:first+6]):
            x=(j%2)*448;y=(j//2)*252;draw.text((x+6,y+6),item['clip_id'],fill='black')
            with Image.open(a.output/'public'/item['observation']) as image:canvas.paste(image,(x,y+28))
        name=f'observations_{first//6:02d}.png';canvas.save(a.output/'public'/name);sheets.append(name)
    write(a.output/'summary.json',dict(complete=True,engineering_only=a.smoke,episodes=len(episodes),frames=len(public),
        scores_computed=False,oracle_labels_collected=False,gradient_updates=0,policy_unchanged=True,normalization_unchanged=True,
        actor_cache_bitwise_checks=visual_checks,action_steps=len(episodes)*horizon,contact_sheets=sheets,
        protocol_sha256=sha(a.output/'protocol.json'),public_items_sha256=sha(a.output/'public/items.json'),
        private_mapping_sha256=sha(a.output/'private/mapping.json'),private_records_sha256=sha(a.output/'private/records.json'),
        episode_records_sha256=sha(a.output/'private/episode_records.json'),finished_at=time.time()))
    print(json.dumps(dict(complete=True,episodes=len(episodes),observations=len(public),scores_computed=False,oracle_labels_collected=False)),flush=True)

if __name__=='__main__':main()

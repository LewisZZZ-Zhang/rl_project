"""Verify short collection by resampling without caches or video and comparing every action/state."""
import argparse,json
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha,make_encoder
from rl_project.learned_progress_env import FixedHorizonProgressEnv

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);a=p.parse_args()
    root=a.data.resolve();summary=json.loads((root/'summary.json').read_text());protocol=json.loads((root/'protocol.json').read_text())
    assert summary['complete'] and summary['engineering_only'] and protocol['horizon']==8
    torch.set_num_threads(2);source=ROOT/protocol['source_policy'];model=PPO.load(source/'final_model.zip',device='cuda')
    model.policy.set_training_mode(False);norm=VecNormalize.load(source/'fixed_raw_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]));norm.training=False;norm.norm_reward=False
    encoder=make_encoder();env=FixedHorizonProgressEnv(horizon=8)
    mapping=json.loads((root/'private/mapping.json').read_text());episodes=json.loads((root/'private/episodes.json').read_text())
    public=json.loads((root/'public/items.json').read_text());assert len(public)==6
    allowed={'clip_id','observation','context','observation_sha256','context_sha256'}
    for item in public:
        assert set(item)==allowed
        for k in ['observation','context']:assert sha(root/'public'/item[k])==item[k+'_sha256']
    cached_states={r['clip_id']:torch.load(root/'cache'/(r['clip_id']+'.pt'),weights_only=True)['state'].numpy() for r in mapping}
    decoded=0
    try:
        for episode in episodes:
            with np.load(root/'private'/(episode['episode_id']+'.npz')) as z:actions=z['actions'];states=z['state'];sim=z['simulator_states']
            obs,_=env.reset(seed=episode['reset_seed'],options={'initial_state_id':episode['initial_state_id']})
            torch.manual_seed(episode['action_seed']);torch.cuda.manual_seed_all(episode['action_seed'])
            selected=[r for r in mapping if r['episode_id']==episode['episode_id']]
            for step in range(9):
                assert np.array_equal(obs['state'],states[step]) and np.array_equal(env.native.sim.get_state().flatten(),sim[step])
                for row in selected:
                    if row['frame']!=step:continue
                    assert np.array_equal(obs['state'],cached_states[row['clip_id']])
                    image=np.concatenate([obs[k].transpose(1,2,0) for k in ['agentview','wrist']],axis=1)
                    assert np.array_equal(image,np.asarray(Image.open(root/'public'/(row['clip_id']+'_observation.png'))))
                if step==8:break
                features=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
                action=model.predict(features,deterministic=False)[0][0]
                assert np.array_equal(action,actions[step]),(episode['episode_id'],step)
                obs,reward,done,truncated,info=env.step(action);assert reward==0 and done==(step==7) and not truncated and info=={}
            reader=imageio.get_reader(root/'videos'/(episode['episode_id']+'.mp4'));count=sum(1 for _ in reader);reader.close();assert count==9;decoded+=1
    finally:env.close();norm.close()
    assert sha(source/'final_model.zip')==protocol['source_model_sha256']
    result=dict(passed=True,engineering_only=True,source_sha256=sha(__file__),resampled_episodes=len(episodes),
        sampled_actions_states_simulator_bitwise_equal=True,cached_raw_state_and_target_image_bitwise_equal=True,
        public_schema_whitelist_passed=True,fully_decoded_videos=decoded,scores_computed=False,native_outcome_queries=0)
    (root/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()

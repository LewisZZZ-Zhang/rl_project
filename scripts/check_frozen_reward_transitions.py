"""Verify reward deletion on complete successful and timed-out training trajectories."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import read,sha,require
from rl_project.frozen_reward_train import RewardAblation
from rl_project.siglip_resolution import Native224LadderEnv


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    data_root=ROOT/'outputs/bowl_demonstrations/native224_v1';summary=read(data_root/'summary.json')
    require(sha(data_root/'summary.json')=='67d04876651fd16ced85dc55c5febdda21ec0b36bf58227355fbd70381b06dd5','Changed native dataset')
    rows=[];steps=0
    for sid in (0,28):
        source=next(r for r in summary['episodes'] if r['initial_state_id']==sid);file=data_root/source['file']
        require(sha(file)==source['file_sha256'],'Changed teacher file')
        with np.load(file,allow_pickle=False) as z:
            for mode in ('shaped','sparse'):
                env=RewardAblation(Native224LadderEnv('place_bowl','train',250,True),mode)
                trajectory=[]
                try:
                    obs,info=env.reset(seed=997+sid,options={'initial_state_id':sid});initial_phi=env.previous
                    require(set(obs)=={'state','agentview','wrist'},'Changed policy observation keys')
                    for key in obs:require(np.array_equal(obs[key],z[key][0]),'Initial image/state differs')
                    total=0.;discounted_shaping=0.
                    for index,action in enumerate(z['actions']):
                        before_phi=env.previous
                        obs,reward,terminated,truncated,info=env.step(action);steps+=1
                        for key in obs:require(np.array_equal(obs[key],z[key][index+1]),'Transition image/state differs')
                        require(terminated==bool(z['terminated'][index]) and truncated==bool(z['truncated'][index]),'Termination or timeout differs')
                        native=float(z['rewards'][index]);shaped=native+.99*env.previous-before_phi
                        require(info['native_step_reward']==native and abs(info['diagnostic_shaped_reward']-shaped)<1e-12,'Reward diagnostic differs')
                        require(abs(reward-(native if mode=='sparse' else shaped))<1e-12,'Returned reward differs')
                        total+=reward;discounted_shaping+=(.99**index)*(shaped-native)
                        trajectory.append(dict(step=index+1,native=native,returned=float(reward),potential=env.previous,terminated=terminated,truncated=truncated))
                        if terminated or truncated:require(index+1==len(z['actions']),'Unexpected earlier episode end')
                    require(bool(terminated)==source['native_success'] and (terminated or truncated),'Original final outcome differs')
                    require(abs(discounted_shaping-((.99**len(z['actions']))*env.previous-initial_phi))<1e-12,'Shaping telescope differs')
                    if terminated:require(env.previous==0.,'Terminal potential not zero')
                    else:require(truncated and env.previous!=0.,'Timeout incorrectly zeroed physical potential')
                    if mode=='sparse':require(total==source['native_return'],'Sparse episode includes shaping')
                    path=a.output/f'state{sid}_{mode}.json';path.write_text(json.dumps(trajectory,indent=2)+'\n')
                    rows.append(dict(state=sid,mode=mode,steps=len(trajectory),success=bool(terminated),truncated=bool(truncated),
                        return_value=total,images_and_states_exact=True,reward_values_exact=True,termination_exact=True,
                        file=path.name,sha256=sha(path)))
                finally:env.close()
    # Real vectorization must preserve timeout metadata and the terminal observation.
    vector_checks=[]
    for mode in ('shaped','sparse'):
        vec=DummyVecEnv([lambda mode=mode:RewardAblation(Native224LadderEnv('place_bowl','train',1,True),mode)])
        try:
            vec.seed(997);vec.set_options({'initial_state_id':0});vec.reset()
            _,rewards,dones,infos=vec.step(np.zeros((1,7),dtype=np.float32));steps+=1
            info=infos[0];require(bool(dones[0]) and info['TimeLimit.truncated'],'Lost SB3 timeout bootstrap flag')
            terminal=info['terminal_observation'];require(terminal['state'].shape==(8,) and terminal['agentview'].shape==(3,224,224),'Lost terminal policy input')
            if mode=='sparse':require(float(rewards[0])==0.,'Sparse timeout reward is not native zero')
            vector_checks.append(dict(mode=mode,time_limit_truncated=True,terminal_observation_preserved=True))
        finally:vec.close()
    proof=dict(passed=True,engineering_only=True,verified_at=time.time(),source_sha256=sha(Path(__file__)),
        reward_module_sha256=sha(ROOT/'src/rl_project/frozen_reward_train.py'),dataset_summary_sha256=sha(data_root/'summary.json'),
        training_initial_states=[0,28],episodes=rows,vector_checks=vector_checks,physical_action_steps=steps,
        ppo_transitions=0,gradient_updates=0,limitation='Engineering transition checks; not research success scores or full formal launch gate')
    (a.output/'verification.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))


if __name__=='__main__':main()

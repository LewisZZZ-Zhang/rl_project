"""Render prespecified intermediate checkpoints using the native224 policy input."""
import argparse
import json
from pathlib import Path
import time
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.frozen_bc_inputs import read,sha,require,make_encoder
from rl_project.frozen_reward_budget_train import validate_config
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_train import encoder_weight_hash
from rl_project.bc_initialize import tensor_hash
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.paths import ROOT
from audit_frozen_reward_stage import final_rows
from diagnose_bowl_policy import measure


def main():
    """Render scheduled checkpoints plus the separately verified post-update budget boundary."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--prefix-replay',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.stage/'audit/summary.json')['config'];validate_config(cfg);seed=cfg['seeds'][0]
    require(seed==(997 if cfg['engineering_smoke'] else 701),'Unexpected prespecified seed')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);encoder=make_encoder(cfg['visual_input_contract'])
    before=encoder_weight_hash(encoder.model);buffers=tensor_hash(dict(encoder.model.named_buffers()));records=[];physical=0
    boundary=cfg['budget_extension']['prefix_steps']
    prefix_proof=read(a.prefix_replay/'verification.json')
    require(prefix_proof['passed'] and prefix_proof['stage_summary_sha256']==sha(a.stage/'audit/summary.json'),'Unverified prefix evaluation')
    for step in sorted([*cfg['retained_steps'],boundary]):
        post_update=step==boundary
        checkpoint=a.stage/'runs'/f'seed{seed}'/('post_update_prefix' if post_update else f'checkpoints/step{step}')
        timing='post-update original-budget boundary' if post_update else 'scheduled pre-update checkpoint'
        model_path=checkpoint/'latest_model.zip';norm_path=checkpoint/'latest_vecnormalize.pkl'
        model=AuxiliaryBCPPO.load(model_path,device='cuda');require(model.num_timesteps==step,'Incorrect retained checkpoint')
        expected_csv=a.prefix_replay/f'seed{seed}_validation.csv' if post_update else checkpoint/'validation.csv'
        expected={int(r['initial_state_id']):r for r in final_rows(expected_csv,0 if post_update else step)}
        raw=Native224LadderEnv('place_bowl','validation',250,True,render_mode='rgb_array')
        norm=VecNormalize.load(norm_path,DummyVecEnv([lambda:raw]));norm.training=False;norm.norm_reward=False;env=SiglipVectorObservations(norm,encoder)
        try:
            for mode in ('deterministic','sampled'):
                for sid in (30,31,32):
                    norm.seed(10000+sid-30);norm.set_options({'initial_state_id':sid});obs=env.reset()
                    initial_z=float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2]);initial=measure(raw,initial_z)
                    if mode=='sampled':torch.manual_seed(20261119+sid-30)
                    name=f'step{step}_{mode}_state{sid}';video=a.output/(name+'.mp4');trace=[]
                    with imageio.get_writer(video,fps=20) as writer:
                        writer.append_data(raw.render())
                        for index in range(250):
                            action,_=model.predict(obs,deterministic=mode=='deterministic')
                            observation,reward,terminal,truncated,info=raw.step(action[0]);physical+=1
                            trace.append(dict(step=index+1,action=action[0].tolist(),native_reward=reward,terminated=terminal,truncated=truncated,**info,**measure(raw,initial_z)))
                            writer.append_data(raw.render())
                            if terminal or truncated:break
                            obs=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in observation.items()}))
                    if mode=='deterministic':
                        require(float(trace[-1]['is_success'])==float(expected[sid]['success']) and abs(trace[-1]['goal_gap']-float(expected[sid]['goal_gap']))<=1e-7,'Retained replay differs from stored evaluation')
                    path=a.output/(name+'.json');path.write_text(json.dumps(dict(initial=initial,trajectory=trace),sort_keys=True,separators=(',',':'))+'\n')
                    reader=imageio.get_reader(video)
                    try:frames=reader.count_frames();size=list(reader.get_data(0).shape)
                    finally:reader.close()
                    require(frames==len(trace)+1,'Intermediate video frame mismatch')
                    records.append(dict(seed=seed,checkpoint_step=step,checkpoint_timing=timing,mode=mode,initial_state_id=sid,
                        model_sha256=sha(model_path),normalization_sha256=sha(norm_path),trace_file=path.name,trace_sha256=sha(path),video_file=video.name,video_sha256=sha(video),
                        frames=frames,display_shape=size,policy_raw_shape=[3,224,224],steps=len(trace),success=bool(trace[-1]['is_success'])))
        finally:env.close()
    require(encoder_weight_hash(encoder.model)==before and tensor_hash(dict(encoder.model.named_buffers()))==buffers,'Frozen visual state changed')
    result=dict(passed=True,engineering_only=cfg['engineering_smoke'],seed=seed,episodes=records,physical_action_steps=physical,
        ppo_transitions=0,gradient_updates=0,source_sha256=sha(Path(__file__)),visual_input_contract=cfg['visual_input_contract'],
        stage_summary_sha256=sha(a.stage/'audit/summary.json'),encoder_unchanged=True,completed_at=time.time())
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(videos=len(records),physical_action_steps=physical,passed=True)))


if __name__=='__main__':main()

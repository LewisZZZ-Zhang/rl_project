"""Per-seed independent BC/PPO/pure-BC repeats with the identical frozen visual path."""
import argparse
import json
from pathlib import Path
import statistics
import time

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import load_demonstrations,make_encoder,read,sha,require
from rl_project.siglip_resolution import Native224LadderEnv
from rl_project.siglip_features import SiglipVectorObservations
from rl_project.siglip_train import encoder_weight_hash
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.bc_initialize import tensor_hash,tensor_data
from diagnose_bowl_policy import measure
from audit_frozen_reward_stage import final_rows
from rl_project.frozen_reward_budget_train import validate_config


def main():
    """Replay all three actual models in two action modes, twice, with fixed native224 inputs."""
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--continued',type=Path,required=True)
    ap.add_argument('--seed',type=int,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    cfg=read(a.stage/'audit/summary.json')['config'];validate_config(cfg);require(a.seed in cfg['seeds'],'Unexpected replay seed')
    a.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);encoder=make_encoder(cfg['visual_input_contract'])
    weights=encoder_weight_hash(encoder.model);buffers=tensor_hash(dict(encoder.model.named_buffers()));data=load_demonstrations(cfg['visual_input_contract'])
    source=a.stage/'runs'/f'seed{a.seed}';pure=a.continued/'runs'/f'seed{a.seed}'
    cases=[('bc',source,'bc_model.zip','bc_vecnormalize.pkl','bc_validation.csv',0),
           ('ppo',source,'final_model.zip','final_vecnormalize.pkl','validation.csv',cfg['steps']),
           ('pure_bc',pure,'final_model.zip','final_vecnormalize.pkl','validation.csv',0)]
    records=[];models=[];videos=[];physical=0;started=time.time()
    for kind,run,model_name,norm_name,csv_name,steps in cases:
        model_path=run/model_name;norm_path=run/norm_name;model=AuxiliaryBCPPO.load(model_path,device='cuda')
        expected=final_rows(run/csv_name,steps);expected={int(r['initial_state_id']):r for r in expected}
        raw=Native224LadderEnv('place_bowl','validation',250,True,render_mode='rgb_array')
        norm=VecNormalize.load(norm_path,DummyVecEnv([lambda:raw]));norm.training=False;norm.norm_reward=False
        env=SiglipVectorObservations(norm,encoder)
        try:
            obs,_=tensor_data({k:v[:4] for k,v in data.items()},norm,model.device)
            with torch.no_grad():
                dist=model.policy.get_distribution(obs);actions=dist.distribution.mean;old=dist.log_prob(actions)
                many=model.policy.get_distribution({k:v.repeat(64,1) for k,v in obs.items()}).log_prob(actions.repeat(64,1))[:4]
                delta=many-old;kl=float((torch.exp(delta)-1-delta).mean());maximum=float(delta.abs().max())
            require(np.isfinite(kl) and abs(kl)<1e-6 and maximum<1e-4,'Frozen policy batch probability changed')
            models.append(dict(kind=kind,seed=a.seed,model_sha256=sha(model_path),normalization_sha256=sha(norm_path),
                approximate_kl_4_to_256=kl,max_absolute_logprob_difference=maximum))
            for mode in ('deterministic','sampled'):
                first={}
                for repeat in range(2):
                    for sid in cfg['eval_state_ids']:
                        norm.seed(10000+sid-30);norm.set_options({'initial_state_id':sid});obs=env.reset()
                        initial_z=float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2]);initial=measure(raw,initial_z)
                        if mode=='sampled':torch.manual_seed(20261119+sid-30)
                        name=f'{kind}_{mode}_state{sid}_repeat{repeat}';trace=[];video=None
                        if repeat==0 and a.seed==cfg['seeds'][0] and sid in (30,31,32):
                            video=imageio.get_writer(a.output/(name+'.mp4'),fps=20);video.append_data(raw.render())
                        try:
                            for index in range(250):
                                action,_=model.predict(obs,deterministic=mode=='deterministic')
                                observation,reward,terminal,truncated,info=raw.step(action[0]);physical+=1
                                trace.append(dict(step=index+1,action=action[0].tolist(),native_reward=reward,
                                    terminated=terminal,truncated=truncated,**info,**measure(raw,initial_z)))
                                if video is not None:video.append_data(raw.render())
                                if terminal or truncated:break
                                # The exact same normalization and encoder operations used by the VecEnv path.
                                obs=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in observation.items()}))
                        finally:
                            if video is not None:video.close()
                        final=trace[-1]
                        if mode=='deterministic':
                            require(float(final['is_success'])==float(expected[sid]['success'])
                                and abs(final['goal_gap']-float(expected[sid]['goal_gap']))<=1e-7,'Independent replay differs from primary evaluation')
                        payload=json.dumps(dict(initial=initial,trajectory=trace),sort_keys=True,separators=(',',':'))+'\n'
                        if repeat==0:first[sid]=payload
                        else:require(first[sid]==payload,'Repeated policy trajectory differs')
                        path=a.output/(name+'.json');path.write_text(payload)
                        records.append(dict(kind=kind,mode=mode,repeat=repeat,seed=a.seed,initial_state_id=sid,
                            success=bool(final['is_success']),steps=len(trace),trace_file=path.name,trace_sha256=sha(path)))
                        if video is not None:
                            path=a.output/(name+'.mp4');reader=imageio.get_reader(path)
                            try:frames=reader.count_frames();size=list(reader.get_data(0).shape)
                            finally:reader.close()
                            require(frames==len(trace)+1,'Missing video frames')
                            videos.append(dict(kind=kind,mode=mode,initial_state_id=sid,path=str(path.resolve().relative_to(ROOT)),
                                sha256=sha(path),frames=frames,display_shape=size,policy_raw_shape=[3,224,224],
                                visual_contract_sha256=cfg['visual_input_contract']['preparation_archive_sha256']))
        finally:env.close()
    require(len(records)==120 and len(models)==3,'Missing repeated model coverage')
    require(encoder_weight_hash(encoder.model)==weights and tensor_hash(dict(encoder.model.named_buffers()))==buffers,
        'Encoder changed during repeated replay')
    result=dict(passed=True,engineering_only=cfg['engineering_smoke'],seed=a.seed,models=models,episodes=records,videos=videos,
        repeated_episodes=120,exact_pairs=60,physical_action_steps=physical,ppo_transitions=0,gradient_updates=0,
        visual_input_contract=cfg['visual_input_contract'],source_sha256=sha(Path(__file__)),encoder_unchanged=True,
        elapsed_seconds=time.time()-started,note='Independent repeated policy replays; videos fixed to first planned seed and states30-32. Display frames do not replace native224 policy inputs.')
    (a.output/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,seed=a.seed,episodes=120,videos=len(videos))))


if __name__=='__main__':main()

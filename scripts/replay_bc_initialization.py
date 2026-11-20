"""Evaluate the saved BC-only policy independently of later PPO updates."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import imageio.v2 as imageio
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint
from diagnose_bowl_policy import measure


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sampled',action='store_true');parser.add_argument('--video',action='store_true');args=parser.parse_args()
    summary=json.loads((args.stage/'audit/summary.json').read_text());cfg=summary['config'];spec=cfg['bc_initialization']
    if cfg['fingerprint']!=fingerprint() or cfg['task']!='place_bowl' or cfg['horizon']!=250:
        raise ValueError('Require unchanged native bowl protocol')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1)
    models={};records=[];selected=[];action_mode='sampled' if args.sampled else 'deterministic'
    for seed in cfg['seeds']:
        run=args.stage/'runs'/f'seed{seed}';bc=json.loads((run/'bc_initialization.json').read_text())
        audited=next(r['bc_initialization'] for r in summary['seeds'] if r['seed']==seed)
        if (sha(run/'bc_model.zip')!=audited['bc_model_sha256'] or sha(run/'bc_vecnormalize.pkl')!=audited['bc_normalization_sha256']
                or bc['validation_sha256']!=sha(run/'bc_validation.csv')):raise ValueError('BC model or primary evaluation changed')
        models[str(seed)]=sha(run/'bc_model.zip')
        expected={int(r['initial_state_id']):r for r in csv.DictReader((run/'bc_validation.csv').open())}
        raw=LadderEnv('place_bowl','validation',250,True,render_mode='rgb_array')
        env=VecNormalize.load(run/'bc_vecnormalize.pkl',DummyVecEnv([lambda:raw]));env.training=False;env.norm_reward=False
        model=PPO.load(run/'bc_model.zip',device='cuda')
        if model.num_timesteps!=0 or model._n_updates!=0 or round(env.obs_rms['state'].count)!=spec['selected_transitions']:
            raise ValueError('Checkpoint is not the pre-PPO BC policy')
        try:
            for state in cfg['eval_state_ids']:
                env.seed(10000+state-30);env.set_options({'initial_state_id':state});obs=env.reset()
                if args.sampled:torch.manual_seed(20261119+state-30)
                initial_z=float(raw.native.sim.data.body_xpos[raw.native.obj_body_id['akita_black_bowl_1']][2])
                initial=dict(raw._info(),**measure(raw,initial_z));trajectory=[];total=0.
                record_video=args.video and seed==cfg['seeds'][0] and state in (30,31,32)
                folder=args.output/'replay'
                writer=None
                if record_video:
                    folder.mkdir(exist_ok=True);frame=raw.render();imageio.imwrite(folder/f'state_{state}_initial.png',frame)
                    writer=imageio.get_writer(folder/f'state_{state}.mp4',fps=20);writer.append_data(frame)
                try:
                    for step in range(250):
                        action,_=model.predict(obs,deterministic=not args.sampled)
                        observation,reward,terminated,truncated,info=raw.step(action[0]);total+=reward
                        if reward!=float(info['is_success']) or terminated!=bool(info['is_success']):raise ValueError('Native task semantics changed')
                        trajectory.append(dict(step=step+1,action=action[0].tolist(),reward=float(reward),terminated=bool(terminated),
                            truncated=bool(truncated),**info,**measure(raw,initial_z)))
                        if writer is not None:writer.append_data(raw.render())
                        if terminated or truncated:break
                        obs=env.normalize_obs({k:v[None] for k,v in observation.items()})
                    if record_video:imageio.imwrite(folder/f'state_{state}_final.png',raw.render())
                finally:
                    if writer is not None:writer.close()
                final=trajectory[-1]
                if not args.sampled and (float(expected[state]['success'])!=float(final['is_success']) or abs(float(expected[state]['goal_gap'])-final['goal_gap'])>1e-7):
                    raise ValueError('Reloaded BC replay differs from the original BC-only evaluation')
                row=dict(seed=seed,initial_state_id=state,steps=len(trajectory),success=final['is_success'],native_return=float(total),
                    ever_grasp_contact=any(r['grasp_contact'] for r in trajectory),max_bowl_lift=max(r['bowl_lift'] for r in trajectory),
                    final_goal_gap=final['goal_gap'])
                records.append(row)
                (args.output/f'seed{seed}_state{state}_trajectory.json').write_text(json.dumps(dict(initial=initial,trajectory=trajectory),indent=2)+'\n')
                if record_video:
                    (folder/f'state_{state}_trajectory.json').write_text(json.dumps(trajectory,indent=2)+'\n')
                    selected.append(dict(initial_state_id=state,initial=initial,final=final,steps=len(trajectory),**{'return':float(total)}))
        finally:env.close()
    if args.video:
        replay=dict(seed=cfg['seeds'][0],observation_mode=cfg['observation_mode'],selection='prespecified first seed and states 30-32',
            training_fingerprint=cfg['fingerprint'],replay_fingerprint=fingerprint(),torch_version_change_authorized=False,
            action_mode=action_mode,action_seed_base=20261119 if args.sampled else None,checkpoint_steps=0,
            supervised_gradient_steps=spec['gradient_steps'],inference_device='cuda',checkpoint_kind='bc',
            model_sha256=models[str(cfg['seeds'][0])],episodes=selected)
        (args.output/'replay/replay.json').write_text(json.dumps(replay,indent=2)+'\n')
    result=dict(config=cfg,checkpoint_kind='bc',action_mode=action_mode,action_seed_base=20261119 if args.sampled else None,
        model_sha256=models,episodes=records,diagnostic_source_sha256=sha(Path(__file__)),ppo_transitions=0)
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(episodes=len(records),successes=sum(r['success'] for r in records),checkpoint_kind='bc',action_mode=action_mode)))


if __name__=='__main__':main()

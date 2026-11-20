"""Replay every final drawer model on the exact primary validation initializations."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv,VecNormalize
from rl_project.ladder_env import LadderEnv
from rl_project.ladder_train import fingerprint


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--sampled',action='store_true');args=p.parse_args()
    summary=json.loads((args.stage/'audit/summary.json').read_text());cfg=summary['config']
    if cfg['task']!='open_drawer' or cfg['observation_mode']!='proprio8_rgb' or cfg['fingerprint']!=fingerprint():raise ValueError('Require the native visual drawer protocol')
    args.output.mkdir(parents=True,exist_ok=False);torch.set_num_threads(1);models={};records=[]
    for seed in cfg['seeds']:
        run=args.stage/'runs'/f'seed{seed}';manifest=json.loads((run/'manifest.json').read_text())
        if manifest['config']!=cfg or json.loads((run/'complete.json').read_text())['timesteps']!=cfg['steps']:raise ValueError('Incomplete model')
        model_sha=sha(run/'final_model.zip');norm_sha=sha(run/'final_vecnormalize.pkl')
        expected=next(r for r in summary['seeds'] if r['seed']==seed)
        if expected['checkpoint_sha256']!={'final_model.zip':model_sha,'final_vecnormalize.pkl':norm_sha}:raise ValueError('Different audited model')
        models[str(seed)]=model_sha
        rows=list(csv.DictReader((run/'validation.csv').open()));last=max(int(r['evaluation']) for r in rows)
        expected={int(r['initial_state_id']):r for r in rows if int(r['evaluation'])==last}
        raw=LadderEnv('open_drawer','validation',cfg['horizon'],True)
        env=VecNormalize.load(run/'final_vecnormalize.pkl',DummyVecEnv([lambda:raw]));env.training=False;env.norm_reward=False
        model=PPO.load(run/'final_model.zip',device=cfg['device'])
        try:
            for state in cfg['eval_state_ids']:
                env.seed(10000+state-30);env.set_options({'initial_state_id':state});obs=env.reset()
                if args.sampled:torch.manual_seed(20261119+state-30)
                trajectory=[];total=0.
                for step in range(cfg['horizon']):
                    action,_=model.predict(obs,deterministic=not args.sampled)
                    observation,reward,terminal,truncated,info=raw.step(action[0])
                    if reward!=float(info['is_success']) or terminal!=bool(info['is_success']):raise ValueError('Native reward or termination mismatch')
                    trajectory.append(dict(step=step+1,action=action[0].tolist(),reward=float(reward),terminated=bool(terminal),truncated=bool(truncated),**info));total+=reward
                    if terminal or truncated:break
                    obs=env.normalize_obs({k:v[None] for k,v in observation.items()})
                final=trajectory[-1]
                if not args.sampled and (float(final['is_success'])!=float(expected[state]['success']) or abs(final['goal_gap']-float(expected[state]['goal_gap']))>1e-7):raise ValueError('Replay differs from primary validation')
                records.append(dict(seed=seed,initial_state_id=state,steps=len(trajectory),success=bool(final['is_success']),native_return=float(total),final_goal_gap=float(final['goal_gap'])))
                (args.output/f'seed{seed}_state{state}_trajectory.json').write_text(json.dumps(trajectory,indent=2)+'\n')
        finally:env.close()
    result=dict(config=cfg,action_mode='sampled' if args.sampled else 'deterministic',action_seed_base=20261119 if args.sampled else None,model_sha256=models,episodes=records,diagnostic_source_sha256=sha(Path(__file__)))
    (args.output/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({'episodes':len(records),'successes':sum(r['success'] for r in records)}))


if __name__=='__main__':main()

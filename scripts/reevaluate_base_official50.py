"""Replace short legacy evaluations from saved weights, without retraining PPO."""

import argparse
import json
import os
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from rl_project.evaluation_protocol import PROTOCOL, expected_checkpoints, require_official50
from run_report_ppo import evaluate, make_encoder, sha, write


class RawSpace(gym.Env):
    """Restore normalization metadata without creating an extra simulator."""

    def __init__(self):
        self.action_space=gym.spaces.Box(-1,1,(7,),np.float32)
        self.observation_space=gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(0,255,(3,224,224),np.uint8),
            wrist=gym.spaces.Box(0,255,(3,224,224),np.uint8)))

    def reset(self,**kwargs):
        raise RuntimeError('Normalization-only fixture cannot collect transitions')

    def step(self,action):
        raise RuntimeError('Normalization-only fixture cannot collect transitions')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    encoder=make_encoder('cuda')
    try:
        while True:
            all_complete=True
            for run in args.runs:
                protocol=json.loads((run/'protocol.json').read_text())
                entries=[]
                for steps,model_path,norm_path,original in expected_checkpoints(protocol):
                    model_file,norm_file=run/model_path,run/norm_path
                    if not model_file.exists() or not norm_file.exists():
                        continue
                    # The original final evaluation is already official50;
                    # leave it running and reuse it when complete.
                    original_file=run/original
                    if not original_file.exists():
                        continue  # Its first episode proves both checkpoint files finished saving.
                    valid_original=False
                    if original_file.exists():
                        try:
                            require_official50(json.loads(original_file.read_text()))
                            valid_original=True
                        except ValueError:
                            pass
                    if valid_original:
                        selected=original_file
                    elif steps==protocol['total_timesteps']:
                        continue
                    else:
                        folder=run/'reevaluation_official50_v2'/('initial' if steps==0 else f'step{steps}')
                        selected=folder/'summary.json'
                        if folder.exists():
                            require_official50(json.loads(selected.read_text()))
                        else:
                            write(args.output/'status.json',dict(stage='evaluating',pid=os.getpid(),
                                  run=str(run),steps=steps,episodes=50,protocol=PROTOCOL))
                            model=PPO.load(model_file,device='cuda')
                            if model.num_timesteps!=steps:
                                raise ValueError('Saved model count does not match registered checkpoint')
                            raw=DummyVecEnv([RawSpace])
                            norm=VecNormalize.load(norm_file,raw)
                            norm.training=False
                            rms=norm.obs_rms['state']
                            before=(rms.count,rms.mean.copy(),rms.var.copy())
                            model_hash,norm_hash=sha(model_file),sha(norm_file)
                            try:
                                evaluate(model,norm,encoder,protocol['task'],protocol['horizon'],folder,
                                         list(range(50)),[30,31,32],protocol['evaluation_seed'],
                                         scope='official50 unique initial states; replacement for legacy 10-episode result')
                                assert rms.count==before[0] and np.array_equal(rms.mean,before[1]) and np.array_equal(rms.var,before[2])
                                assert sha(model_file)==model_hash and sha(norm_file)==norm_hash
                                write(folder/'provenance.json',dict(model=model_path,normalization=norm_path,
                                      model_sha256=model_hash,normalization_sha256=norm_hash,
                                      training_weights_unchanged=True,normalization_unchanged=True,
                                      original_summary=original,original_protocol_sha256=sha(run/'protocol.json')))
                            finally:
                                norm.close()
                                del model
                                torch.cuda.empty_cache()
                    data=json.loads(selected.read_text())
                    require_official50(data)
                    if data['policy_steps']!=steps:
                        raise ValueError('Evaluation policy step mismatch')
                    entries.append(dict(steps=steps,model=model_path,normalization=norm_path,
                                   summary=str(selected.relative_to(run)),model_sha256=sha(model_file),
                                   normalization_sha256=sha(norm_file)))
                complete=(len(entries)==len(expected_checkpoints(protocol)) and (run/'result.json').exists()
                          and json.loads((run/'result.json').read_text()).get('complete',False))
                all_complete &= complete
                write(run/'all_checkpoints_official50.json',dict(protocol=PROTOCOL,complete=complete,
                      evaluations=entries,legacy_10_episode_results='superseded; not research evidence',
                      retraining_required=False,reason='Evaluation-only sample-count correction; same saved model and normalizer'))
            if all_complete:
                write(args.output/'status.json',dict(stage='complete',complete=True,pid=os.getpid(),protocol=PROTOCOL))
                return
            write(args.output/'status.json',dict(stage='waiting_for_remaining_checkpoints',pid=os.getpid(),sleep_seconds=1800))
            time.sleep(1800)
    except BaseException as exc:
        write(args.output/'error.json',dict(error=repr(exc),pid=os.getpid()))
        raise


if __name__=='__main__':
    main()

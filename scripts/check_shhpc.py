"""Check actual 4090D rendering, frozen encoder, matched assets and GPU PPO updates."""
import json
import os
from pathlib import Path
import subprocess
import torch
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from check_formal import FeatureFixture
from ppo_report.assets import ROOT,TASKS
from ppo_report.formal import file_sha256
from ppo_report.run import RecordedPPO,policy_hash,write
from ppo_report.vision import policy_kwargs
from check_runtime import main as check_runtime
from check_extreme import main as check_extreme


def main():
    """Run engineering-only checks before permitting the D campaign on this allocation."""
    assert os.environ.get('SLURM_JOB_ID') and '4090' in torch.cuda.get_device_name(0)
    assert torch.__version__=='2.7.1+cu126'
    check_extreme();check_runtime()
    folder=ROOT/'.runtime/shhpc_optimizer_fixture';folder.mkdir(exist_ok=False)
    env=DummyVecEnv([FeatureFixture for _ in range(8)])
    cfg=json.loads((ROOT/'configs/formal_extreme/d_open_seed2201.json').read_text())
    model=RecordedPPO('MultiInputPolicy',env,seed=cfg['seed'],device='cuda',policy_kwargs=policy_kwargs(),**cfg['ppo'])
    base=json.loads((ROOT/'outputs/formal_v1/a_open_seed2201/manifest.json').read_text())
    assert policy_hash(model)==base['initial_policy_sha256']
    model.diagnostics_path=str(folder/'optimizer.jsonl');model.set_logger(configure(str(folder),['csv']));model.learn(4096)
    assert model.num_timesteps==4096 and all(torch.isfinite(p).all() for p in model.policy.parameters())
    env.close()
    benchmark=ROOT/'third_party/LIBERO/libero/libero';assets={}
    for task in ['open','close']:
        old=json.loads((ROOT/f'outputs/formal_v1/a_{task}_seed2201/manifest.json').read_text())
        bddl=file_sha256(benchmark/'bddl_files/libero_90'/f'{TASKS[task]}.bddl')
        initial=file_sha256(benchmark/'init_files/libero_90'/f'{TASKS[task]}.pruned_init')
        assert old['task_bddl_sha256']==bddl and old['initial_states_sha256']==initial
        assets[task]=dict(bddl=bddl,initial_states=initial)
    write(ROOT/'.runtime/shhpc_extreme_check.json',dict(passed=True,job=os.environ['SLURM_JOB_ID'],gpu=torch.cuda.get_device_name(0),protocol_sha256=cfg['protocol_sha256'],assets=assets,gpu_ppo_update_steps=4096,scope='Engineering-only synthetic PPO updates and native rendering checks; no research success rate'))
    print('shhpc preflight passed: CUDA, EGL, frozen vision, production minibatch PPO, paired initialization and native task assets')


if __name__=='__main__':main()

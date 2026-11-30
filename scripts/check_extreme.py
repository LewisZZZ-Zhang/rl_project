"""Preflight the extreme campaign without changing robot training or evaluation code."""
import json
from pathlib import Path
import subprocess
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.logger import configure
from check_formal import FeatureFixture
from ppo_report.assets import ROOT
from ppo_report.formal import file_sha256,validate_config
from ppo_report.run import RecordedPPO,policy_hash,write
from ppo_report.vision import policy_kwargs


def main():
    """Verify frozen baseline equivalence, every seed initialization, and finite extreme updates."""
    torch.set_num_threads(1)
    root=ROOT/'.runtime/extreme_engineering';root.mkdir(exist_ok=False)
    protocol=json.loads((ROOT/'configs/formal_extreme/protocol.json').read_text())
    old=json.loads((ROOT/'.runtime/formal_check.json').read_text())
    assert old['passed'] and old['protocol_sha256']==protocol['baseline_protocol_sha256']
    assert file_sha256(ROOT/'configs/formal/protocol.json')==protocol['baseline_protocol_sha256']
    unchanged={}
    for path in ['src/ppo_report/run.py','src/ppo_report/env.py','src/ppo_report/vision.py','src/ppo_report/assets.py','scripts/on_145.sh']:
        prior=subprocess.check_output(['git','show',f"{protocol['baseline_evidence_commit']}:{path}"],cwd=ROOT)
        assert (ROOT/path).read_bytes()==prior,path
        unchanged[path]=file_sha256(ROOT/path)
    for item in json.loads((ROOT/'configs/formal_extreme/queue.json').read_text())['runs']:
        validate_config(json.loads((ROOT/item['config']).read_text()),ROOT)
    hashes={};updates=[]
    for seed in protocol['seeds']:
        for clip in [.01,.1,1.0]:
            folder=root/f'{seed}_{clip}';folder.mkdir()
            env=DummyVecEnv([FeatureFixture]);model=RecordedPPO('MultiInputPolicy',env,seed=seed,device='cpu',policy_kwargs=policy_kwargs(),n_steps=8,batch_size=4,n_epochs=2,clip_range=clip)
            initial=policy_hash(model)
            hashes.setdefault(seed,initial);assert hashes[seed]==initial
            for task in ['close','open']:
                baseline=json.loads((ROOT/f'outputs/formal_v1/a_{task}_seed{seed}/manifest.json').read_text())
                assert baseline['initial_policy_sha256']==initial,(seed,task)
            model.set_logger(configure(str(folder),['csv']));model.diagnostics_path=str(folder/'optimizer.jsonl')
            model.learn(16)
            rows=[json.loads(line) for line in Path(model.diagnostics_path).read_text().splitlines()]
            assert [r['steps'] for r in rows]==[8,16]
            assert all(r['metrics']['train/clip_range']==clip for r in rows)
            assert all(torch.isfinite(p).all() for p in model.policy.parameters())
            model.save(folder/'model.zip');loaded=PPO.load(folder/'model.zip',device='cpu')
            assert policy_hash(loaded)==policy_hash(model) and loaded.clip_range(1.)==clip
            env.close();updates.append(dict(seed=seed,clip=clip,steps=16))
    write(ROOT/'.runtime/formal_extreme_check.json',dict(passed=True,protocol_sha256=file_sha256(ROOT/'configs/formal_extreme/protocol.json'),baseline_protocol_sha256=protocol['baseline_protocol_sha256'],unchanged_training_files=unchanged,paired_initial_hashes=hashes,optimizer_fixtures=updates,scope='Synthetic feature optimizer fixtures only, not manipulation scores; original audited formal50 robot evaluation code unchanged'))
    print('Extreme preflight passed: identical training code, paired initial weights, finite updates and save/load.')


if __name__=='__main__':main()

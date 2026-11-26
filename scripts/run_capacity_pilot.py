"""M30: widen both PPO heads while preserving the official50 VFE protocol."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import time

import torch
from stable_baselines3 import PPO
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import space_pipeline, learner_parameters, sha
from rl_project.bc_initialize import fit_actor, tensor_data
from train_official_bc import load_data, CACHE, TEST


def write(path, data):
    """Write a small reproducible stage receipt."""
    path.write_text(json.dumps(data, indent=2) + '\n')


def fit(out, smoke=False):
    """Use the original 45-demo BC recipe with only both MLP widths changed."""
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    data, ids = load_data()
    params = learner_parameters(901)
    params['policy_kwargs'] = copy.deepcopy(params['policy_kwargs'])
    params['policy_kwargs']['net_arch'] = dict(pi=[256, 256], vf=[256, 256])
    protocol = dict(method=30, direct_control=29, seed=901, engineering_only=smoke,
                    gradient_steps=2 if smoke else 10000, batch_size=256,
                    learning_rate=3e-4, adam_eps=1e-5, train_demo_ids=ids,
                    test_demo_ids=sorted(TEST), training_frames=len(data['state']),
                    architecture='pooled SigLIP; projection128 per view; actor/critic256x256',
                    auxiliary_bc_coefficient=0., initialization='fresh matched-budget BC',
                    cache_summary_sha256=sha(CACHE/'summary.json'),
                    source_sha256=sha(__file__),
                    project_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip())
    write(out/'protocol.json', protocol)
    norm, env = space_pipeline(None, envs=1)
    try:
        model = PPO('MultiInputPolicy', env, **params, verbose=0)
        assert model.policy.features_dim == 264
        started = time.time()
        result, optimizer = fit_actor(model, norm, data, None, steps=protocol['gradient_steps'],
                                      seed=901, log_path=out/'bc_metrics.jsonl')
        model.save(out/'bc_model.zip')
        norm.save(out/'bc_vecnormalize.pkl')
        torch.save(optimizer, out/'bc_optimizer.pt')
        result['training_seconds'] = time.time()-started
        if not smoke:
            heldout, heldout_ids = load_data(test=True)
            obs, actions = tensor_data(heldout, norm, model.device)
            mse = nll = 0.
            with torch.inference_mode():
                for first in range(0,len(actions),256):
                    batch={k:v[first:first+256] for k,v in obs.items()}
                    target=actions[first:first+256]
                    distribution=model.policy.get_distribution(batch)
                    mse+=float((distribution.distribution.mean-target).square().sum())
                    nll+=float(-distribution.log_prob(target).sum())
            result['heldout']=dict(demo_ids=heldout_ids,frames=len(actions),action_mse=mse/(len(actions)*7),nll=nll/len(actions))
        result.update(complete=True,engineering_only=smoke,model_sha256=sha(out/'bc_model.zip'),
                      norm_sha256=sha(out/'bc_vecnormalize.pkl'),peak_gpu_bytes=torch.cuda.max_memory_allocated())
        write(out/'training.json',result)
    finally:
        env.close()


def train(out, initial, smoke=False):
    """Reuse the audited PPO/reward runner with the explicitly selected initializer."""
    import run_learned_progress_pilot as pilot
    pilot.INITIAL=initial
    # The training gate requires a real fixed-budget initializer, even for PPO smoke.
    pilot.train(out,smoke,detach_critic=True,reward_kind='vfe',official_success=True)
    protocol=json.loads((out/'protocol.json').read_text())
    protocol.update(method=30,direct_control=29,architecture='pooled_siglip_mlp256',
                    capacity_runner_sha256=sha(__file__),net_arch=dict(pi=[256,256],vf=[256,256]))
    write(out/'protocol.json',protocol)


def evaluate_initial(initial, target):
    """Evaluate a BC initializer with the exact final PPO official50 evaluator."""
    from evaluate_official50 import evaluate
    data=json.loads((initial/'training.json').read_text())
    assert data['complete'] and not data['engineering_only']
    target.mkdir(parents=True,exist_ok=False)
    shutil.copy2(initial/'bc_model.zip',target/'final_model.zip')
    shutil.copy2(initial/'bc_vecnormalize.pkl',target/'fixed_raw_vecnormalize.pkl')
    write(target/'training.json',dict(complete=True,engineering_only=False,final_model_sha256=data['model_sha256']))
    write(target/'protocol.json',dict(official_success=True,reward_kind='BC initialization',
                                    ppo_training_steps=0,initialization=str(initial.relative_to(ROOT))))
    evaluate(target)


def main():
    """Run one explicit stage; immutable output directories prevent overwrites."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fit','train','evaluate-initial','evaluate-final','evaluate-midpoint'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--initial',type=Path)
    p.add_argument('--smoke',action='store_true')
    a=p.parse_args()
    if a.stage=='fit':fit(a.output,a.smoke)
    elif a.stage=='train':
        assert a.initial is not None
        train(a.output,a.initial,a.smoke)
    elif a.stage=='evaluate-initial':
        assert a.initial is not None
        evaluate_initial(a.initial,a.output)
    else:
        from evaluate_official50 import evaluate
        evaluate(a.output,midpoint=a.stage=='evaluate-midpoint')


if __name__=='__main__':
    main()

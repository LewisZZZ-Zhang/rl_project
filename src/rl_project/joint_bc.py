"""Task-balanced demonstration initialization of one shared PPO actor."""

import json
from pathlib import Path
import numpy as np
import torch

from rl_project.multimodal_bc import file_sha, protected_hash
from rl_project.paths import ROOT

TASKS = ('T1','T2','T3','T4')


def balanced_demo_order(indices, size, rng):
    """Cover each task's training frames, then resample to equal exposure."""
    if not len(indices) or size < len(indices):
        raise ValueError('Balanced epoch must cover the longest task')
    chunks=[];remaining=size
    while remaining:
        part=rng.permutation(indices)[:remaining];chunks.append(part);remaining-=len(part)
    return np.concatenate(chunks)


def balanced_state_moments(training_states):
    """Compute equal-task moments without using held-out demonstration frames."""
    means=np.stack([np.asarray(x,dtype=np.float64).mean(axis=0) for x in training_states])
    variances=np.stack([np.asarray(x,dtype=np.float64).var(axis=0) for x in training_states])
    mean=means.mean(axis=0)
    return mean,np.maximum((variances+(means-mean)**2).mean(axis=0),0)


def initialize_joint_actor(model,norm,spec,output,seed):
    """Train four-demo mixtures with MSE, leaving critic and PPO optimizer fresh."""
    if (model.num_timesteps or model._n_updates or model.policy.optimizer.state
            or spec.get('single_task_checkpoint_reuse') is not False or spec['auxiliary_loss_during_ppo']):
        raise ValueError('Joint BC requires a fresh shared policy, without single-task reuse or auxiliary BC')
    if spec['batch_size']!=4*spec['samples_per_task_per_batch'] or spec['epochs']<1 or spec['loss']!='action_mean_mse':
        raise ValueError('Require positive epochs and an equal four-task BC batch')
    if set(spec['caches'])!=set(TASKS):raise ValueError('Require all four task caches')
    data={}
    for task in TASKS:
        root=ROOT/spec['caches'][task];manifest=json.loads((root/'dataset.json').read_text())
        if not manifest['complete'] or manifest['engineering_only'] or manifest['task']!=task:
            raise ValueError('Require matching complete research cache')
        for key,name in [('encoder_source_sha256','multimodal_encoder.py'),('environment_source_sha256','report_native_env.py')]:
            if manifest[key]!=file_sha(ROOT/'src/rl_project'/name):raise ValueError('Offline and online pipelines differ')
        for name,expected in manifest['files'].items():
            if file_sha(root/name)!=expected:raise ValueError('Cache file hash changed')
        arrays={k:np.load(root/f'{k}.npy',mmap_mode='r') for k in ('agentview','wrist','state','actions')}
        split={}
        for kind,key in [('train','train_demos'),('validation','validation_demos')]:
            episodes=[r for r in manifest['episodes'] if r['split']==kind]
            if [int(r['demo'].split('_')[-1]) for r in episodes]!=spec[key]:raise ValueError('Incorrect demo split')
            split[kind]=np.concatenate([np.arange(r['start'],r['stop']) for r in episodes])
        if np.intersect1d(split['train'],split['validation']).size:raise ValueError('Train/validation overlap')
        with np.load(root/'language.npz') as f:language,mask=f['language'].copy(),f['language_mask'].copy()
        data[task]=dict(arrays=arrays,split=split,language=language,mask=mask,manifest=manifest,
                        manifest_sha256=file_sha(root/'dataset.json'))
    per=spec['samples_per_task_per_batch'];size=max(len(d['split']['train']) for d in data.values())
    size=((size+per-1)//per)*per
    mean,var=balanced_state_moments([d['arrays']['state'][d['split']['train']] for d in data.values()])
    norm.obs_rms['state'].update_from_moments(mean,var,4*size)
    protected=protected_hash(model.policy)
    parameters=list(model.policy.features_extractor.parameters())+list(model.policy.mlp_extractor.policy_net.parameters())+list(model.policy.action_net.parameters())
    assert len({id(p) for p in parameters})==len(parameters)
    optimizer=torch.optim.Adam(parameters,lr=spec['learning_rate'],eps=1e-5)
    rng=np.random.default_rng(seed+100000);updates=0;rows=[];output=Path(output)

    def batch(task,indices):
        """Pair native224 frozen features with actions and the task's instruction."""
        d=data[task];a=d['arrays'];rms=norm.obs_rms['state']
        state=np.clip((a['state'][indices]-rms.mean)/np.sqrt(rms.var+norm.epsilon),-norm.clip_obs,norm.clip_obs).astype(np.float32)
        obs={k:np.asarray(a[k][indices]) for k in ('agentview','wrist')}
        obs.update(state=state,language=np.repeat(d['language'][None],len(indices),axis=0),language_mask=np.repeat(d['mask'][None],len(indices),axis=0))
        return {k:torch.as_tensor(v,device=model.device) for k,v in obs.items()},torch.as_tensor(np.asarray(a['actions'][indices]),device=model.device)

    def measure(task,kind):
        """Evaluate each task separately over every original split frame once."""
        model.policy.set_training_mode(False);indices=data[task]['split'][kind];total=0.
        with torch.no_grad():
            for first in range(0,len(indices),spec['batch_size']):
                obs,target=batch(task,indices[first:first+spec['batch_size']]);pred=model.policy.get_distribution(obs).distribution.mean
                total+=float((pred-target).square().sum())
        return total/(len(indices)*7)

    with (output/'bc_metrics.jsonl').open('x') as log,torch.random.fork_rng(devices=[model.device.index or 0] if model.device.type=='cuda' else []):
        for epoch in range(spec['epochs']+1):
            if epoch:
                orders={t:balanced_demo_order(data[t]['split']['train'],size,rng) for t in TASKS}
                model.policy.set_training_mode(True)
                for first in range(0,size,per):
                    pieces=[batch(t,orders[t][first:first+per]) for t in TASKS]
                    obs={k:torch.cat([p[0][k] for p in pieces]) for k in pieces[0][0]};target=torch.cat([p[1] for p in pieces])
                    loss=(model.policy.get_distribution(obs).distribution.mean-target).square().mean()
                    if not torch.isfinite(loss):raise ValueError('Nonfinite joint BC loss')
                    optimizer.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(parameters,spec.get('max_grad_norm',.5));optimizer.step();updates+=1
            metrics={t:{kind:measure(t,kind) for kind in ('train','validation')} for t in TASKS}
            row=dict(epoch=epoch,updates=updates,per_task_mse=metrics,training_mse=float(np.mean([v['train'] for v in metrics.values()])),validation_mse=float(np.mean([v['validation'] for v in metrics.values()])))
            rows.append(row);log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(dict(stage='joint_bc',**row)),flush=True)
    optimizer.zero_grad(set_to_none=True)
    assert protected_hash(model.policy)==protected and not model.policy.optimizer.state and model.num_timesteps==model._n_updates==0
    result=dict(complete=True,tasks=list(TASKS),epochs=spec['epochs'],updates=updates,metrics=rows,
                samples_per_task_per_epoch=size,task_training_frames={t:len(d['split']['train']) for t,d in data.items()},
                task_validation_frames={t:len(d['split']['validation']) for t,d in data.items()},
                dataset_hashes={t:d['manifest_sha256'] for t,d in data.items()},critic_heads_and_log_std_unchanged=True,
                ppo_optimizer_empty=True,normalizer_task_balanced=True,normalizer_fit_only_training_demos=True,
                normalizer_effective_sample_weight=4*size,no_auxiliary_bc=True)
    (output/'bc_initialization.json').write_text(json.dumps(result,indent=2)+'\n')
    return result

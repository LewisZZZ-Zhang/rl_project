"""Train and evaluate single-task PPO with separate preliminary and formal protocols."""
import argparse
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import pickle
import random
import socket
import subprocess
import time
import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from .assets import ROOT, LIBERO_COMMIT, TASKS
from .formal import validate_config, file_sha256, evaluation_groups
from .env import DrawerEnv
from .vision import FrozenResNet, EncodedVecEnv, policy_kwargs


def write(path, data):
    """Publish a JSON record atomically so readers never see partial progress."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(path)


def policy_hash(model):
    """Hash all learned weights and buffers to verify evaluation does not learn."""
    h=hashlib.sha256()
    for key,tensor in model.policy.state_dict().items():
        h.update(key.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def environment_kwargs(config):
    """Share reward parameters exactly between training and evaluation."""
    return dict(task=config['task'],time_cost=config['time_cost'],alpha=config.get('alpha',1.),
        horizon=config['horizon'],reach_beta=config.get('reach_beta',0.),
        reach_scale=config.get('reach_scale_m',.10),shaping_gamma=config['ppo']['gamma'])


def make_env(config, index, output):
    """Construct one independently seeded worker with raw reward monitoring."""
    return Monitor(DrawerEnv(**environment_kwargs(config)),
                   filename=str(Path(output)/f'worker{index}'),info_keywords=('is_success','initial_state_id','progress')+
                       (('reach_distance','min_reach_distance') if config.get('reach_beta',0.) else ()))


def evaluate(model, norm, encoder, config, output):
    """Evaluate the registered IDs with frozen parameters/statistics and capture all videos."""
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    py_state=random.getstate();np_state=np.random.get_state();tr_state=torch.get_rng_state()
    cuda_state=torch.cuda.get_rng_state_all()
    initial_hash=policy_hash(model)
    norm_hash=hashlib.sha256(pickle.dumps(norm.obs_rms)).hexdigest()
    ids=config['evaluation_ids']
    assert ids==list(range(50 if config.get('phase')=='formal' else 30))
    np.random.seed(7)
    env=DrawerEnv(**environment_kwargs(config),evaluation=config.get('phase')=='formal')
    env.control.seed(7)
    model.policy.set_training_mode(False)
    started=time.time();rows=[]
    try:
        for sid in ids:
            obs,reset_info=env.reset(options={'initial_state_id':sid})
            writer=imageio.get_writer(output/f'state{sid:02d}.mp4',fps=20,codec='libx264',quality=6,ffmpeg_params=['-threads','1'])
            actions=[];states=[obs['state'].copy()];rewards=[];qs=[];ps=[]
            base_rewards=[];reach_rewards=[];distances=[];potentials=[reset_info.get('reach_potential',0.)]
            success=False;timeout=False
            try:
                writer.append_data(env.render())
                for step in range(1,config['horizon']+1):
                    normalized=norm.normalize_obs({k:v[None] for k,v in obs.items()})
                    features=encoder.encode(normalized)
                    action=model.predict(features,deterministic=True)[0][0]
                    obs,reward,success,timeout,info=env.step(action)
                    actions.append(action);states.append(obs['state'].copy());rewards.append(reward)
                    qs.append(info['q']);ps.append(info['progress'])
                    base_rewards.append(info['base_reward']);reach_rewards.append(info['reach_reward'])
                    distances.append(info.get('reach_distance',np.nan));potentials.append(info.get('shaping_next_potential',0.))
                    writer.append_data(env.render())
                    if success or timeout:
                        break
            finally:
                writer.close()
            # Every episode starts at progress zero; this catches sign and time-cost errors.
            assert abs(sum(base_rewards)-(config.get('alpha',1.)*ps[-1]-config['time_cost']*step))<1e-6
            assert np.allclose(rewards,np.array(base_rewards)+reach_rewards)
            extra={}
            if config.get('reach_beta',0.):
                gamma=config['ppo']['gamma'];beta=config['reach_beta']
                assert np.allclose(reach_rewards,beta*(gamma*np.array(potentials[1:])-potentials[:-1]))
                assert np.isclose(np.dot(gamma**np.arange(step),reach_rewards),beta*(-potentials[0]+gamma**step*potentials[-1]))
                extra=dict(base_reward=base_rewards,reach_reward=reach_rewards,reach_distance=distances,shaping_potential=potentials)
            np.savez_compressed(output/f'state{sid:02d}.npz',actions=actions,state=states,reward=rewards,q=qs,progress=ps,**extra)
            rows.append(dict(initial_state_id=sid,steps=step,success=bool(success),timeout=bool(timeout),
                             return_value=sum(rewards),final_progress=ps[-1],video=f'state{sid:02d}.mp4',trace=f'state{sid:02d}.npz',base_return=sum(base_rewards),reach_return=sum(reach_rewards)))
            result=dict(complete=len(rows)==len(ids),episodes=rows,planned_episodes=len(ids),completed_episodes=len(rows),
                successes=sum(x['success'] for x in rows),success_rate=sum(x['success'] for x in rows)/len(rows),
                mean_return=float(np.mean([x['return_value'] for x in rows])),steps=int(model.num_timesteps),
                elapsed_seconds=time.time()-started,scope='official IDs0..49; train pool0..29 and heldout30..49' if config.get('phase')=='formal' else 'training initial-state pool 0..29, not heldout',
                groups=evaluation_groups(rows),evaluation_ids=ids)
            write(output/'summary.json',result)
        assert policy_hash(model)==initial_hash,'Evaluation changed policy parameters'
        assert hashlib.sha256(pickle.dumps(norm.obs_rms)).hexdigest()==norm_hash,'Evaluation changed observation statistics'
        encoder.assert_frozen()
        result['frozen_policy_verified']=True;result['frozen_normalization_verified']=True
        result['policy_sha256']=initial_hash
        write(output/'summary.json',result)
        return result
    finally:
        env.close();random.setstate(py_state);np.random.set_state(np_state)
        torch.set_rng_state(tr_state);torch.cuda.set_rng_state_all(cuda_state)


class RecordedPPO(PPO):
    """Keep PPO unchanged and record metrics at their true post-update timestep."""
    def train(self):
        """Run the original update, then save its logged diagnostics once."""
        super().train()
        path=getattr(self,'diagnostics_path',None)
        if path:
            metrics={k:float(v) for k,v in self.logger.name_to_value.items() if k.startswith('train/')}
            if not all(np.isfinite(v) for v in metrics.values()):
                raise FloatingPointError('Nonfinite optimizer diagnostic')
            with Path(path).open('a') as stream:
                stream.write(json.dumps(dict(steps=int(self.num_timesteps),metrics=metrics))+'\n')


class ProgressCallback(BaseCallback):
    """Record episode outcomes and rollout progress without model-side polling."""
    def __init__(self, output, config, started):
        """Bind a single run's progress and append-only episode log."""
        super().__init__();self.output=Path(output);self.config=config;self.started=started;self.last_recovery_step=-1

    def _on_step(self):
        """Record monitored raw rewards and success counts before timeout bootstrapping."""
        for info in self.locals['infos']:
            if 'episode' in info:
                with (self.output/'episodes.jsonl').open('a') as stream:
                    stream.write(json.dumps({'steps':self.num_timesteps,**info['episode']})+'\n')
        return True

    def _on_rollout_start(self):
        """Retain two alternating post-update recovery checkpoints with commit markers."""
        step=int(self.model.num_timesteps)
        if step<=0 or step==self.last_recovery_step:
            return
        rollout=self.config['n_envs']*self.config['ppo']['n_steps']
        folder=self.output/'recovery'/f'slot{(step//rollout)%2}'
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'ready.json').unlink(missing_ok=True)
        self.model.save(folder/'model.zip')
        self.training_env.venv.save(folder/'normalization.pkl')
        write(folder/'ready.json',{'steps':step,'policy_sha256':policy_hash(self.model),'time':time.time()})
        self.last_recovery_step=step

    def _on_rollout_end(self):
        """Write one small heartbeat per rollout; assistant checks only every1800s."""
        write(self.output/'progress.json',dict(stage='training',pid=os.getpid(),steps=self.num_timesteps,
            target=self.config['total_timesteps'],elapsed_seconds=time.time()-self.started,updated=time.time()))


def train(config, output, probe=False):
    """Run complete PPO updates, evaluating only preregistered checkpoints."""
    validate_config(config, ROOT, probe=probe)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=True
    started=time.time()
    manifest=dict(config=config,host=socket.gethostname(),pid=os.getpid(),start_time=started,
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        libero_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'third_party/LIBERO',text=True).strip(),
        python_prefix=os.sys.prefix,versions={name:version(name) for name in ['torch','torchvision','stable-baselines3','numpy','mujoco','robosuite']},
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),egl_device=os.environ.get('MUJOCO_EGL_DEVICE_ID'),probe=probe)
    assert manifest['libero_commit']==LIBERO_COMMIT
    if config.get('phase')=='formal':
        benchmark=ROOT/'third_party/LIBERO/libero/libero'
        manifest['task_bddl_sha256']=file_sha256(benchmark/'bddl_files/libero_90'/f"{TASKS[config['task']]}.bddl")
        manifest['initial_states_sha256']=file_sha256(benchmark/'init_files/libero_90'/f"{TASKS[config['task']]}.pruned_init")
        manifest['protocol_sha256']=config['protocol_sha256']
    write(output/'manifest.json',manifest)
    encoder=FrozenResNet(batch_size=config.get('vision_batch_size',32))
    raw=SubprocVecEnv([partial(make_env,config,i,output) for i in range(config['n_envs'])],start_method='spawn')
    resume=ROOT/config['resume_from'] if config.get('resume_from') else None
    norm=(VecNormalize.load(resume/'normalization.pkl',raw) if resume else
          VecNormalize(raw,norm_obs=True,norm_reward=False,norm_obs_keys=['state'],clip_obs=10.))
    norm.training=True
    vec=EncodedVecEnv(norm,encoder)
    vec_closed=False
    try:
        model=(PPO.load(resume/'model.zip',env=vec,device='cuda') if resume else
               RecordedPPO('MultiInputPolicy',vec,seed=config['seed'],device='cuda',policy_kwargs=policy_kwargs(),verbose=1,**config['ppo']))
        model.diagnostics_path=str(output/'optimizer_updates.jsonl')
        initial_steps=int(model.num_timesteps)
        manifest['initial_policy_sha256']=policy_hash(model)
        if resume:
            marker=resume/'evaluation/summary.json' if (resume/'evaluation/summary.json').exists() else resume/'ready.json'
            prior=json.loads(marker.read_text())
            assert prior.get('complete',True) and prior['steps']==initial_steps and prior['policy_sha256']==policy_hash(model)
            manifest['resumed_from']=str(resume)
            manifest['resumed_steps']=initial_steps
            manifest['recovery_note']='Optimizer and normalization restored; simulator/RNG restart is not bitwise continuation'
            assert config['evaluation_steps'][0]>initial_steps
        count=sum(p.numel() for p in model.policy.parameters())
        assert count==793871,(count,'trainable architecture mismatch')
        manifest['trainable_parameters']=count
        manifest['frozen_backbone_parameters']=sum(p.numel() for p in encoder.network.parameters())
        write(output/'manifest.json',manifest)
        model.set_logger(configure(str(output),['stdout','csv']))
        callback=ProgressCallback(output,config,started)
        checkpoints=config['evaluation_steps'] if not probe else [config['total_timesteps']]
        results=[]
        if resume:
            previous_run=resume.parent.parent if resume.parent.name=='recovery' else resume.parent
            for prior_path in sorted(previous_run.glob('step*/evaluation/summary.json')):
                prior=json.loads(prior_path.read_text())
                if prior['complete'] and prior['steps']<=initial_steps:
                    results.append(prior)
            results.sort(key=lambda x:x['steps'])
        for step in checkpoints:
            model.learn(total_timesteps=step-model.num_timesteps,reset_num_timesteps=False,callback=callback,log_interval=1)
            assert model.num_timesteps==step
            encoder.assert_frozen()
            folder=output/f'step{step}';folder.mkdir()
            model.save(folder/'model.zip');norm.save(folder/'normalization.pkl')
            if not probe and config.get('phase')!='formal':
                write(output/'progress.json',dict(stage='evaluation',steps=step,pid=os.getpid(),updated=time.time()))
                result=evaluate(model,norm,encoder,config,folder/'evaluation');results.append(result)
                # Practical early-stop criterion; two checkpoints, not a single lucky score.
                if config.get('baseline') and len(results)>=2 and all(x['successes']==30 for x in results[-2:]):
                    break
        training_seconds=time.time()-started
        if config.get('phase')=='formal' and not probe:
            assert model.num_timesteps==config['total_timesteps']
            write(output/'training_complete.json',dict(steps=int(model.num_timesteps),elapsed_seconds=training_seconds,
                checkpoints=checkpoints,policy_sha256=policy_hash(model)))
            vec.close();vec_closed=True
            # Release training simulators before serial, independent checkpoint evaluations.
            for step in checkpoints:
                folder=output/f'step{step}'
                checkpoint_model=PPO.load(folder/'model.zip',device='cuda')
                with (folder/'normalization.pkl').open('rb') as stream:
                    checkpoint_norm=pickle.load(stream)
                checkpoint_norm.training=False
                write(output/'progress.json',dict(stage='evaluation',steps=step,training_steps=config['total_timesteps'],pid=os.getpid(),updated=time.time()))
                result=evaluate(checkpoint_model,checkpoint_norm,encoder,config,folder/'evaluation');results.append(result)
                del checkpoint_model,checkpoint_norm
        elapsed=time.time()-started
        write(output/'complete.json',dict(steps=int(model.num_timesteps),elapsed_seconds=elapsed,training_seconds=training_seconds,
            steps_per_second=(model.num_timesteps-initial_steps)/elapsed,resumed_steps=initial_steps,peak_cuda_allocated=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved=torch.cuda.max_memory_reserved(),evaluations=[{'steps':x['steps'],'successes':x['successes']} for x in results],
            early_stop_reason='two consecutive 30/30 checkpoints' if model.num_timesteps<config['total_timesteps'] else None,
            probe=probe,policy_sha256=policy_hash(model)))
        write(output/'progress.json',dict(stage='complete',steps=int(model.num_timesteps),pid=os.getpid(),updated=time.time()))
    finally:
        if not vec_closed:vec.close()


def main():
    """Load one explicit configuration and preserve failures for diagnosis."""
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path);parser.add_argument('--probe',action='store_true')
    args=parser.parse_args();config=json.loads(args.config.read_text())
    validate_config(config, ROOT, probe=args.probe)
    rollout=config['n_envs']*config['ppo']['n_steps']
    assert rollout%config['ppo']['batch_size']==0
    assert all(step%rollout==0 for step in config['evaluation_steps'])
    try:
        train(config,args.output,args.probe)
    except Exception as exc:
        if args.output.exists():
            write(args.output/'failure.json',dict(type=type(exc).__name__,message=str(exc),time=time.time()))
        raise


if __name__=='__main__':
    main()

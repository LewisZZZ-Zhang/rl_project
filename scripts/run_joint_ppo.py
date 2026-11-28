"""Train one native-reward PPO policy on four simultaneous LIBERO tasks."""

import argparse
from collections import defaultdict, deque
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from rl_project.joint_rollout import JointDictRolloutBuffer
from rl_project.multimodal_encoder import MultimodalVecObservations, SIGLIP_REVISION
from rl_project.multimodal_policy import policy_kwargs, parameter_counts
from rl_project.paths import ROOT
from rl_project.report_native_env import task_spec
from run_report_ppo import make_encoder, make_environment, evaluate, configure_computation, write, sha

TASKS = ['T1', 'T2', 'T3', 'T4']


def validate(config, engineering=False):
    """Reject single-task recipes, unequal budgets and incomplete evaluations."""
    if config['training_scope'] != 'joint_four_task_shared_weights' or config['tasks'] != TASKS:
        raise ValueError('Only the registered four-task shared-policy protocol is supported')
    if not engineering and not config['launch_allowed']:
        raise ValueError('Research launch requires a registered engineering gate')
    if config['n_envs'] != 4*config['envs_per_task'] or config['total_timesteps'] != 4*config['timesteps_per_task']:
        raise ValueError('All four tasks require equal environment and interaction budgets')
    rollout = config['n_envs']*config['ppo']['n_steps']
    if (config['ppo']['batch_size'] % 4 or rollout % config['ppo']['batch_size']
            or config['total_timesteps'] % rollout
            or any(step <= 0 or step >= config['total_timesteps'] or step % rollout for step in config['evaluation_steps'])):
        raise ValueError('Budgets/checkpoints/minibatches must align with full balanced rollouts')
    if config['minibatch_task_counts'] != {t:config['ppo']['batch_size']//4 for t in TASKS}:
        raise ValueError('Incorrect declared task balance')
    e=config['evaluation']
    if (e['initial_states'] != list(range(50)) or e['repeat_count'] != 1
            or e['episodes_per_task'] != 50 or e['episodes_per_checkpoint'] != 200
            or not e['same_checkpoint_required']):
        raise ValueError('Require the same checkpoint on four tasks, each official50 once')
    if config['auxiliary_bc'] or config['reward'] != 'libero_native':
        raise ValueError('Native rewards and PPO-only updates are required')
    if config['initialization'] not in ('random','bc'):
        raise ValueError('Unknown initialization')
    if config['initialization']=='random' and config['freeze_state_normalization']:
        raise ValueError('A frozen normalizer requires registered joint BC training statistics')
    if not engineering:
        gate_path=ROOT/config['verified_engineering_gate']
        gate=json.loads(gate_path.read_text())
        if (sha(gate_path)!=config['engineering_gate_sha256'] or not gate['passed']
                or gate['n_envs']!=config['n_envs'] or gate['batch_size']!=config['ppo']['batch_size']):
            raise ValueError('Missing or mismatched real joint engineering gate')
        if config['initialization']=='bc' and not gate.get('joint_bc_handoff_verified'):
            raise ValueError('Joint BC requires its own real demonstration-to-PPO gate')
        for name,digest in gate['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('Joint implementation changed after engineering gate')


def policy_digest(policy):
    """Fingerprint parameter contents rather than zip metadata."""
    digest=hashlib.sha256()
    for name,value in sorted(policy.state_dict().items()):
        digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def evaluate_four(model,norm,encoder,config,folder,model_path,norm_path,final=False):
    """Evaluate all four tasks using the same unchanged checkpoint and normalizer."""
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
    before=policy_digest(model.policy)
    rms=norm.obs_rms['state'];snapshot=(rms.count,rms.mean.copy(),rms.var.copy())
    hashes=dict(model_sha256=sha(model_path),normalization_sha256=sha(norm_path),policy_tensor_sha256=before)
    result=dict(complete=False,steps=model.num_timesteps,steps_per_task=model.num_timesteps//4,
                model=str(Path(model_path).relative_to(folder.parent)),
                normalization=str(Path(norm_path).relative_to(folder.parent)),tasks={},**hashes)
    for task in TASKS:
        write(folder.parent/'progress.json',dict(running=True,stage='joint_evaluation',task=task,
                                               steps=model.num_timesteps,pid=os.getpid()))
        evaluated=evaluate(model,norm,encoder,task,config['horizon'],folder/task,
                           list(range(50)),list(range(50)) if final else [30,31,32],config['evaluation_seed'],
                           scope='joint shared policy; official50 includes RL training states')
        if evaluated['completed_episodes']!=50 or not evaluated['complete']:
            raise AssertionError('Partial evaluation cannot be a joint result')
        result['tasks'][task]=dict(successes=evaluated['successes'],episodes=50,
                                  success_rate=evaluated['success_rate'],summary=f'{task}/summary.json',**hashes)
        write(folder/'joint_summary.json',result)
    assert policy_digest(model.policy)==before
    assert rms.count==snapshot[0] and np.array_equal(rms.mean,snapshot[1]) and np.array_equal(rms.var,snapshot[2])
    assert sha(model_path)==hashes['model_sha256'] and sha(norm_path)==hashes['normalization_sha256']
    rates=[result['tasks'][t]['success_rate'] for t in TASKS]
    result.update(complete=True,macro_success_rate=float(np.mean(rates)),worst_task_success_rate=min(rates),
                  same_weights_and_normalizer_verified=True)
    write(folder/'joint_summary.json',result)
    return result


class JointCallback(BaseCallback):
    """Record task-scoped training statistics and common post-update checkpoints."""

    def __init__(self,output,config,norm,encoder,env_tasks):
        """Bind one learner to every task; no task-specific policy instances."""
        super().__init__();self.output=Path(output);self.config=config;self.norm=norm;self.encoder=encoder
        self.env_tasks=env_tasks;self.retained=set();self.recent=defaultdict(lambda:deque(maxlen=100));self.started=time.time()

    def _on_step(self):
        """Attach the immutable environment-slot task to monitored native episodes."""
        with (self.output/'episodes.jsonl').open('a') as stream:
            for i,info in enumerate(self.locals['infos']):
                if 'episode' in info:
                    row=dict(step=self.num_timesteps,task=self.env_tasks[i],env_slot=i,**info['episode'])
                    stream.write(json.dumps(row)+'\n');self.recent[self.env_tasks[i]].append(row)
        return True

    def _on_rollout_end(self):
        """Log each task separately, retaining a global environment-step axis."""
        for task,episodes in self.recent.items():
            self.logger.record(f'joint/{task}/training_success',np.mean([x['is_success'] for x in episodes]))
            self.logger.record(f'joint/{task}/episode_length',np.mean([x['l'] for x in episodes]))
        write(self.output/'progress.json',dict(running=True,stage='training',pid=os.getpid(),
              steps=self.num_timesteps,steps_per_task=self.num_timesteps//4,target=self.config['total_timesteps'],
              elapsed_seconds=time.time()-self.started,recorded_at=time.time()))

    def _on_rollout_start(self):
        """Freeze one checkpoint, then evaluate that same model on all four tasks."""
        step=self.model.num_timesteps
        if step in self.config['evaluation_steps'] and step not in self.retained:
            folder=self.output/f'step{step}';folder.mkdir(exist_ok=False)
            self.model.save(folder/'model.zip');self.norm.save(folder/'normalization.pkl')
            evaluate_four(self.model,self.norm,self.encoder,self.config,folder/'evaluation',
                          folder/'model.zip',folder/'normalization.pkl')
            self.retained.add(step)


def train(config,output,engineering=False):
    """Run joint PPO or a clearly isolated short engineering update check."""
    validate(config,engineering)
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2);computation=configure_computation(config);started=time.time()
    encoder=make_encoder('cuda');specs={t:task_spec(t) for t in TASKS}
    env_tasks=[t for t in TASKS for _ in range(config['envs_per_task'])]
    instructions=[specs[t]['instruction'] for t in env_tasks]
    for text in instructions:encoder.encode_instruction(text)
    raw=SubprocVecEnv([partial(make_environment,t,config['horizon']) for t in env_tasks],start_method='spawn')
    norm=VecNormalize(raw,norm_obs_keys=['state'],norm_reward=False,gamma=config['ppo']['gamma'])
    env=MultimodalVecObservations(norm,encoder,instructions)
    try:
        model=PPO('MultiInputPolicy',env,policy_kwargs=policy_kwargs(),seed=config['seed'],device='cuda',verbose=1,
                  rollout_buffer_class=JointDictRolloutBuffer,rollout_buffer_kwargs=dict(env_tasks=env_tasks),**config['ppo'])
        model.set_logger(configure(str(output/'logs'),['stdout','csv']))
        if config['initialization']=='bc':
            from rl_project.joint_bc import initialize_joint_actor
            write(output/'progress.json',dict(running=True,stage='joint_bc',pid=os.getpid(),steps=0))
            bc=initialize_joint_actor(model,norm,config['bc'],output,config['seed'])
        else:bc=None
        with torch.no_grad():model.policy.log_std.fill_(np.log(config['initial_action_std']))
        norm.training=not config['freeze_state_normalization']
        source_names=['scripts/run_joint_ppo.py','src/rl_project/joint_rollout.py','src/rl_project/multimodal_encoder.py',
                      'src/rl_project/multimodal_policy.py','src/rl_project/report_native_env.py','scripts/run_report_ppo.py']
        if bc is not None:
            source_names.extend(['src/rl_project/joint_bc.py','src/rl_project/multimodal_bc.py'])
        sources={name:sha(ROOT/name) for name in source_names}
        protocol=dict(config,engineering_only=engineering,computation_policy=computation,env_tasks=env_tasks,
                      tasks_metadata={t:dict(instruction=s['instruction'],bddl_sha256=sha(s['bddl']),
                                            init_states_sha256=sha(s['init_states'])) for t,s in specs.items()},
                      bc_initialization=bc,model_parameters=parameter_counts(model.policy),siglip_revision=SIGLIP_REVISION,
                      source_sha256=sources,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                      conda_prefix=os.environ.get('CONDA_PREFIX'),gpu_name=torch.cuda.get_device_name(0),
                      cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),train_initial_states=list(range(30)))
        write(output/'protocol.json',protocol)
        before=policy_digest(model.policy)
        model.save(output/'initial_model.zip');norm.save(output/'initial_normalization.pkl')
        if not engineering:
            evaluate_four(model,norm,encoder,config,output/'initial_evaluation',output/'initial_model.zip',output/'initial_normalization.pkl')
        callback=JointCallback(output,config,norm,encoder,env_tasks)
        model.learn(config['total_timesteps'],callback=callback)
        assert model.num_timesteps==config['total_timesteps'] and model.rollout_buffer.sampled_batches>0
        encoder.assert_frozen()
        model.save(output/'final_model.zip');norm.save(output/'final_normalization.pkl')
        if engineering:
            buf=model.rollout_buffer
            for i,text in enumerate(instructions):
                language,mask=encoder.encode_instruction(text)
                start=i*config['ppo']['n_steps'];end=start+config['ppo']['n_steps']
                np.testing.assert_array_equal(buf.observations['language'][start:end],np.broadcast_to(language,(end-start,*language.shape)))
                np.testing.assert_array_equal(buf.observations['language_mask'][start:end],np.broadcast_to(mask,(end-start,*mask.shape)))
            assert before!=policy_digest(model.policy)
            obs={key:value[:1] for key,value in buf.observations.items()}
            restored=PPO.load(output/'final_model.zip',device='cuda')
            np.testing.assert_allclose(model.predict(obs,deterministic=True)[0],restored.predict(obs,deterministic=True)[0],rtol=0,atol=1e-6)
            del restored
            gate=dict(passed=True,engineering_only=True,n_envs=config['n_envs'],batch_size=config['ppo']['batch_size'],
                      actual_transitions=model.num_timesteps,ppo_updates=model._n_updates,
                      balanced_minibatch_counts=buf.last_batch_task_counts,language_alignment_verified=True,
                      reload_actions_match=True,shared_policy_updated=True,source_sha256=sources,
                      joint_bc_handoff_verified=bool(bc and bc['complete'] and bc['ppo_optimizer_empty']
                                                    and bc['critic_heads_and_log_std_unchanged']),
                      cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),experiment_success_rate=None)
            write(output/'gate.json',gate)
        else:
            final=evaluate_four(model,norm,encoder,config,output/'evaluation_official50',output/'final_model.zip',output/'final_normalization.pkl',final=True)
            write(output/'result.json',dict(complete=True,experiment_id=config['experiment_id'],seed=config['seed'],
                  steps=model.num_timesteps,steps_per_task=model.num_timesteps//4,final=final,
                  elapsed_seconds=time.time()-started,source_sha256=sources))
        write(output/'progress.json',dict(running=False,stage='complete',complete=True,steps=model.num_timesteps))
    except BaseException as exc:
        write(output/'error.json',dict(error=repr(exc),pid=os.getpid(),time=time.time()));raise
    finally:env.close()


def main():
    """Require an explicit configuration and unique output directory."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--engineering',action='store_true')
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.engineering:
        config.update(total_timesteps=512,timesteps_per_task=128,horizon=8,evaluation_steps=[])
        config['ppo'].update(n_steps=16,n_epochs=2)
        if config['initialization']=='bc':
            config['bc']['epochs']=1
    train(config,args.output,args.engineering)


if __name__=='__main__':main()

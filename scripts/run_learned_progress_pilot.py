"""Small PPO pilot: frozen VFE signed progress, official BC initialization."""
import argparse
import copy
import csv
import hashlib
import os
from functools import partial
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv,DummyVecEnv,VecNormalize
from rl_project.paths import ROOT
from rl_project.frozen_bc_inputs import Raw224SpaceEnv,sha,make_encoder
from rl_project.learned_progress_env import FixedHorizonProgressEnv,FrozenVFEClient,SharedProgressVecEnv,CHECKPOINT,progress_transition

INITIAL=ROOT/'outputs/official_bc_shared_rl224_seed901'


def write(path,data):path.write_text(json.dumps(data,indent=2)+'\n')


def parity(client):
    directory=ROOT/'outputs/vfe_shared_rl224_diagnostics_v2'
    data=torch.load(directory/'ppo_state30.pt',map_location='cpu',weights_only=True,mmap=True)
    expected=[float(x['predicted_progress']) for x in csv.DictReader((directory/'evaluation/predictions.csv').open()) if x['episode']=='ppo_state30'][:8]
    reference_path=os.environ.get('RL_VFE_INFERENCE_REFERENCE')
    reference=None
    if reference_path:
        reference=json.loads(Path(reference_path).read_text())
        assert reference['checkpoint_sha256']==client.ready['checkpoint_sha256']==sha(CHECKPOINT)
        assert reference['input_sha256']==sha(directory/'ppo_state30.pt')
        assert reference['worker_sha256']==sha(ROOT/'scripts/vfe_reward_worker.py')
        assert reference['frame_indices']==list(range(8)) and reference['gradient_updates']==0 and reference['repeat_exact']
        assert reference['gpu']==torch.cuda.get_device_name(0) and reference['torch']==torch.__version__
        expected=reference['predictions']
    actual=client.predict(data['tokens'][:8],data['state'][:8].numpy())
    error=float(np.max(np.abs(actual-np.asarray(expected))))
    if error>1e-6:raise ValueError(f'Online worker and fixed offline VFE differ: {error}')
    # A terminal observation must take precedence over an auto-reset observation.
    reward,new,ending=progress_transition(np.array([.2,.4],np.float32),np.array([.1,.5],np.float32),
        np.array([True,False]),{0:np.float32(.8)})
    assert np.allclose(reward,[.6,.1]) and np.allclose(new,[.1,.5]) and np.allclose(ending,[.8,.5])
    return dict(inference_reference_sha256=sha(Path(reference_path)) if reference_path else None,
        historical_hardware_difference=reference['max_historical_abs_difference'] if reference else None,offline_online_max_abs_difference=error,auto_reset_reward_case_passed=True)


def reset_parity():
    from rl_project.siglip_resolution import Native224LadderEnv
    reference=Native224LadderEnv('place_bowl','train',3,True)
    candidate=FixedHorizonProgressEnv(horizon=3)
    try:
        old,_=reference.reset(seed=991,options={'initial_state_id':0})
        new,_=candidate.reset(seed=991,options={'initial_state_id':0})
        for index in range(4):
            assert all(np.array_equal(old[k],new[k]) for k in old)
            assert np.array_equal(reference.native.sim.get_state().flatten(),candidate.native.sim.get_state().flatten())
            if index==3:break
            old,*_=reference.step(np.zeros(7,np.float32))
            new,reward,terminated,truncated,info=candidate.step(np.zeros(7,np.float32))
            assert reward==0 and terminated==(index==2) and not truncated and info=={}
        return dict(reset_and_step_observations_bitwise_equal=True,fixed_terminal_semantics_passed=True)
    finally:reference.close();candidate.close()


class Checkpoints(BaseCallback):
    def __init__(self,out,environment,optimizer_steps):
        super().__init__();self.out=out;self.environment=environment;self.optimizer_steps=optimizer_steps

    def _on_step(self):
        if self.num_timesteps==10240:
            self.model.save(self.out/'step10240_preupdate.zip')
            write(self.out/'step10240_metadata.json',dict(step=10240,timing='Before the update using the just-completed rollout',optimizer_steps=self.optimizer_steps[0]))
        return True

    def _on_rollout_end(self):
        if not (self.out/'initial_rollout.json').exists():
            buffer=self.model.rollout_buffer
            digest=hashlib.sha256()
            arrays={**buffer.observations,'actions':buffer.actions,'episode_starts':buffer.episode_starts,'values':buffer.values}
            for key,value in sorted(arrays.items()):
                digest.update(key.encode());digest.update(str(value.shape).encode());digest.update(value.tobytes())
            write(self.out/'initial_rollout.json',dict(nonreward_sha256=digest.hexdigest(),transitions=self.num_timesteps))
        row=dict(transitions=self.num_timesteps,completed_episodes=len(self.environment.episodes),
            optimizer_steps_before_rollout_update=self.optimizer_steps[0],time=time.time())
        with (self.out/'rollouts.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
        write(self.out/'episode_rewards.json',self.environment.episodes)
        print(json.dumps(row),flush=True)


def train(out,smoke,detach_critic=False,completion_checkpoint=None,reference_coefficient=None,reward_kind="vfe",official_success=False):
    assert reward_kind in ('vfe','handcrafted')
    if reward_kind=='handcrafted':assert completion_checkpoint is None and reference_coefficient is None and detach_critic
    out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(2)
    baseline=json.loads((INITIAL/'training.json').read_text())
    assert baseline['complete'] and not baseline['engineering_only']
    assert sha(INITIAL/'bc_model.zip')==baseline['model_sha256'] and sha(INITIAL/'bc_vecnormalize.pkl')==baseline['norm_sha256']
    config=dict(seed=901,engineering_only=smoke,envs=2 if smoke else 4,horizon=3 if smoke else 250,
        detach_critic_from_shared_features=detach_critic,
        critic_policy_sha256=sha(ROOT/'src/rl_project/critic_detached_policy.py') if detach_critic else None,
        steps=16 if smoke else 20480,n_steps=4 if smoke else 256,batch_size=4 if smoke else 256,
        n_epochs=2 if smoke else 10,gamma=1.,gae_lambda=.95,learning_rate=3e-5,target_kl=.02,
        reward='signed p(next_observation)-p(current_observation), including nonzero terminal progress',
        terminal='fixed horizon: terminated=True, truncated=False; no bootstrap; no success early stopping',
        normalization='BC state RMS frozen; VFE receives raw8 state; no reward normalization or clipping',
        initialization=str(INITIAL.relative_to(ROOT)),initial_model_sha256=baseline['model_sha256'],
        initial_norm_sha256=baseline['norm_sha256'],vfe_checkpoint_sha256=sha(CHECKPOINT),
        initial_state_ids=list(range(30)),validation_initial_state_ids=list(range(30,40)),
        checkpoint_selection='fixed final; intermediate checkpoint for visualization only',
        script_sha256=sha(__file__),environment_sha256=sha(ROOT/'src/rl_project/learned_progress_env.py'),
        worker_sha256=sha(ROOT/'scripts/vfe_reward_worker.py'),project_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        limitations=['single-seed exploratory pilot','VFE estimates temporal progress, not calibrated completion',
            'BC-only comparison does not control extra optimizer work; no claim over matched continued BC yet'])
    if completion_checkpoint is not None:
        completion_checkpoint=Path(completion_checkpoint).resolve()
        config.update(reward_kind='learned_completion',reward='signed C(next)-C(current), no clipping, including nonzero terminal score',
            completion_checkpoint=str(completion_checkpoint.relative_to(ROOT)),completion_checkpoint_sha256=sha(completion_checkpoint),
            completion_module_sha256=sha(ROOT/'src/rl_project/learned_completion_env.py'),
            inference_reference_sha256=sha(completion_checkpoint.parent/'inference_reference.json'),
            vfe_checkpoint_sha256=None,worker_sha256=None,
            normalization='BC state RMS frozen; completion scorer receives raw8 state with its own frozen training statistics; rewards unnormalized',
            limitations=['single-seed exploratory diagnostic','Completion classifier has known false positives/negatives and is not calibrated',
                'PPO uses continuous scores, not thresholded labels; endpoint sum equals C(T)-C(0)',
                'This diagnostic head uses frozen RL features directly, not the original RECAP/Gemma progress output',
                'Same20,480 interactions as critic-detached progress pilot; actual optimizer steps may differ'])
    if reference_coefficient is not None:
        assert reference_coefficient in (0.,.1)
        config.update(bc_reference_kl_coefficient=reference_coefficient,bc_reference_checkpoint_sha256=baseline['model_sha256'] if reference_coefficient else None,
            reference_kl_module_sha256=sha(ROOT/'src/rl_project/ppo_reference_kl.py'),
            auxiliary_train_module_sha256=sha(ROOT/'src/rl_project/ppo_aux_bc.py'),
            reference_constraint='Add coefficient * KL(current Gaussian || fixed official BC) to loss on the same rollout minibatch; rewards unchanged')
    if reward_kind=='handcrafted':
        config.update(reward_kind='handcrafted',reward='native_reward + 0.99*Phi(next)* - Phi(current); Phi(next)*=0 at the common true terminal',
            vfe_checkpoint_sha256=None,worker_sha256=None,
            handcrafted_environment_sha256=sha(ROOT/'src/rl_project/matched_reward_env.py'),
            handcrafted_potential_sha256=sha(ROOT/'src/rl_project/grasp_pose_reward.py'),
            handcrafted_weights_sha256=sha(ROOT/'src/rl_project/grasp_clearance_reward.py'),
            handcrafted_transition_sha256=sha(ROOT/'src/rl_project/reward_train.py'),
            limitations=['single-seed short-budget reward-function ablation',
                'Whole reward functions differ, including scale, native success bonus and endpoint convention',
                'Original handcrafted formula evaluated under the common finite-horizon protocol, not a replay of historical M18'])
    if official_success:
        assert completion_checkpoint is None and reference_coefficient is None
        config.update(official_success=True,horizon=3 if smoke else 400,
            terminal='LIBERO native done is success; success terminates, 400-step timeout truncates with critic bootstrap',
            validation_initial_state_ids=list(range(50)),
            evaluation_seed=7,settling_steps=10,settling_action=[0.]*6+[-1.],
            environment_sha256=sha(ROOT/'src/rl_project/official_success_env.py'),
            shared_wrapper_sha256=sha(ROOT/'src/rl_project/learned_progress_env.py'),
            reward_kind=reward_kind,
            limitations=['single training seed; 50 official benchmark initial states include training states',
                'Whole reward functions differ, not only the progress estimator',
                'Native224 shared vision retained; not pi0 visual preprocessing or pi0 policy',
                'Both arms now receive native success through episode termination'])
        if reward_kind=='handcrafted':config['reward']='native_reward + 0.99*Phi(next)* - Phi(current); zero Phi only at successful true terminals, not timeouts'
        import sys
        config['python_executable']=sys.executable
        config['python_prefix']=sys.prefix
        config['vfe_python']=os.environ['RL_VFE_PYTHON']
        assert sys.prefix==sys.base_prefix and not (Path(sys.prefix)/'pyvenv.cfg').exists()
    if os.environ.get('RL_VFE_INFERENCE_REFERENCE'):

        config['inference_reference']=dict(path=os.environ['RL_VFE_INFERENCE_REFERENCE'],
            sha256=sha(Path(os.environ['RL_VFE_INFERENCE_REFERENCE'])))
    write(out/'protocol.json',config)
    client=env=raw=reference=None
    try:
        if reward_kind=='handcrafted':
            checks=dict(handcrafted_reward='legacy_v3_on_official_success' if official_success else 'legacy_v3_on_common_fixed_horizon',no_learned_scorer=True)
            wrapper=partial(SharedProgressVecEnv,use_environment_reward=True)
        elif completion_checkpoint is None:
            client=FrozenVFEClient(out/'vfe_worker.log');assert client.ready['checkpoint_sha256']==config['vfe_checkpoint_sha256']
            checks=parity(client);wrapper=SharedProgressVecEnv
        else:
            from rl_project.learned_completion_env import FrozenCompletionScore,SharedCompletionVecEnv,completion_parity
            client=FrozenCompletionScore(completion_checkpoint)
            assert client.ready['checkpoint_sha256']==config['completion_checkpoint_sha256']
            checks=completion_parity(client);wrapper=SharedCompletionVecEnv
        if smoke and not official_success:checks.update(reset_parity())
        write(out/'inference_preflight.json',checks)
        environment_class=FixedHorizonProgressEnv
        if reward_kind=='handcrafted':
            from rl_project.matched_reward_env import HandcraftedFixedHorizonEnv
            environment_class=HandcraftedFixedHorizonEnv
        if official_success:
            from rl_project.official_success_env import OfficialSuccessEnv,OfficialHandcraftedEnv
            environment_class=OfficialHandcraftedEnv if reward_kind=='handcrafted' else OfficialSuccessEnv
            wrapper=partial(SharedProgressVecEnv,use_environment_reward=reward_kind=='handcrafted',allow_timeouts=True)
        raw=SubprocVecEnv([partial(environment_class,horizon=config['horizon']) for _ in range(config['envs'])],start_method='spawn')
        shaped=wrapper(raw,client)
        reference=VecNormalize.load(INITIAL/'bc_vecnormalize.pkl',DummyVecEnv([Raw224SpaceEnv]))
        env=VecNormalize(shaped,norm_obs_keys=['state'],norm_reward=False,gamma=1.,clip_obs=reference.clip_obs,epsilon=reference.epsilon)
        env.obs_rms=copy.deepcopy(reference.obs_rms);env.training=False
        before_count=float(env.obs_rms['state'].count)
        custom_objects=None
        if detach_critic:
            from rl_project.critic_detached_policy import CriticDetachedPolicy
            custom_objects={'policy_class':CriticDetachedPolicy}
        algorithm=PPO
        if reference_coefficient is not None:
            from rl_project.ppo_reference_kl import ReferenceKLPPO
            algorithm=ReferenceKLPPO
        model=algorithm.load(INITIAL/'bc_model.zip',env=env,device='cuda',seed=901,gamma=1.,custom_objects=custom_objects,
            n_steps=config['n_steps'],batch_size=config['batch_size'],n_epochs=config['n_epochs'],learning_rate=3e-5)
        if reference_coefficient is not None:
            model.configure_reference(reference_coefficient,checkpoint=INITIAL/'bc_model.zip' if reference_coefficient else None,
                log_path=out/'reference_kl.jsonl' if reference_coefficient else None)
        from rl_project.bc_initialize import tensor_hash
        write(out/'initial_policy.json',dict(policy_tensor_sha256=tensor_hash(model.policy.state_dict()),
            normalization_sha256=sha(INITIAL/'bc_vecnormalize.pkl'),optimizer_empty=not bool(model.policy.optimizer.state)))
        assert model.num_timesteps==0 and model._n_updates==0 and not model.policy.optimizer.state
        assert model.rollout_buffer.gamma==1. and not env.norm_reward and not env.training
        model.set_logger(configure(str(out/'logs'),['csv','json']))
        optimizer_steps=[0];original_step=model.policy.optimizer.step
        def tracked_step(*args,**kwargs):
            result=original_step(*args,**kwargs);optimizer_steps[0]+=1;return result
        model.policy.optimizer.step=tracked_step
        started=time.time()
        model.learn(total_timesteps=config['steps'],callback=Checkpoints(out,shaped,optimizer_steps),reset_num_timesteps=True)
        elapsed=time.time()-started
        model.logger.dump(step=model.num_timesteps)
        assert model.num_timesteps==config['steps']==shaped.transitions
        assert float(env.obs_rms['state'].count)==before_count
        assert shaped.episodes and all(0<row['length']<=config['horizon'] if official_success else row['length']==config['horizon'] for row in shaped.episodes)
        model.save(out/'final_model.zip')
        shutil.copy2(INITIAL/'bc_vecnormalize.pkl',out/'fixed_raw_vecnormalize.pkl')
        write(out/'episode_rewards.json',shaped.episodes)
        result=dict(complete=True,engineering_only=smoke,transitions=model.num_timesteps,optimizer_steps=optimizer_steps[0],
            elapsed_seconds=elapsed,completed_episodes=len(shaped.episodes),maximum_telescope_error=shaped.maximum_telescope_error,
            final_action_std=model.policy.log_std.detach().exp().cpu().tolist(),
            frozen_state_rms_count=before_count,final_model_sha256=sha(out/'final_model.zip'),
            parent_peak_gpu_bytes=torch.cuda.max_memory_allocated(),**checks)
        env.close();env=None;raw=None
        if client is not None:
            scorer_key='vfe_worker' if completion_checkpoint is None else 'completion_scorer'
            result[scorer_key]=client.close();client=None
            assert result[scorer_key]['checkpoint_unchanged'] and result[scorer_key]['gradient_updates']==0
        if reward_kind=='handcrafted':result['maximum_telescope_error']=None
        if reference_coefficient is not None:
            result['bc_reference_kl']=model.close_reference()
            if reference_coefficient>0:assert result['bc_reference_kl']['reference_minibatches']==optimizer_steps[0]
        write(out/'training.json',result);print(json.dumps(result),flush=True)
    finally:
        for resource in [env if env is not None else raw,reference,client]:
            if resource is None:continue
            try:resource.close()
            except Exception as error:
                print('Cleanup error:',repr(error),flush=True)
                for process in getattr(resource,'processes',[]):
                    if process.is_alive():process.terminate()
                    process.join(timeout=5)


def evaluate(out):
    import imageio.v2 as imageio
    from PIL import Image,ImageDraw
    from rl_project.siglip_resolution import Native224LadderEnv
    result=json.loads((out/'training.json').read_text());assert result['complete'] and not result['engineering_only']
    assert sha(out/'final_model.zip')==result['final_model_sha256']
    protocol=json.loads((out/'protocol.json').read_text())
    video_label='Learned-completion PPO' if protocol.get('reward_kind')=='learned_completion' else 'Learned-progress PPO'
    if protocol.get('reward_kind')=='handcrafted':video_label='Handcrafted-reward PPO'
    if protocol.get('bc_reference_kl_coefficient',0)>0:video_label='BC-KL completion PPO'
    target=out/'evaluation';target.mkdir(exist_ok=False);torch.set_num_threads(2)
    encoder=make_encoder();raw=Native224LadderEnv('place_bowl','validation',250,True)
    norm=VecNormalize.load(out/'fixed_raw_vecnormalize.pkl',DummyVecEnv([lambda:raw]));norm.training=False;norm.norm_reward=False
    model=PPO.load(out/'final_model.zip',device='cuda');rows=[]
    try:
      for sid in range(30,40):
        obs,_=raw.reset(seed=10000+sid-30,options={'initial_state_id':sid});actions=[];states=[];success=[];simstates=[]
        with imageio.get_writer(target/f'state{sid}.mp4',fps=20) as writer:
          for step in range(251):
            states.append(obs['state'].copy());simstates.append(raw.native.sim.get_state().flatten().copy());success.append(bool(raw.control.check_success()))
            canvas=Image.new('RGB',(448,256),'white');draw=ImageDraw.Draw(canvas)
            draw.text((6,6),f'{video_label} | state{sid} | step{step} | success {success[-1]}',fill='black')
            for i,key in enumerate(['agentview','wrist']):canvas.paste(Image.fromarray(obs[key].transpose(1,2,0)),(224*i,32))
            writer.append_data(np.asarray(canvas))
            if step==250:break
            features=encoder.encode_observations(norm.normalize_obs({k:v[None] for k,v in obs.items()}))
            action=model.predict(features,deterministic=True)[0][0];actions.append(action.copy());raw.control.step(action);obs=raw._observation()
        np.savez_compressed(target/f'state{sid}.npz',actions=np.stack(actions),state=np.stack(states),simulator_states=np.stack(simstates),success=np.asarray(success))
        row=dict(initial_state_id=sid,steps=250,ever_success=any(success),end_success=success[-1],first_success=next((i for i,x in enumerate(success) if x),None))
        rows.append(row);print(json.dumps(row),flush=True)
    finally:norm.close()
    assert sha(out/'final_model.zip')==result['final_model_sha256']
    write(target/'summary.json',dict(complete=True,episodes=rows,success_rate=sum(x['ever_success'] for x in rows)/10,
        endpoint_success_rate=sum(x['end_success'] for x in rows)/10,evaluation_only_action_steps=2500,
        gradient_updates=0,scope='Same historical validation initial states as official BC; single-seed exploratory comparison'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['train','evaluate']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--detach-critic',action='store_true')
    parser.add_argument('--official-success',action='store_true')
    parser.add_argument('--reward-kind',choices=['vfe','handcrafted'],default='vfe')
    parser.add_argument('--completion-checkpoint',type=Path)
    parser.add_argument('--bc-reference-coefficient',type=float)
    args=parser.parse_args()
    if args.stage=='train':train(args.output,args.smoke,args.detach_critic,args.completion_checkpoint,args.bc_reference_coefficient,args.reward_kind,args.official_success)
    else:evaluate(args.output)

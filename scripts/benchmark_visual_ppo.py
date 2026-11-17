from pathlib import Path
import time,json,os
from functools import partial
from rl_project.ladder_train import make_env,fingerprint
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
import torch

class Timing(BaseCallback):
 def _on_training_start(self):self.start=time.perf_counter()
 def _on_rollout_start(self):self.rollout_start=time.perf_counter()
 def _on_rollout_end(self):self.rollout_seconds=time.perf_counter()-self.rollout_start
 def _on_step(self):return True
 def _on_training_end(self):self.total_seconds=time.perf_counter()-self.start

def main():
 torch.set_num_threads(1)
 env=VecNormalize(SubprocVecEnv([partial(make_env,'close_microwave','train',250,True) for _ in range(4)],start_method='spawn'),norm_obs_keys=['state'],norm_reward=False)
 try:
  model=PPO('MultiInputPolicy',env,n_steps=256,batch_size=256,n_epochs=10,learning_rate=0.0003,gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.0,vf_coef=0.5,max_grad_norm=0.5,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'features_extractor_kwargs':{'cnn_output_dim':128}},seed=997,device='cuda',verbose=1)
  assert next(model.policy.parameters()).is_cuda
  timing=Timing();model.learn(total_timesteps=1024,callback=timing)
  result={'kind':'engineering throughput probe, not a research score','envs':4,'horizon':250,'steps':1024,'rollout_seconds':timing.rollout_seconds,'optimizer_seconds':timing.total_seconds-timing.rollout_seconds,'training_seconds':timing.total_seconds,'steps_per_second_including_optimizer':1024/timing.total_seconds,'torch_peak_allocated_mib':torch.cuda.max_memory_allocated()/1048576,'runtime':fingerprint(),'limits':'One rollout after initialization, while three CPU state jobs run; excludes startup and validation; not a controlled hardware comparison.'}
  Path('outputs/ladder_preflight/vision_gpu_4env_benchmark.json').write_text(json.dumps(result,indent=2)+'\n')
  print(json.dumps(result,indent=2))
 finally:env.close()
if __name__=='__main__':main()

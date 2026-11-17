from pathlib import Path
import argparse,time,json,os,hashlib
from functools import partial
from rl_project.ladder_train import make_env,fingerprint
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv,VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
import torch

class Timing(BaseCallback):
 def _on_training_start(self):self.start=time.perf_counter();self.wall_start=time.time();self.rollout_seconds=0.0;self.rollouts=0
 def _on_rollout_start(self):self.rollout_start=time.perf_counter()
 def _on_rollout_end(self):self.rollout_seconds+=time.perf_counter()-self.rollout_start;self.rollouts+=1
 def _on_step(self):return True
 def _on_training_end(self):self.total_seconds=time.perf_counter()-self.start;self.wall_end=time.time()

def main():
 parser=argparse.ArgumentParser(description='Measure actual visual PPO throughput without changing research runs')
 parser.add_argument('--task',choices=['close_microwave','open_drawer','place_bowl'],default='close_microwave')
 parser.add_argument('--steps',type=int,default=1024)
 parser.add_argument('--seed',type=int,default=997)
 parser.add_argument('--output',type=Path,required=True)
 parser.add_argument('--context',required=True,help='Describe concurrent jobs and resource conditions')
 args=parser.parse_args()
 if args.steps<=0 or args.steps%1024:parser.error('Steps must be a positive multiple of 1024')
 if args.output.exists():parser.error('Output already exists; preserve earlier measurements')
 args.output.parent.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(1)
 env=VecNormalize(SubprocVecEnv([partial(make_env,args.task,'train',250,True) for _ in range(4)],start_method='spawn'),norm_obs_keys=['state'],norm_reward=False)
 try:
  model=PPO('MultiInputPolicy',env,n_steps=256,batch_size=256,n_epochs=10,learning_rate=0.0003,gamma=0.99,gae_lambda=0.95,clip_range=0.2,ent_coef=0.0,vf_coef=0.5,max_grad_norm=0.5,policy_kwargs={'net_arch':{'pi':[64,64],'vf':[64,64]},'features_extractor_kwargs':{'cnn_output_dim':128}},seed=args.seed,device='cuda',verbose=1)
  assert next(model.policy.parameters()).is_cuda
  timing=Timing();model.learn(total_timesteps=args.steps,callback=timing)
  result={'kind':'engineering throughput probe, not a research score','task':args.task,'seed':args.seed,'envs':4,'horizon':250,'steps':args.steps,'rollouts':timing.rollouts,'rollout_seconds':timing.rollout_seconds,'optimizer_seconds':timing.total_seconds-timing.rollout_seconds,'training_seconds':timing.total_seconds,'training_wall_start':timing.wall_start,'training_wall_end':timing.wall_end,'steps_per_second_including_optimizer':args.steps/timing.total_seconds,'torch_peak_allocated_mib':torch.cuda.max_memory_allocated()/1048576,'runtime':fingerprint(),'benchmark_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'context':args.context,'limits':'Short throughput sample, excludes startup and validation; compare concurrent windows and resource conditions before drawing conclusions.'}
  with args.output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
  print(json.dumps(result,indent=2))
 finally:env.close()
if __name__=='__main__':main()

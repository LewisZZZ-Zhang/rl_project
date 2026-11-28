"""Shared LIBERO language policy interfaces; task geometry excluded from inputs."""
from pathlib import Path
import os,sys,json,numpy as np,torch
from torch import nn
B=Path(__file__).resolve().parent.parent;O=B/'output'
sys.path.insert(0,str(B/'upstream/LIBERO'))
os.environ.setdefault('LIBERO_CONFIG_PATH',str(B/'libero-config'))
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('PYOPENGL_PLATFORM','egl')
from dp_model import groupnorm
from torchvision.models import resnet18
from language_policy import LanguageActionPolicy,instruction
from diffusion_policy.model.diffusion.conditional_unet1d import ConditionalUnet1D
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
TASKS=['KITCHEN_SCENE10_close_the_top_drawer_of_the_cabinet','KITCHEN_SCENE6_close_the_microwave','KITCHEN_SCENE1_open_the_top_drawer_of_the_cabinet']
TEXTS=['close the top drawer of the cabinet','close the microwave','open the top drawer of the cabinet']
D=torch.device('cuda:0')
def save(name,data):
 p=O/(name+'.tmp');p.write_text(json.dumps(data,indent=2));p.replace(O/name)
def snapshot(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def load_models():
 # All robotics weights start randomly; MiniLM alone retains pretrained language weights.
 sft=nn.Module();sft.encoder=groupnorm(resnet18(weights=None));sft.encoder.fc=nn.Linear(512,128)
 sft.register_buffer("state_mean",torch.zeros(7));sft.register_buffer("state_std",torch.ones(7));sft.to(D)
 policy=LanguageActionPolicy(sft).to(D)
 return sft,policy

def make_env(task):
 # Native horizon includes 10 reset settling controls plus 400 policy controls.
 from libero.libero.envs import OffScreenRenderEnv
 return OffScreenRenderEnv(bddl_file_name=str(B/'upstream/LIBERO/libero/libero/bddl_files/libero_90'/(TASKS[task]+'.bddl')),camera_heights=128,camera_widths=128,horizon=410,control_freq=20,controller='OSC_POSE',reward_shaping=False,reward_scale=1.)

def state7(obs):
 from robosuite.utils.transform_utils import quat2axisangle
 q=obs['robot0_gripper_qpos']
 return np.r_[obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),(q[0]-q[1])*.5].astype(np.float32)

def pixels(obs):
 # Same native renderer for demonstrations and rollout, same upright conversion.
 return np.stack([obs[k][::-1].transpose(2,0,1).copy() for k in ['agentview_image','robot0_eye_in_hand_image']])

@torch.no_grad()
def encode_images(policy,images):
 x=torch.as_tensor(np.asarray(images),device=D).reshape(-1,3,128,128).float()/255
 mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
 return policy.encoder((x-mean)/std).reshape(-1,256).cpu()

class JointEnv:
 def __init__(self,policy,teacher):
  self.policy=policy;self.teacher=teacher;self.rng=np.random.default_rng(42);self.envs={};self.prefix=0;self.video=None
  self.initial_states=[torch.load(B/'upstream/LIBERO/libero/libero/init_files/libero_90'/(n+'.pruned_init'),weights_only=False) for n in TASKS]
 def obs(self):return (np.stack([pixels(x) for x in self.history]),np.stack([state7(x) for x in self.history]),self.initial.copy(),TEXTS[self.task],np.float32(self.t/400))
 def batch(self,ob):return tuple([x] if i==3 else torch.as_tensor(np.asarray(x)[None],device=D) for i,x in enumerate(ob))
 def execute(self,action,phase):
  self.ob,reward,_,_=self.env.step(np.clip(np.asarray(action,np.float32),-1,1));self.history=[self.history[-1],self.ob];self.t+=1
  self.success=bool(self.env.check_success());self.done=self.success or self.t>=400
  self.trace.append(dict(step=self.t,phase=phase,action=np.asarray(action).tolist(),success=self.success))
  if self.video:self.video.write(self.ob,self.t,phase)
  return float(reward)
 def reset(self,task=None,initial=None):
  self.task=int(self.rng.integers(3)) if task is None else task
  self.initial_id=int(self.rng.integers(30)) if initial is None else initial
  if self.task not in self.envs:self.envs[self.task]=make_env(self.task)
  self.env=self.envs[self.task];self.env.seed(7000+self.initial_id);self.env.reset()
  for robot in self.env.robots:robot.gripper.current_action=np.zeros(2)
  self.ob=self.env.set_init_state(self.initial_states[self.task][self.initial_id])
  for _ in range(10):self.ob,_,_,_=self.env.step(np.array([0.]*6+[-1.]))
  self.history=[self.ob,self.ob];self.initial=state7(self.ob);self.t=0;self.trace=[];self.success=bool(self.env.check_success());self.done=self.success;self.sft_calls=0
  if self.video:self.video.write(self.ob,0,'sft' if self.prefix else 'rl')
  if self.prefix!=0:raise ValueError('Teacher prefixes removed; full actor execution only')
  self.handoff=self.t
  return self.obs()
 def step(self,action):
  reward=self.execute(action,'rl');return self.obs(),reward,self.done,dict(success=self.success)
 def close(self):
  for e in self.envs.values():e.close()

class JointVideo:
 def __init__(self,path,text):
  import imageio_ffmpeg,subprocess
  from PIL import ImageFont
  self.text=text;self.font=ImageFont.truetype(str(Path(__file__).with_name('video-font.ttf')),18)
  self.proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','768x456','-r','20','-i','pipe:0','-an','-c:v','libx264','-preset','fast','-crf','20','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
 def write(self,ob,t,phase):
  from PIL import Image,ImageDraw
  c=Image.new('RGB',(768,456),'#15222a');draw=ImageDraw.Draw(c);draw.text((10,7),self.text,font=self.font,fill='white');draw.text((10,36),f'{phase.upper()} | {t/20:.2f} s',font=self.font,fill='white')
  pair=np.concatenate([ob[k][::-1] for k in ['agentview_image','robot0_eye_in_hand_image']],axis=1);c.paste(Image.fromarray(pair).resize((768,384)),(0,70));self.proc.stdin.write(np.asarray(c).tobytes())
 def close(self):
  self.proc.stdin.close()
  if self.proc.wait()!=0:raise RuntimeError('Video encoding failed')

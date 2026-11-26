"""M31 full-patch visual/state fusion, sharing frozen pixels and VFE inputs."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from rl_project.learned_progress_env import SharedProgressVecEnv
from rl_project.shared_rl_vision import SharedRLVision


class TokenFusion(BaseFeaturesExtractor):
    """Fuse two 196-patch views and one proprioceptive token without privileged input."""
    def __init__(self, observation_space):
        super().__init__(observation_space,256)
        assert observation_space['state'].shape==(8,)
        assert all(observation_space[k].shape==(196,768) for k in ('agentview','wrist'))
        self.visual=nn.Linear(768,256)
        self.state=nn.Sequential(nn.Linear(8,128),nn.GELU(),nn.Linear(128,256))
        self.position=nn.Parameter(torch.randn(1,196,256)*.02)
        self.camera=nn.Parameter(torch.randn(2,1,256)*.02)
        self.modality=nn.Parameter(torch.randn(2,1,256)*.02)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(256,4,dim_feedforward=1024,
            dropout=0.,activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.final_norm=nn.LayerNorm(256)
        mask=torch.zeros(393,393,dtype=torch.bool)
        mask[:-1,-1]=True
        self.register_buffer('attention_mask',mask,persistent=False)

    def forward(self, observations):
        """Read the post-attention state token; preserve per-view spatial tokens until fusion."""
        views=[self.visual(observations[k].float())+self.position+self.camera[i]+self.modality[0]
               for i,k in enumerate(('agentview','wrist'))]
        state=self.state(observations['state'].float()).unsqueeze(1)+self.modality[1]
        x=torch.cat([*views,state],dim=1)
        for block in self.blocks:
            if self.training and torch.is_grad_enabled():
                x=checkpoint(block,x,self.attention_mask,use_reentrant=False)
            else:
                x=block(x,src_mask=self.attention_mask)
        return self.final_norm(x[:,-1])


class TokenSpaceEnv(gym.Env):
    """Declare frozen patch-token spaces for initialization without environment interaction."""
    def __init__(self):
        self.observation_space=gym.spaces.Dict(dict(state=gym.spaces.Box(-np.inf,np.inf,(8,),np.float32),
            agentview=gym.spaces.Box(-np.inf,np.inf,(196,768),np.float32),
            wrist=gym.spaces.Box(-np.inf,np.inf,(196,768),np.float32)))
        self.action_space=gym.spaces.Box(-1.,1.,(7,),np.float32)

    def reset(self,*,seed=None,options=None):
        """Disallow accidental sampling from a space-only environment."""
        raise RuntimeError('TokenSpaceEnv is for initialization only')

    def step(self,action):
        """Disallow accidental sampling from a space-only environment."""
        raise RuntimeError('TokenSpaceEnv is for initialization only')


class TokenProgressVecEnv(SharedProgressVecEnv):
    """Retain the audited reward/terminal wrapper and change only policy feature output."""
    def __init__(self,venv,client,use_environment_reward=False,allow_timeouts=False):
        super().__init__(venv,client,use_environment_reward,allow_timeouts)
        self.observation_space=TokenSpaceEnv().observation_space

    def encode(self,obs):
        """One SigLIP pass supplies identical raw patches to VFE and the token policy."""
        images=np.stack([obs['agentview'],obs['wrist']],axis=1);n=len(images)
        tokens,_=self.encoder.encode_images(images.reshape(-1,3,224,224))
        tokens=tokens.reshape(n,2,196,768)
        progress=(np.zeros(n,np.float32) if self.use_environment_reward else self.client.predict(tokens,obs['state']))
        features=tokens.float().numpy()
        return dict(state=obs['state'].copy(),agentview=features[:,0],wrist=features[:,1]),progress


class TokenEvaluationEncoder:
    """Expose exactly the same frozen patch representation during official evaluation."""
    def __init__(self):
        self.encoder=SharedRLVision()

    def encode_observations(self,obs):
        """Accept normalized robot state but leave raw native224 images unchanged."""
        images=np.stack([obs['agentview'],obs['wrist']],axis=1);n=len(images)
        tokens,_=self.encoder.encode_images(images.reshape(-1,3,224,224))
        values=tokens.reshape(n,2,196,768).float().numpy()
        return dict(state=obs['state'].copy(),agentview=values[:,0],wrist=values[:,1])

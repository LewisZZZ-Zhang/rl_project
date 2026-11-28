"""Frozen ResNet encoding outside the PPO optimizer and rollout pixel buffer."""
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from stable_baselines3.common.vec_env import VecEnvWrapper
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class FrozenResNet:
    """Share one ImageNet encoder across both views, caching pre-projection features."""
    def __init__(self, device='cuda', batch_size=32):
        """Load official weights and permanently freeze convolutions and BatchNorm."""
        base=resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.network=nn.Sequential(*list(base.children())[:-2],nn.AdaptiveAvgPool2d((2,2)),nn.Flatten()).to(device).eval()
        self.network.requires_grad_(False)
        self.device=torch.device(device)
        self.batch_size=batch_size
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]

    @torch.no_grad()
    def encode(self, obs):
        """Encode uint8 observations identically in training and deterministic evaluation."""
        pixels=np.concatenate([obs['agentview'],obs['wrist']],axis=0)
        parts=[]
        for start in range(0,len(pixels),self.batch_size):
            x=torch.as_tensor(pixels[start:start+self.batch_size],device=self.device).float()/255.
            parts.append(self.network((x-self.mean)/self.std).cpu().numpy())
        features=np.concatenate(parts)
        a,b=np.split(features,2)
        return {'state':obs['state'].astype(np.float32),'agent_features':a,'wrist_features':b}

    def assert_frozen(self):
        """Fail if any encoder layer is training or any weight receives a gradient."""
        assert not any(m.training for m in self.network.modules())
        assert all(not p.requires_grad and p.grad is None for p in self.network.parameters())


class EncodedVecEnv(VecEnvWrapper):
    """Encode batched cameras once per environment step, including timeout bootstrap observations."""
    def __init__(self, venv, encoder):
        """Declare 4096 frozen visual features plus robot state8 as the SB3 observation."""
        self.encoder=encoder
        super().__init__(venv,observation_space=gym.spaces.Dict({
            'state':venv.observation_space['state'],
            'agent_features':gym.spaces.Box(-np.inf,np.inf,(2048,),np.float32),
            'wrist_features':gym.spaces.Box(-np.inf,np.inf,(2048,),np.float32)}))

    def reset(self):
        """Encode the normalized initial observations."""
        return self.encoder.encode(self.venv.reset())

    def step_wait(self):
        """Preserve termination metadata while converting terminal observations too."""
        obs,reward,done,infos=self.venv.step_wait()
        terminal=[i for i,info in enumerate(infos) if 'terminal_observation' in info]
        if terminal:
            batch={k:np.stack([infos[i]['terminal_observation'][k] for i in terminal]) for k in obs}
            encoded=self.encoder.encode(batch)
            for j,i in enumerate(terminal):
                infos[i]['terminal_observation']={k:v[j] for k,v in encoded.items()}
        return self.encoder.encode(obs),reward,done,infos


class VisualStateProjection(BaseFeaturesExtractor):
    """Two trainable spatial feature projections, shared by Actor and Critic."""
    def __init__(self, observation_space):
        """Project each 2048-dimensional view to 128 and concatenate proprioception."""
        super().__init__(observation_space,features_dim=264)
        self.agent=nn.Sequential(nn.Linear(2048,128),nn.Tanh())
        self.wrist=nn.Sequential(nn.Linear(2048,128),nn.Tanh())

    def forward(self, obs):
        """Expose only image-derived features and state8 to both policy heads."""
        return torch.cat([self.agent(obs['agent_features']),self.wrist(obs['wrist_features']),obs['state']],dim=-1)


def policy_kwargs():
    """Use independent 256x256 Tanh MLP heads and one shared trainable projection."""
    return dict(features_extractor_class=VisualStateProjection,share_features_extractor=True,
                net_arch=dict(pi=[256,256],vf=[256,256]),activation_fn=nn.Tanh,log_std_init=0.)

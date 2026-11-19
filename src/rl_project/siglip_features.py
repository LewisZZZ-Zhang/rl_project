"""Frozen, fixed-batch SigLIP preprocessing outside PPO's trainable policy."""
import hashlib
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import VecEnvWrapper

CAMERAS = ('agentview', 'wrist')
GRID_FEATURES = 3072


class FrozenSiglip:
    """Encode each new observation once; PPO later reuses the stored features."""
    def __init__(self, root, manifest, precision='bfloat16', batch_size=8):
        from transformers import SiglipImageProcessor, SiglipVisionModel
        if precision not in ('float32','bfloat16') or batch_size != 8:
            raise ValueError('Expected an explicitly planned precision and fixed eight-image batches')
        self.manifest = json.loads(Path(manifest).read_text())
        self.directory = Path(root) / self.manifest['local_path']
        for name, meta in self.manifest['files'].items():
            path = self.directory / name
            if path.stat().st_size != meta['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != meta['sha256']:
                raise ValueError('SigLIP assets differ from frozen provenance')
        self.dtype = {'float32':torch.float32,'bfloat16':torch.bfloat16}[precision]
        self.batch_size = batch_size
        self.processor = SiglipImageProcessor.from_pretrained(self.directory,local_files_only=True)
        self.model, self.loading_info = SiglipVisionModel.from_pretrained(
            self.directory,local_files_only=True,attn_implementation='sdpa',output_loading_info=True)
        if (self.loading_info['missing_keys'] or self.loading_info['mismatched_keys']
                or self.loading_info['error_msgs']
                or any(key.startswith('vision_model.') for key in self.loading_info['unexpected_keys'])):
            raise ValueError('Pretrained vision weights were not loaded completely')
        self.model.requires_grad_(False).eval().to('cuda',dtype=self.dtype)
        self.calls = self.images = 0

    def encode_images(self, frames):
        """Use identical shapes for single-env evaluation, training and terminal frames."""
        frames = np.asarray(frames)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (3,84,84):
            raise ValueError('Expected raw 84x84 RGB uint8 cameras in NCHW format')
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Frozen visual encoder must never enter policy optimization')
        output = []
        for first in range(0,len(frames),self.batch_size):
            chunk = frames[first:first+self.batch_size]
            padding = np.zeros((self.batch_size-len(chunk),3,84,84),dtype=np.uint8)
            images = np.concatenate([chunk,padding]).transpose(0,2,3,1)
            pixels = self.processor(images=list(images),return_tensors='pt')['pixel_values'].to('cuda',dtype=self.dtype)
            with torch.inference_mode():
                tokens = self.model(pixel_values=pixels).last_hidden_state
                if tokens.shape[1:] != (196,768):
                    raise ValueError('Pinned SigLIP patch grid changed')
                pooled = F.adaptive_avg_pool2d(tokens.transpose(1,2).reshape(-1,768,14,14),(2,2)).flatten(1)
                values = pooled[:len(chunk)].float().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError('Nonfinite visual features')
            output.append(values)
            self.calls += 1
            self.images += len(chunk)
        return np.concatenate(output) if output else np.empty((0,GRID_FEATURES),np.float32)

    def encode_observations(self, observations):
        if set(observations) != {'state',*CAMERAS}:
            raise ValueError('Unexpected observation keys')
        count = len(observations['state'])
        if observations['state'].shape != (count,8):
            raise ValueError('Robot state must remain eight dimensional')
        frames = np.stack([observations[key] for key in CAMERAS],axis=1).reshape(-1,3,84,84)
        vectors = self.encode_images(frames).reshape(count,2,GRID_FEATURES)
        return dict(state=observations['state'].copy(),agentview=vectors[:,0],wrist=vectors[:,1])


class SiglipVectorObservations(VecEnvWrapper):
    """Encode after state normalization, including timeout bootstrap observations."""
    def __init__(self, venv, encoder):
        self.encoder = encoder
        spaces = {'state':venv.observation_space['state']}
        for key in CAMERAS:
            spaces[key] = gym.spaces.Box(-np.inf,np.inf,(GRID_FEATURES,),dtype=np.float32)
        super().__init__(venv,observation_space=gym.spaces.Dict(spaces))

    def reset(self):
        return self.encoder.encode_observations(self.venv.reset())

    def step_wait(self):
        observations,rewards,dones,infos = self.venv.step_wait()
        encoded = self.encoder.encode_observations(observations)
        terminals = [i for i,info in enumerate(infos) if 'terminal_observation' in info]
        if terminals:
            batch = {key:np.stack([infos[i]['terminal_observation'][key] for i in terminals])
                     for key in observations}
            terminal_features = self.encoder.encode_observations(batch)
            for row,index in enumerate(terminals):
                infos[index]['terminal_observation'] = {key:value[row] for key,value in terminal_features.items()}
        return encoded,rewards,dones,infos


class SiglipProjection(BaseFeaturesExtractor):
    """Only small camera projections belong to PPO's initialized and optimized policy."""
    def __init__(self,observation_space,camera_features=128):
        super().__init__(observation_space,2*camera_features+8)
        if observation_space['state'].shape != (8,) or any(observation_space[key].shape != (GRID_FEATURES,) for key in CAMERAS):
            raise ValueError('Unexpected encoded policy inputs')
        self.projections = nn.ModuleDict({key:nn.Sequential(nn.Linear(GRID_FEATURES,camera_features),nn.ReLU()) for key in CAMERAS})

    def forward(self,observations):
        return torch.cat([self.projections['agentview'](observations['agentview']),
                          observations['state'],self.projections['wrist'](observations['wrist'])],dim=1)

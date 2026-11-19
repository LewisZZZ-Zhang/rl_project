"""Native 224-pixel cameras with the original frozen SigLIP representation."""
import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from rl_project.ladder_env import LadderEnv
from rl_project.proprio import ProprioObservation
from rl_project.siglip_features import FrozenSiglip, CAMERAS, GRID_FEATURES


class Native224LadderEnv(LadderEnv):
    """Only camera raster size changes; inherit the frozen reset, step and reward."""
    def __init__(self,task,split='train',horizon=250,vision=True,render_mode=None):
        if not vision:
            raise ValueError('This candidate requires RGB observations')
        super().__init__(task,split,horizon,vision=True,render_mode=render_mode)
        self.observation_space = gym.spaces.Dict({
            'state':self.observation_space['state'],
            'agentview':gym.spaces.Box(0,255,(3,224,224),dtype=np.uint8),
            'wrist':gym.spaces.Box(0,255,(3,224,224),dtype=np.uint8)})

    def _observation(self):
        state = ProprioObservation.observation(self,None)
        images = {key:self.native.sim.render(width=224,height=224,camera_name=camera)
                  [::-1].transpose(2,0,1).copy()
                  for key,camera in (('agentview','agentview'),('wrist','robot0_eye_in_hand'))}
        return dict(state=state,**images)


class Native224Siglip(FrozenSiglip):
    """Preserve weights, preprocessing, fixed batching and 2x2 spatial readout."""
    def encode_images(self, frames):
        """Use identical shapes for single-env evaluation, training and terminal frames."""
        frames = np.asarray(frames)
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[1:] != (3,224,224):
            raise ValueError('Expected raw 224x224 RGB uint8 cameras in NCHW format')
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError('Frozen visual encoder must never enter policy optimization')
        output = []
        for first in range(0,len(frames),self.batch_size):
            chunk = frames[first:first+self.batch_size]
            padding = np.zeros((self.batch_size-len(chunk),3,224,224),dtype=np.uint8)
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
        frames = np.stack([observations[key] for key in CAMERAS],axis=1).reshape(-1,3,224,224)
        vectors = self.encode_images(frames).reshape(count,2,GRID_FEATURES)
        return dict(state=observations['state'].copy(),agentview=vectors[:,0],wrist=vectors[:,1])


"""Frozen original IC-VFE checkpoint; shared semantic progress, no geometry label."""
import bootstrap
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import json,torch
from torch import nn

class FrozenSemanticVFE:
 def __init__(self,root,device):
  self.root=Path(root);self.device=device;self.cache={}
  import transformers as tf
  from transformers.models.gemma3.modeling_gemma3 import Gemma3MultiModalProjector
  from vfe.model import VfeModelConfig,ValueFunctionEstimator
  dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
  original_auto=tf.AutoModel.from_pretrained
  config270=tf.AutoConfig.from_pretrained(self.root/'assets/gemma270-config',local_files_only=True)
  config4=tf.AutoConfig.from_pretrained(self.root/'assets/gemma4b-config',local_files_only=True)
  def factory(name,*args,**kwargs):
   if str(name)==str(self.root/'assets/gemma270-config'):
    return tf.AutoModel.from_config(config270,attn_implementation='flex_attention',torch_dtype=dtype)
   if str(name)==str(self.root/'assets/gemma4b-config'):
    model=nn.Module();model.vision_tower=tf.SiglipVisionModel(config4.vision_config).to(dtype=dtype)
    model.multi_modal_projector=Gemma3MultiModalProjector(config4).to(dtype=dtype);model.config=config4
    return model
   return original_auto(name,*args,**kwargs)
  checkpoint=torch.load(self.root/'assets/ic_vfe/checkpoint_step_10000.pt',map_location='cpu',weights_only=False)
  cfg=VfeModelConfig.from_dict(checkpoint['model_config']);cfg.language_model_name=str(self.root/'assets/gemma270-config');cfg.native_vision_model_name=str(self.root/'assets/gemma4b-config');cfg.torch_dtype='bf16' if dtype==torch.bfloat16 else 'float32';cfg.gradient_checkpointing=False;cfg.context_image_chunk_size=1
  # Construct only the modules actually used by VFE; avoid downloading/loading
  # an unused4B text decoder. No pretrained VFE tensor is omitted or replaced.
  with patch.object(tf.AutoModel,'from_pretrained',side_effect=factory):model=ValueFunctionEstimator(cfg)
  model.load_state_dict(checkpoint['model_state'],strict=True);del checkpoint
  self.model=model.to(device).eval();self.slots=int(cfg.context_max_timesteps)
  for p in self.model.parameters():p.requires_grad_(False)
 @torch.inference_mode()
 def add_reference(self,goal,images,proprio):
  # Encode with original right-aligned slot IDs, then remove masked left-padding.
  n=len(images);assert n<=self.slots
  context=torch.zeros(1,self.slots,3,3,*images.shape[-2:],dtype=torch.float32)
  context[:,-n:]=torch.as_tensor(images).float()/255
  prop=torch.zeros(1,self.slots,15,device=self.device);prop[:,-n:]=torch.as_tensor(proprio,device=self.device)
  mask=torch.zeros(1,self.slots,dtype=torch.bool,device=self.device);mask[:,-n:]=True
  self.model.config.context_max_timesteps=self.slots
  tokens,valid=self.model.encode_context_tokens_for_eval(context,prop,mask)
  keep=valid[0].bool();self.cache[goal]=(tokens[:,keep].detach(),valid[:,keep].detach(),n)
 @torch.inference_mode()
 def predict(self,images,proprio,goal):
  tokens,mask,n=self.cache[goal];self.model.config.context_max_timesteps=n
  q=torch.as_tensor(images[None]).float()/255
  state=torch.as_tensor(proprio[None],device=self.device,dtype=torch.float32)
  logits=self.model(query_image=q,language=[f'Push the block {goal:g} centimeters forward.'],query_proprio=state,precomputed_context_tokens=tokens,precomputed_context_mask=mask)
  p=1+self.model.expected_value(logits)
  if not torch.isfinite(p).all():raise RuntimeError('Nonfinite original semanticVFE output')
  return float(p[0])

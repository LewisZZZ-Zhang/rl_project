"""Shared demonstration/instruction conditioned progress on an existing DP encoder.
Training uses successful-episode order and endpoints, never metric-distance fractions
or elapsed-time percentage labels. This is weakly supervised stage progress.
"""
import bootstrap
import copy,torch
from torch import nn
from semantic_policy import ProgressActionPolicy,progress_signal

class DemonstrationProgress(nn.Module):
 def __init__(self,sft):
  super().__init__();self.encoder=copy.deepcopy(sft.encoder).eval()
  for p in self.encoder.parameters():p.requires_grad_(False)
  self.register_buffer('state_mean',sft.state_mean.clone());self.register_buffer('state_std',sft.state_std.clone())
  self.register_buffer('feature_mean',torch.zeros(533));self.register_buffer('feature_std',torch.ones(533))
  self.projection=nn.Sequential(nn.Linear(533,256),nn.LayerNorm(256))
  self.text_embedding=nn.Embedding(257,128,padding_idx=0);self.language=nn.GRU(128,256,batch_first=True)
  self.reference_position=nn.Parameter(torch.randn(16,256)*.02)
  layer=nn.TransformerEncoderLayer(256,4,1024,dropout=0.,batch_first=True,activation='gelu')
  self.context=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
  self.query=nn.MultiheadAttention(256,4,batch_first=True)
  self.value=nn.Sequential(nn.Linear(768,256),nn.SiLU(),nn.Linear(256,1))
 @torch.no_grad()
 def features(self,obs):
  rgb,eef,initial,goal,clock=obs;b=len(rgb);x=rgb.reshape(-1,3,128,128).float()/255
  mean=x.new_tensor([.485,.456,.406])[None,:,None,None];std=x.new_tensor([.229,.224,.225])[None,:,None,None]
  visual=self.encoder((x-mean)/std).reshape(b,512)
  prop=torch.cat([((eef-self.state_mean)/self.state_std).reshape(b,14),(initial-self.state_mean)/self.state_std],dim=-1)
  return torch.cat([visual,prop],dim=-1)
 def tokens(self,instructions,device):
  a=torch.zeros(len(instructions),96,dtype=torch.long,device=device)
  for i,s in enumerate(instructions):
   ids=list(s.encode('utf-8'))[:96];a[i,:len(ids)]=torch.tensor(ids,device=device)+1
  return a
 def encode_reference(self,reference,instructions):
  tokens=self.tokens(instructions,reference.device);embedded=self.text_embedding(tokens)
  length=(tokens!=0).sum(-1)-1;sequence,_=self.language(embedded);text=sequence[torch.arange(len(tokens),device=tokens.device),length]
  context=self.context(self.projection(((reference-self.feature_mean)/self.feature_std).clamp(-10,10))+self.reference_position[None]+text[:,None])
  return context,text
 def from_features(self,current,reference,instructions):
  context,text=self.encode_reference(reference,instructions);return self.from_context(current,context,text)
 def from_context(self,current,context,text):
  q=self.projection(((current-self.feature_mean)/self.feature_std).clamp(-10,10))+text;aligned=self.query(q[:,None],context,context,need_weights=False)[0][:,0]
  return self.value(torch.cat([q,aligned,text],dim=-1)).squeeze(-1)

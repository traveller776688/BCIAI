"""Trainable BERT; all methods see identical CLS/premise/hypothesis inputs."""
import math,torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from base_model import OriginalWater,GRL

PRIMARY=['erm','capacity','dann_dg','coral','groupdro','bottleneck','dame']
METHODS=PRIMARY+['dame_no_feedback','dame16']
class Model(nn.Module):
 def __init__(self,model_path,method,domains,scale=.3,beta=.001):
  super().__init__();self.method=method;self.beta_setting=beta
  self.encoder=AutoModel.from_pretrained(model_path,local_files_only=True,attn_implementation='eager',add_pooling_layer=False)
  self.encoder.gradient_checkpointing_enable();self.encoder.requires_grad_(True)
  self.projection=nn.Sequential(nn.Linear(768,128),nn.LayerNorm(128),nn.GELU())
  self.fusion=nn.Linear(384,128)
  self.classifier=nn.Linear(32 if method.startswith('dame') or method=='bottleneck' else 128,3)
  if method in ['dame','dame_no_feedback','dame16']:
   self.water=OriginalWater(128,32,'zero_feedback' if method=='dame_no_feedback' else 'original')
   self.water.steps=16 if method=='dame16' else 4
   with torch.no_grad():
    self.water.raw_scale.fill_(math.atanh(scale/.75));self.water.log_kl_w.fill_(math.log(beta or .008))
  elif method=='bottleneck':self.bottleneck=nn.Linear(128,32)
  elif method=='capacity':self.capacity=nn.Sequential(nn.Linear(128,192),nn.GELU(),nn.Linear(192,128))
  if method=='dann_dg':self.discriminator=nn.Sequential(nn.Linear(128,64),nn.ReLU(),nn.Linear(64,domains))

 def forward(self,batch,progress=1.):
  h=self.encoder(input_ids=batch['ids'],attention_mask=batch['mask'],token_type_ids=batch['types']).last_hidden_state
  h=self.projection(h.float());valid=batch['mask'].bool() & (batch['ids']!=101) & (batch['ids']!=102)
  def pool(mask):return (h*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
  R=F.gelu(self.fusion(torch.cat([h[:,0],pool(valid & (batch['types']==0)),pool(valid & (batch['types']==1))],-1)))
  audit={};feature=R
  if hasattr(self,'water'):
   feature,_,audit=self.water(R[:,None,:])
  elif hasattr(self,'bottleneck'):feature=self.bottleneck(R)
  elif hasattr(self,'capacity'):feature=self.capacity(R)
  if hasattr(self,'discriminator'):
   audit['domain_logits']=self.discriminator(GRL.apply(R,2/(1+math.exp(-10*progress))-1))
  if self.method=='coral':audit['representation']=R
  return self.classifier(feature),audit

 def extra_loss(self,audit,progress):
  if not hasattr(self,'water'):return 0.
  loss=audit['beta']*min(1.,progress/.3)*audit['kl'] if self.beta_setting>0 else 0.
  return loss+.001*F.relu(.01-audit['motion'])

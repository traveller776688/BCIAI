"""Mandatory water route. No base or relation-to-output bypass exists."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from base_model import OriginalWater

BASELINES=[]
SCALES={'005':.05,'030':.3,'060':.6}
BETAS={'000':0.,'008':.008}

def config(method):
    if method=='original':method='water_s005_b008'
    family,scale,beta=method.split('_')
    assert family in ['water','rain','null']
    return dict(family=family,scale=SCALES[scale[1:]],beta=BETAS[beta[1:]])

class Model(nn.Module):
    def __init__(self,hidden=3584,method='original',dim=128,latent=32,domains=4):
        super().__init__();self.method=method;self.config=config(method)
        self.projection=nn.Sequential(nn.Linear(hidden,dim),nn.LayerNorm(dim),nn.GELU())
        self.coupling=nn.Linear(12,dim);self.content=nn.Linear(dim,dim)
        self.water=OriginalWater(dim,latent,'zero_feedback' if self.config['family']=='null' else 'original')
        with torch.no_grad():
            self.water.raw_scale.fill_(math.atanh(self.config['scale']/.75))
            self.water.log_kl_w.fill_(math.log(self.config['beta'] or .008))
        self.classifier=nn.Linear(latent+(dim if self.config['family']=='rain' else 0),3)

    def forward(self,features,progress=1.):
        slots=self.projection(features[:,:12].float())
        u=F.normalize(slots,dim=-1);C=u@u.transpose(1,2)
        relation=self.content(slots)+self.coupling(C)
        z,A,audit=self.water(relation)
        feature=torch.cat([z,A],-1) if self.config['family']=='rain' else z
        audit['water_feature_norm']=z.norm(dim=-1).mean()
        return self.classifier(feature),audit

    def source_epoch_end(self):pass

def auxiliary(audit,method,progress):
    cfg=config(method);loss=0.
    if cfg['beta']>0:loss=audit['beta']*min(1.,progress/.3)*audit['kl']
    return loss+.001*F.relu(.01-audit['motion'])

"""7B supplies fixed inputs. Original DAME map is the full-model recurrence."""
import math
import torch
from torch import nn
import torch.nn.functional as F

METHODS=['erm','capacity','dann_dg','coral','groupdro','original','no_reflux','one_step','iter2','iter8',
         'zero_feedback','untied_mu','no_spectral','no_kl','ce_only','deterministic_init',
         'old_step_noise','no_society','no_mutual','no_extra_self','fixed_community',
         'no_community','v19_control']
BASELINES=['erm','capacity','dann_dg','coral','groupdro']

class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,strength):ctx.strength=strength;return x.view_as(x)
    @staticmethod
    def backward(ctx,grad):return -ctx.strength*grad,None

def norm_weight(layer,enforce=True):
    sigma=torch.linalg.matrix_norm(layer.weight,ord=2)
    weight=layer.weight/sigma.clamp_min(1.) if enforce else layer.weight
    return weight,sigma/sigma.clamp_min(1.) if enforce else sigma

class OriginalWater(nn.Module):
    def __init__(self,dim=128,latent=32,method='original'):
        super().__init__();self.method=method
        self.mu=nn.Linear(dim,latent);self.logvar=nn.Linear(dim,latent)
        self.g1=nn.Linear(latent,dim//2);self.g2=nn.Linear(dim//2,dim)
        self.W_Q=nn.Linear(latent,latent);self.W_K=nn.Linear(dim,latent);self.W_V=nn.Linear(dim,dim)
        self.raw_scale=nn.Parameter(torch.tensor(math.atanh(.05/.75)))
        self.log_kl_w=nn.Parameter(torch.tensor(math.log(.008)))
        if method=='untied_mu':
            self.feedback_mu=nn.Linear(dim,latent,bias=False)
            with torch.no_grad():self.feedback_mu.weight.copy_(self.mu.weight)
        if method=='v19_control':
            self.anchor=nn.Linear(dim,latent);self.recurrent=nn.Linear(latent,latent)
            self.q_logit=nn.Parameter(torch.tensor(math.log(2.)))
        self.steps={'no_reflux':0,'one_step':1,'iter2':2,'iter8':8}.get(method,4)

    def prepare(self):
        enforce=self.method!='no_spectral'
        wm,nm=norm_weight(self.mu,enforce);w1,n1=norm_weight(self.g1,enforce);w2,n2=norm_weight(self.g2,enforce)
        scale=.75*torch.tanh(self.raw_scale)
        if self.method=='zero_feedback':scale=scale*0
        gamma=scale.abs()*nm*n1*n2*1.13 # GELU Lipschitz upper bound.
        if self.method=='untied_mu':
            _,nf=norm_weight(self.feedback_mu,True);gamma=scale.abs()*nf*n1*n2*1.13
        return wm,w1,w2,scale,gamma

    def step(self,z,R,prepared):
        wm,w1,w2,scale,_=prepared
        g=F.linear(F.gelu(F.linear(z,w1,self.g1.bias)),w2,self.g2.bias)
        if self.method=='untied_mu':
            wf,_=norm_weight(self.feedback_mu,True)
            return F.linear(R,wm,self.mu.bias)+scale*F.linear(g,wf,None)
        # CORE FORMULA: z[t+1] = W_mu(R + s*g_phi(z[t])) + b_mu.
        return F.linear(R+scale*g,wm,self.mu.bias)

    def forward(self,H):
        R=H.mean(1);prepared=self.prepare();wm,_,_,s,gamma=prepared
        mu=F.linear(R,wm,self.mu.bias);logvar=self.logvar(R).clamp(-10,10)
        kl=.5*(mu.square()+logvar.exp()-logvar-1).sum(-1).mean()
        stochastic=self.training and self.method!='deterministic_init'
        z=mu+torch.exp(.5*logvar)*torch.randn_like(mu) if stochastic else mu
        z0=z
        attn=(self.W_Q(z)[:,None,:]@self.W_K(H).transpose(1,2)/math.sqrt(z.shape[-1])).softmax(-1)
        A=(attn@self.W_V(H)).squeeze(1)
        residuals=[]
        if self.method=='v19_control':
            wr,_=norm_weight(self.recurrent,True);q=.45*self.q_logit.sigmoid()
            anchor=mu+.25*torch.tanh(self.anchor(A))
        for _ in range(self.steps):
            if self.method=='v19_control':zn=anchor+q*torch.tanh(F.linear(z,wr,self.recurrent.bias))
            else:zn=self.step(z,R,prepared)
            if self.training and self.method=='old_step_noise':
                # Explicit historical stochastic variant, not the deterministic map.
                _,w1,w2,scale,_=prepared
                g=F.linear(F.gelu(F.linear(z,w1,self.g1.bias)),w2,self.g2.bias)
                lv=self.logvar(R+scale*g).clamp(-10,10)
                zn=zn+torch.exp(.5*lv)*torch.randn_like(zn)
            residuals.append((zn-z).norm(dim=-1).mean());z=zn
        motion=(z-z0).norm(dim=-1).mean()/z0.norm(dim=-1).mean().clamp_min(1e-6)
        audit=dict(kl=kl,beta=self.log_kl_w.exp(),scale=s,gamma=gamma,motion=motion,
            first_residual=residuals[0] if residuals else R.new_zeros(()),
            last_residual=residuals[-1] if residuals else R.new_zeros(()),iterations=R.new_tensor(self.steps))
        if self.method=='v19_control':audit['gamma']=q
        return z,A,audit

class Society(nn.Module):
    def __init__(self,dim=128,method='original',n=12):
        super().__init__();self.method=method;self.n=n
        self.strategies=nn.Parameter(torch.randn(n,n)*.1);self.bias=nn.Parameter(torch.full((n,),-.2))
        self.weights=nn.Parameter(torch.zeros(n,n));self.cell=nn.GRUCell(2*dim,dim)
        self.feedback=nn.Linear(dim,dim);self.vote=nn.Linear(dim,3)
        ids=torch.arange(n)//3;mask=ids[:,None].eq(ids[None,:]).float();mask.fill_diagonal_(0)
        if method=='no_community':mask=1-torch.eye(n)
        self.register_buffer('community_mask',mask)
        self.register_buffer('gate_sum',torch.zeros(n));self.register_buffer('gate_outer',torch.zeros(n,n))
        self.register_buffer('gate_count',torch.zeros(()));self.register_buffer('community_updates',torch.zeros((),dtype=torch.long))
        self.register_buffer('community_degeneracies',torch.zeros((),dtype=torch.long))

    def update_communities(self):
        if self.method in ['fixed_community','no_community'] or self.gate_count<20:return
        with torch.no_grad():
            mean=self.gate_sum/self.gate_count
            cov=self.gate_outer/self.gate_count-mean[:,None]*mean[None,:]
            x=cov.cpu();centers=[x[0]]
            for _ in range(3):
                distance=torch.cdist(x,torch.stack(centers)).square().min(1).values
                if distance.max()<1e-12:
                    self.community_degeneracies.add_(1);break
                centers.append(x[distance.argmax()])
            if len(centers)==4:
                centers=torch.stack(centers)
                for _ in range(8):
                    assignment=torch.cdist(x,centers).argmin(1)
                    for k in range(4):
                        if (assignment==k).any():centers[k]=x[assignment==k].mean(0)
                if len(assignment.unique())==4:
                    mask=assignment[:,None].eq(assignment[None,:]).float();mask.fill_diagonal_(0)
                    self.community_mask.copy_(mask);self.community_updates.add_(1)
                else:self.community_degeneracies.add_(1)
            self.gate_sum.zero_();self.gate_outer.zero_();self.gate_count.zero_()

    def forward(self,H,C,progress):
        edge=C*(1-torch.eye(self.n,device=H.device))[None]
        gates=torch.sigmoid((.8+2.7*min(1.,progress/.6))*F.cosine_similarity(edge,self.strategies[None],dim=-1)+self.bias)
        if self.training:
            with torch.no_grad():
                self.gate_sum.add_(gates.detach().sum(0));self.gate_outer.add_(gates.detach().T@gates.detach());self.gate_count.add_(len(H))
        adj=self.weights.sigmoid()[None]*edge.abs()*self.community_mask[None]
        adj=adj/adj.sum(-1,keepdim=True).clamp_min(1e-6)
        memory=torch.zeros_like(H)
        for _ in range(2):
            help_=adj@(memory*gates.unsqueeze(-1))
            if self.method=='no_mutual':help_=help_*0
            external=H
            if self.method!='no_extra_self':external=external+.1*torch.tanh(self.feedback(memory))
            memory=self.cell(torch.cat([external,help_],-1).flatten(0,1),memory.flatten(0,1)).reshape_as(H)
        O=(memory*gates.unsqueeze(-1)).sum(1)/gates.sum(1,keepdim=True).clamp_min(1e-6)
        return self.vote(O).softmax(-1),dict(gate_mean=gates.mean(),community_updates=self.community_updates.float(),community_degeneracies=self.community_degeneracies.float())

class Model(nn.Module):
    def __init__(self,hidden=3584,method='original',dim=128,latent=32,domains=4):
        super().__init__();self.method=method
        self.projection=nn.Sequential(nn.Linear(hidden,dim),nn.LayerNorm(dim),nn.GELU())
        self.base_fusion=nn.Linear(3*dim,dim)
        self.classifier=nn.Linear(dim,3)
        if method in BASELINES:
            self.capacity=nn.Sequential(nn.Linear(dim,1152),nn.GELU(),nn.Linear(1152,dim)) if method=='capacity' else nn.Identity()
            if method=='dann_dg':self.domain_classifier=nn.Sequential(nn.Linear(dim,64),nn.ReLU(),nn.Linear(64,domains))
            return
        self.coupling=nn.Linear(12,dim);self.content=nn.Linear(dim,dim)
        self.z_proj=nn.Linear(latent,dim);self.rain_proj=nn.Linear(dim,dim)
        self.water=OriginalWater(dim,latent,method);self.society=Society(dim,method)

    def forward(self,features,progress=1.):
        h=self.projection(features.float());slots=h[:,:12];context=h[:,12]
        base=F.gelu(self.base_fusion(torch.cat([context,slots[:,:6].mean(1),slots[:,6:].mean(1)],-1)))
        if self.method in BASELINES:
            feature=self.capacity(base);audit={'representation':feature} if self.method=='coral' else {}
            if self.method=='dann_dg':
                strength=2/(1+math.exp(-10*progress))-1
                audit['domain_logits']=self.domain_classifier(GRL.apply(feature,strength))
            return self.classifier(feature),audit
        u=F.normalize(slots,dim=-1);C=u@u.transpose(1,2)
        relation=self.content(slots)+self.coupling(C)
        z,A,audit=self.water(relation)
        terms=torch.stack([base,relation.mean(1),self.z_proj(z)+self.rain_proj(A)],1)
        if self.method=='no_society':weights=terms.new_full((len(terms),3),1/3)
        else:
            weights,other=self.society(relation,C,progress);audit.update(other)
        feature=(terms*weights.unsqueeze(-1)).sum(1)
        for i in range(3):audit['fusion_'+str(i)]=weights[:,i].mean()
        return self.classifier(feature),audit

    def source_epoch_end(self):
        if hasattr(self,'society'):self.society.update_communities()

def auxiliary(audit,method,progress):
    if method in BASELINES or method=='ce_only':return 0.
    loss=0.
    if method!='no_kl':loss=audit['beta']*min(1.,progress/.3)*audit['kl']
    if method!='no_reflux':loss=loss+.001*F.relu(.01-audit['motion'])
    return loss

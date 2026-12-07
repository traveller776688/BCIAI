from pathlib import Path
import os,sys,json,time,hashlib,random,traceback
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ARMS=['endpoint','endpoint_align','broyden','broyden_align'];SEEDS=[11,22,33]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(o,indent=2));tmp.replace(p)
def seed(s):
 random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s);torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def norm(layer):
 sigma=torch.linalg.matrix_norm(layer.weight,2);return layer.weight/sigma.clamp_min(1),sigma/sigma.clamp_min(1)
class Model(nn.Module):
 def __init__(self,arm):
  super().__init__();self.arm=arm
  self.encoder=nn.Sequential(nn.Linear(310,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,128),nn.GELU())
  self.mu=nn.Linear(128,32);self.lv=nn.Linear(128,32);self.g1=nn.Linear(32,64);self.g2=nn.Linear(64,128)
  self.raw_s=nn.Parameter(torch.tensor(np.arctanh(.3/.75),dtype=torch.float32));self.classifier=nn.Linear(32,4)
 def forward(self,x,steps=4):
  R=self.encoder(x);wm,nm=norm(self.mu);w1,n1=norm(self.g1);w2,n2=norm(self.g2)
  s=.75*self.raw_s.tanh();s=s*0 if self.arm=='zero_feedback' else s
  mu=F.linear(R,wm,self.mu.bias);lv=self.lv(R).clamp(-10,10);kl=.5*(mu.square()+lv.exp()-lv-1).sum(-1).mean()
  z=mu+(.5*lv).exp()*torch.randn_like(mu) if self.training else mu;zs=[z]
  H=torch.eye(32,device=x.device,dtype=x.dtype)[None].expand(len(x),-1,-1)
  previous_z=None;previous_f=None
  for k in range(steps):
   g=F.linear(F.gelu(F.linear(z,w1,self.g1.bias)),w2,self.g2.bias)
   mapped=F.linear(R+s*g,wm,self.mu.bias)
   if self.arm.startswith('broyden'):
    f=z-mapped
    if previous_z is not None:
     dx=z-previous_z;dy=f-previous_f;hy=(H@dy[:,:,None]).squeeze(-1)
     correction=(dx-hy)[:,:,None]*dy[:,None,:]/(dy.square().sum(1)[:,None,None]+1e-6)
     Hnew=H+correction;identity=torch.eye(32,device=x.device,dtype=x.dtype)[None]
     offset=Hnew-identity;size=offset.flatten(1).norm(dim=1).clamp_min(1e-8)
     H=identity+offset*(2./size).clamp_max(1)[:,None,None]
    direction=(H@f[:,:,None]).squeeze(-1)
    bound=2*f.norm(dim=1);direction=direction*(bound/direction.norm(dim=1).clamp_min(1e-8)).clamp_max(1)[:,None]
    previous_z=z;previous_f=f;z=z-direction
   else:z=mapped
   zs.append(z)
  return dict(z=zs,logits=[self.classifier(v) for v in zs],kl=kl,gamma=s.abs()*nm*n1*n2*1.13,R=R,weights=(wm,w1,w2,s))
def conditional_alignment(z,labels,domains):
 z=F.normalize(z,dim=1);terms=[];class_centers=[]
 for c in torch.unique(labels):
  m=labels==c;class_centers.append(F.normalize(z[m].mean(0),dim=0));centers=[]
  for d in torch.unique(domains[m]):centers.append(z[m & (domains==d)].mean(0))
  if len(centers)>1:
   centers=torch.stack(centers);terms.append((centers-centers.mean(0)).square().sum(1).mean())
 within=torch.stack(terms).mean() if terms else z.sum()*0
 if len(class_centers)>1:
  centers=torch.stack(class_centers);sim=centers@centers.T;mask=~torch.eye(len(centers),device=z.device,dtype=torch.bool);between=F.relu(sim[mask]-.2).mean()
 else:between=z.sum()*0
 return within,between
@torch.no_grad()
def source_geometry(model,x,y,domains,vx,vy):
 model.eval();train=model(x,12);validation=model(vx,12);metrics=[]
 for k in [0,4,12]:
  z=F.normalize(train['z'][k],dim=1);v=F.normalize(validation['z'][k],dim=1)
  within,between=conditional_alignment(z,y,domains);dist=[]
  for c in torch.unique(vy):
   if (y==c).any():dist.append((v[vy==c].mean(0)-z[y==c].mean(0)).square().sum())
  metrics.append(dict(k=k,source_within_class_subject_scatter=float(within),source_class_separation_penalty=float(between),heldout_source_sameclass_distance=float(torch.stack(dist).mean())))
 return metrics
def loss(o,y,arm,progress,domains=None):
 end=F.cross_entropy(o['logits'][4],y)
 task=.7*end+.3*torch.stack([F.cross_entropy(v,y) for v in o['logits'][1:4]]).mean() if arm=='deep' else end
 result=task+.008*min(1.,progress/.3)*o['kl']
 if arm.endswith('_align'):
  assert domains is not None
  within,between=conditional_alignment(o['z'][4],y,domains);result=result+.05*within+.05*between
 return result
@torch.inference_mode()
def curves(model,x,y):
 model.eval();o=model(x,12);result=[]
 for k,(z,logits) in enumerate(zip(o['z'],o['logits'])):
  wm,w1,w2,s=o['weights'];g=F.linear(F.gelu(F.linear(z,w1,model.g1.bias)),w2,model.g2.bias)
  residual=F.linear(o['R']+s*g,wm,model.mu.bias)-z
  result.append(dict(k=k,ce=float(F.cross_entropy(logits,y)),accuracy=float((logits.argmax(1)==y).float().mean()),update_norm=float((z-o['z'][k-1]).norm(dim=1).mean()) if k else None,fixedpoint_residual=float(residual.norm(dim=1).mean()),relative_residual=float((residual.norm(dim=1)/z.norm(dim=1).clamp_min(1e-6)).mean())))
 return result,float(o['gamma'])
def arrays(root):
 with np.load(Path(root)/'official_trial_means.npz') as d:return {k:d[k] for k in d.files}
def normalize(data,trainmask,mask):
 mean=data['x'][trainmask].mean(0);std=data['x'][trainmask].std(0).clip(1e-6)
 return torch.tensor((data['x'][mask]-mean)/std,device='cuda'),torch.tensor(data['y'][mask],device='cuda'),mean,std

def fit(root,outer,arm,runseed):
 root=Path(root);path=root/'runs'/str(outer)/(arm+'_seed'+str(runseed));path.parent.mkdir(parents=True,exist_ok=True)
 if path.with_suffix('.json').exists():return
 data=arrays(root);sids=sorted(set(data['subject'].tolist()));sources=[s for s in sids if s!=outer];inner=sources[sids.index(outer)%len(sources)]
 tr=(data['subject']!=outer)&(data['subject']!=inner);val=data['subject']==inner
 x,y,_,_=normalize(data,tr,tr);d=torch.tensor(data['subject'][tr],device='cuda');vx,vy,_,_=normalize(data,tr,val)
 seed(runseed);model=Model(arm).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
 init_hash=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
 best=float('inf');best_epoch=1;best_state=None;bad=0;started=time.time();rng=np.random.default_rng(runseed)
 budget=60 if arm=='endpoint' else json.loads((path.parent/('endpoint_seed'+str(runseed)+'.json')).read_text())['epochs']
 for ep in range(budget):
  model.train()
  for ix in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/64))):
   opt.zero_grad();o=model(x[ix]);l=loss(o,y[ix],arm,(ep+1)/60,d[ix]);assert torch.isfinite(l);l.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert torch.isfinite(grad);opt.step();assert float(o['gamma'].detach())<1
  curve,gamma=curves(model,vx,vy);ce=curve[4]['ce']
  if arm!='endpoint' or ce<best-1e-5:
   best=ce;best_epoch=ep+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
  else:bad+=1
  save(path.parent/'progress.json',dict(outer=outer,arm=arm,seed=runseed,phase='source_validation',epoch=ep+1,val_ce=ce))
  if arm=='endpoint' and ep>=9 and bad>=10:break
 model.load_state_dict(best_state);curve,gamma=curves(model,vx,vy)
 save(path.with_suffix('.source_curve.json'),dict(heldout_source_subject=inner,training_subjects=[s for s in sources if s!=inner],outer_excluded=outer,curve=curve,gamma=gamma,best_epoch=best_epoch,geometry=source_geometry(model,x,y,d,vx,vy)))
 # Refit all source subjects; every arm uses endpoint's source-selected epoch count.
 tr=data['subject']!=outer;x,y,mean,std=normalize(data,tr,tr);d=torch.tensor(data['subject'][tr],device='cuda');seed(runseed);model=Model(arm).cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01);rng=np.random.default_rng(runseed);history=[];exposure=hashlib.sha256()
 for ep in range(best_epoch):
  model.train();acc=[];ces=[]
  for ix in np.array_split(rng.permutation(len(y)),int(np.ceil(len(y)/64))):
   exposure.update(ix.tobytes());opt.zero_grad();o=model(x[ix]);l=loss(o,y[ix],arm,(ep+1)/best_epoch,d[ix]);assert torch.isfinite(l);l.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.);assert torch.isfinite(grad);opt.step()
   acc.append(float((o['logits'][4].argmax(1)==y[ix]).float().mean()));ces.append(float(F.cross_entropy(o['logits'][4],y[ix]).detach()))
  history.append(dict(epoch=ep+1,source_accuracy=float(np.mean(acc)),source_ce=float(np.mean(ces))))
  save(path.parent/'progress.json',dict(outer=outer,arm=arm,seed=runseed,phase='refit_sources',epoch=ep+1,epochs=best_epoch))
 model.eval()
 with torch.inference_mode():before=model(x[:8])['logits'][4].cpu()
 weight=path.with_suffix('.pt');torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},mean=mean,std=std,arm=arm),weight)
 model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=False)['state'])
 with torch.inference_mode():after=model(x[:8])['logits'][4].cpu()
 assert torch.equal(before,after)
 save(path.with_suffix('.json'),dict(outer=outer,sources=sources,inner=inner,arm=arm,seed=runseed,epochs=best_epoch,source_validation_ce=best,initialization_sha256=init_hash,exposure_sha256=exposure.hexdigest(),
   source_mean=mean.tolist(),source_std=std.tolist(),checkpoint=str(weight),checkpoint_sha256=sha(weight),exact_reload=True,history=history,seconds=time.time()-started))

def check(root):
 seed(901);x=torch.randn(8,310,device='cuda');y=torch.arange(8,device='cuda')%4
 a=Model('endpoint').cuda();o=a(x);wm,w1,w2,s=o['weights'];z=o['z'][0]
 literal=(o['R']+s*(F.gelu(z@w1.T+a.g1.bias)@w2.T+a.g2.bias))@wm.T+a.mu.bias
 assert torch.allclose(literal,o['z'][1],atol=1e-6,rtol=1e-5)
 b=Model('deep').cuda();b.load_state_dict(a.state_dict());out=b(x);loss(out,y,'deep',1.).backward();assert b.g2.weight.grad.norm()>0
 c=Model('zero_feedback').cuda();c.eval();out=c(x,12);assert all(torch.equal(out['z'][1],v) for v in out['z'][2:])
 d=Model('broyden').cuda().double().eval();xx=torch.randn(2,310,device='cuda',dtype=torch.float64,requires_grad=True)
 assert torch.autograd.gradcheck(lambda v:d(v)['logits'][4],(xx,),eps=1e-6,atol=1e-4,rtol=1e-3,fast_mode=True)
 # Broyden's first update with H0=I equals Picard at the same initial state.
 a=a.double().eval();d.load_state_dict(a.state_dict())
 assert torch.allclose(a(xx)['z'][1],d(xx)['z'][1],atol=1e-12,rtol=1e-10)
 zz=torch.randn(8,32,device='cuda',requires_grad=True);yy=torch.tensor([0,0,0,0,1,1,1,1],device='cuda');dd=torch.tensor([0,0,1,1,0,0,1,1],device='cuda')
 aa,bb=conditional_alignment(zz,yy,dd);gg=torch.autograd.grad(aa+bb,zz)[0];assert torch.isfinite(gg).all() and gg.norm()>0
 save(Path(root)/'checks.json',dict(passed=True,conditional_alignment_gradient=True,literal_original_map=True,deep_supervision_gradient=True,zero_feedback_constant_states=True,broyden_full_unroll_gradcheck=True,broyden_initial_step_matches_original=True))

def main(root):
 root=Path(root);data=arrays(root);subjects=sorted(set(data['subject'].tolist()));manifest=json.loads((root/'manifest.json').read_text());assert sha(root/'official_trial_means.npz')==manifest['data_sha256'];total=len(subjects)*len(SEEDS)*len(ARMS)
 save(root/'PROTOCOL.json',dict(scope='Original-map residual correction x source class-conditional alignment factorial; no PLV/society, NOT forecasting',alignment_weights={'within_class_cross_subject':.05,'class_separation':.05},alignment_labels='SOURCE real labels only; outer subject excluded from all fitting and normalization',
  subjects=subjects,arms=ARMS,seeds=SEEDS,total=total,latent=32,train_steps=4,diagnostic_steps=12,operator_calls_per_prediction=4,
  formula='z[k+1]=W_mu(R+s*g(z[k]))+b_mu',broyden='Damped inverse Broyden second update with norm guards; same original operator, finite unroll, no detach, no implicit differentiation',
  broyden_guarantee='Underlying T remains contractive; accelerated composite iteration is NOT certified contractive or label-correct',
  source_only_normalization=True,epochs='Endpoint source-validation-selected epochs shared by all arms',max_epochs=60,lr=.001,kl_weight=.008,scale_init=.3,
  ce_budget='All arms final CE weight1; alignment treatment adds fixed0.05within+0.05separation; epochs/init/exposure paired',data_sha256=manifest['data_sha256'],code_sha256=sha(__file__),
  caveat='Exploratory static classification on previously studied public data; not a new blind test'))
 check(root)
 for outer in subjects:
  for runseed in SEEDS:
   for arm in ARMS:
    fit(root,outer,arm,runseed);torch.cuda.empty_cache();save(root/'status.json',dict(state='training',models=len(list((root/'runs').glob('*/*_seed*.pt'))),total=total,outer=outer,arm=arm,seed=runseed))
 entries=[]
 for p in (root/'runs').glob('*/*_seed*.json'):
  if p.name.endswith('.source_curve.json'):continue
  r=json.loads(p.read_text());assert sha(r['checkpoint'])==r['checkpoint_sha256'];entries.append(r)
 assert len(entries)==total;save(root/'FINAL_LOCK.json',dict(models=entries,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 results=[]
 for r in entries:
  ck=torch.load(r['checkpoint'],map_location='cpu',weights_only=False);mask=data['subject']==r['outer'];x=torch.tensor((data['x'][mask]-ck['mean'])/ck['std'],device='cuda');y=torch.tensor(data['y'][mask],device='cuda')
  model=Model(r['arm']).cuda();model.load_state_dict(ck['state']);curve,gamma=curves(model,x,y)
  result=dict(outer=r['outer'],arm=r['arm'],seed=r['seed'],accuracy=curve[4]['accuracy'],ce=curve[4]['ce'],curve=curve,gamma=gamma)
  with torch.inference_mode():z=model(x)['logits'][4].cpu().numpy()
  dest=root/'evaluation'/str(r['outer'])/(r['arm']+'_seed'+str(r['seed']));dest.parent.mkdir(parents=True,exist_ok=True)
  np.savez_compressed(dest.with_suffix('.npz'),logits=z,labels=y.cpu().numpy(),session=data['session'][mask],trial=data['trial'][mask]);result['predictions_sha256']=sha(dest.with_suffix('.npz'))
  results.append(result);save(dest.with_suffix('.json'),result);del model;torch.cuda.empty_cache()
 summary={arm:dict(accuracy_pct=100*float(np.mean([r['accuracy'] for r in results if r['arm']==arm])),ce=float(np.mean([r['ce'] for r in results if r['arm']==arm]))) for arm in ARMS}
 save(root/'RESULTS.json',dict(complete=True,summary=summary,results=results));save(root/'status.json',dict(state='complete',models=total))
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.2)
 try:main(sys.argv[1])
 except BaseException:
  save(Path(sys.argv[1])/'status.json',dict(state='failed',traceback=traceback.format_exc()));raise

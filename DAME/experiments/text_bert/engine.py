from pathlib import Path
import random,json,time,hashlib,math
import numpy as np
import torch
import torch.nn.functional as F
from model import Model
from corpus import DOMAINS,sha,write_json

def seed_all(seed):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False

def tokens(root,domain,split,cap=None):
 with np.load(Path(root)/'tokens'/(domain+'_'+split+'.npz')) as a:values={k:a[k][:cap] if cap else a[k] for k in a.files}
 return values

def batch(data,index):return {k:torch.from_numpy(np.array(v[index],copy=True)).long().cuda() for k,v in data.items() if k in ['ids','mask','types','y']}

def score(z,y):
 z=torch.as_tensor(z,dtype=torch.float64);y=torch.as_tensor(y,dtype=torch.long);p=z.argmax(1)
 return dict(accuracy=float((p==y).double().mean()),cross_entropy=float(F.cross_entropy(z,y)),n=len(y))

@torch.inference_mode()
def evaluate(model,data):
 model.eval();outputs=[]
 for start in range(0,len(data['y']),64):
  with torch.autocast('cuda',dtype=torch.bfloat16):z,_=model(batch(data,slice(start,start+64)),1.)
  outputs.append(z.float().cpu().numpy())
 z=np.concatenate(outputs);return z,score(z,data['y'])

def fit(root,target,method,cfg,seed,phase,out,validation=None):
 root=Path(root);out=Path(out);receipt_path=out.with_suffix('.json')
 if receipt_path.exists():return json.loads(receipt_path.read_text())
 sources=[d for d in DOMAINS if d!=target and (phase=='final' or d!=validation)]
 assert target not in sources and (phase=='final' or validation!=target)
 cap=8192 if phase=='final' else 512;epochs=3 if phase=='final' else 2
 seed_all(seed);model=Model(root/'model',method,len(sources),cfg['scale'],cfg['beta']).cuda()
 data=[tokens(root,d,'train',cap) for d in sources];n=len(data[0]['y']);assert all(len(d['y'])==n for d in data)
 encoder=list(model.encoder.parameters());heads=[p for name,p in model.named_parameters() if not name.startswith('encoder.')]
 optimizer=torch.optim.AdamW([dict(params=encoder,lr=cfg['lr']),dict(params=heads,lr=cfg['lr']*10)],weight_decay=.01)
 per_domain=8;steps=math.ceil(n/per_domain);total=steps*epochs;rng=np.random.default_rng(seed+271828)
 history=[];started=time.time();exposure=hashlib.sha256();q=torch.ones(len(sources),device='cuda')/len(sources);peak_gamma=0.;encoder_grad=False
 for epoch in range(epochs):
  model.train();orders=[rng.permutation(n) for d in sources];sums={};seen=0
  for step in range(steps):
   indexes=[order[step*per_domain:(step+1)*per_domain] for order in orders]
   merged={k:np.concatenate([d[k][ix] for d,ix in zip(data,indexes)]) for k in ['ids','mask','types','y']}
   b=batch(merged,slice(None));domain=torch.cat([torch.full((len(ix),),i,device='cuda',dtype=torch.long) for i,ix in enumerate(indexes)])
   for i,ix in enumerate(indexes):exposure.update(str(i).encode());exposure.update(ix.tobytes())
   progress=(epoch*steps+step+1)/total
   factor=min(1.,progress/.1)*max(0.,1-progress) if progress<1 else 1/total
   optimizer.param_groups[0]['lr']=cfg['lr']*factor;optimizer.param_groups[1]['lr']=cfg['lr']*10*factor
   optimizer.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.bfloat16):logits,audit=model(b,progress)
   each=F.cross_entropy(logits.float(),b['y'],reduction='none');loss=each.mean()
   if method=='dann_dg':loss=loss+.1*F.cross_entropy(audit['domain_logits'].float(),domain)
   elif method=='coral':
    z=audit['representation'].float();means=[];covs=[]
    for i in range(len(sources)):
     v=z[domain==i];mean=v.mean(0);center=v-mean;means.append(mean);covs.append(center.T@center/max(1,len(v)-1))
    penalties=[(means[i]-means[j]).square().mean()+(covs[i]-covs[j]).square().mean() for i in range(len(sources)) for j in range(i)]
    loss=loss+torch.stack(penalties).mean()
   elif method=='groupdro':
    group=torch.stack([each[domain==i].mean() for i in range(len(sources))])
    with torch.no_grad():q.mul_(torch.exp(.01*group.detach()));q.div_(q.sum())
    loss=(q*group).sum()
   loss=loss+model.extra_loss(audit,progress);assert torch.isfinite(loss)
   loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.);assert torch.isfinite(grad)
   if not encoder_grad:encoder_grad=any(p.grad is not None and float(p.grad.norm())>0 for p in encoder)
   optimizer.step();count=len(b['y']);seen+=count
   if 'gamma' in audit:
    peak_gamma=max(peak_gamma,float(audit['gamma'].detach()));assert peak_gamma<1
   for k,v in dict(ce=float(each.mean().detach()),loss=float(loss.detach()),accuracy=float((logits.argmax(1)==b['y']).float().mean())).items():sums[k]=sums.get(k,0.)+v*count
  history.append(dict(epoch=epoch+1,examples=seen,**{k:v/seen for k,v in sums.items()}))
  write_json(out.parent/'progress.json',dict(phase=phase,target=target,method=method,seed=seed,epoch=epoch+1,seconds=time.time()-started,last=history[-1]))
 assert encoder_grad
 receipt=dict(target=target,sources=sources,method=method,cfg=cfg,seed=seed,phase=phase,cap=cap,epochs=epochs,history=history,
   encoder_fully_trainable=True,encoder_gradient_verified=True,peak_gamma=peak_gamma,exposure_sha256=exposure.hexdigest(),seconds=time.time()-started)
 out.parent.mkdir(parents=True,exist_ok=True)
 if phase=='tune':
  z,metrics=evaluate(model,tokens(root,validation,'dev',512));receipt.update(validation=metrics,validation_domain=validation)
  np.savez_compressed(out.with_suffix('.validation.npz'),logits=z,labels=tokens(root,validation,'dev',512)['y'])
 else:
  model.eval();probe=batch(data[0],slice(0,4))
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):expected=model(probe,1.)[0].float().cpu()
  path=out.with_suffix('.pt');temp=out.with_suffix('.pt.part')
  torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},receipt=receipt),temp);temp.replace(path)
  # Strict load validates saved keys/values; same module avoids a second encoder on GPU.
  state=torch.load(path,map_location='cpu',weights_only=False)['state'];model.load_state_dict(state,strict=True)
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):actual=model(probe,1.)[0].float().cpu()
  assert torch.equal(expected,actual),'Checkpoint reload mismatch'
  receipt.update(checkpoint=str(path),checkpoint_sha256=sha(path),exact_reload=True)
 write_json(receipt_path,receipt);return receipt

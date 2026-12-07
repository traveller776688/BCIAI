"""Source-only fitting, source-only selection, and separately locked outer evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import json,hashlib,math,time,random,copy
import numpy as np
import torch
import torch.nn.functional as F
from model import Model,BASELINES,auxiliary
from corpus import DOMAINS,sha,write_json

def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False

def load_domain(root,domain,split,cap=None):
    assert domain in DOMAINS and split in ['train','dev']
    prefix=Path(root)/'cache'/(domain+'_'+split)
    meta=json.loads(prefix.with_suffix('.json').read_text())
    x=np.load(str(prefix)+'.features.npy',mmap_mode='r')
    rows=json.loads(Path(str(prefix)+'.labels.json').read_text())
    n=len(rows) if cap is None else min(len(rows),cap)
    assert x.shape==(len(rows),13,3584) and meta['rows']==len(rows)
    assert all(r['genre']==domain for r in rows)
    return dict(x=x[:n],y=np.array([r['y'] for r in rows[:n]],dtype=np.int64),rows=rows[:n],manifest=meta)

def common_state(model):
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.startswith(('projection.','base_fusion.','classifier.'))}

def initialize(method,seed,domains):
    seed_all(seed);reference=Model(method='original',domains=domains)
    seed_all(seed);model=Model(method=method,domains=domains)
    values=model.state_dict();base=reference.state_dict()
    for key in values:
        if key in ['water.raw_scale','water.log_kl_w']:continue
        if method=='no_community' and key=='society.community_mask':continue
        if key in base and values[key].shape==base[key].shape:values[key]=base[key].clone()
    model.load_state_dict(values)
    if method=='untied_mu':
        with torch.no_grad():model.water.feedback_mu.weight.copy_(model.water.mu.weight)
    del reference
    return model.cuda()

def state_hash(state):
    h=hashlib.sha256()
    for key,value in sorted(state.items()):h.update(key.encode());h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def fit(root,method,sources,lr,seed,epochs,cap,out,phase,target):
    root=Path(root);out=Path(out)
    assert target not in sources and phase in ['tune','final']
    if out.with_suffix('.json').exists():return json.loads(out.with_suffix('.json').read_text())
    model=initialize(method,seed,len(sources));shared_hash=state_hash(common_state(model))
    data=[load_domain(root,d,'train',cap) for d in sources]
    # Exactly equal source-domain exposure and order across all methods in a seed.
    counts=[len(d['y']) for d in data];assert len(set(counts))==1
    n=counts[0];per_domain=64;steps=math.ceil(n/per_domain);total=steps*epochs
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    generator=np.random.default_rng(seed+271828);q=torch.ones(len(sources),device='cuda')/len(sources)
    history=[];started=time.time();peak_gamma=0.;max_grad=0.;trace=hashlib.sha256()
    for epoch in range(epochs):
        model.train();orders=[generator.permutation(n) for _ in sources]
        sums={};seen=0
        for step in range(steps):
            indexes=[order[step*per_domain:min((step+1)*per_domain,n)] for order in orders]
            arrays=[np.asarray(d['x'][ix]) for d,ix in zip(data,indexes)]
            x=torch.from_numpy(np.concatenate(arrays)).cuda(non_blocking=False)
            y=torch.from_numpy(np.concatenate([d['y'][ix] for d,ix in zip(data,indexes)])).cuda()
            domain=torch.cat([torch.full((len(ix),),i,device='cuda',dtype=torch.long) for i,ix in enumerate(indexes)])
            for i,ix in enumerate(indexes):trace.update(str(i).encode());trace.update(ix.tobytes())
            progress=(epoch*steps+step+1)/total
            optimizer.zero_grad(set_to_none=True);logits,audit=model(x,progress)
            each=F.cross_entropy(logits,y,reduction='none');loss=each.mean()
            if method=='dann_dg':loss=loss+.1*F.cross_entropy(audit['domain_logits'],domain)
            elif method=='coral':
                z=audit['representation'];means=[];covs=[]
                for i in range(len(sources)):
                    zi=z[domain==i];mean=zi.mean(0);centered=zi-mean
                    means.append(mean);covs.append(centered.T@centered/max(1,len(zi)-1))
                penalty=0.;pairs=0
                for i in range(len(sources)):
                    for j in range(i):
                        penalty=penalty+(means[i]-means[j]).square().mean()+(covs[i]-covs[j]).square().mean();pairs+=1
                loss=loss+penalty/max(1,pairs)
            elif method=='groupdro':
                group_losses=torch.stack([each[domain==i].mean() for i in range(len(sources))])
                with torch.no_grad():q.mul_(torch.exp(.01*group_losses.detach()));q.div_(q.sum())
                loss=(q*group_losses).sum()
            loss=loss+auxiliary(audit,method,progress)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss '+method)
            loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(grad):raise RuntimeError('Nonfinite gradient '+method)
            max_grad=max(max_grad,float(grad));optimizer.step()
            if 'gamma' in audit:
                gamma=float(audit['gamma'].detach());peak_gamma=max(peak_gamma,gamma)
                if method not in ['no_spectral','v19_control'] and gamma>=1:raise RuntimeError('Contraction certificate violated')
            size=len(y);seen+=size
            values={'ce':float(each.detach().mean()),'loss':float(loss.detach()),'source_accuracy':float((logits.argmax(1)==y).float().mean())}
            values.update({k:float(v.detach()) for k,v in audit.items() if v.numel()==1})
            for key,value in values.items():sums[key]=sums.get(key,0.)+value*size
        model.source_epoch_end()
        history.append(dict(epoch=epoch+1,source_examples=seen,**{k:v/seen for k,v in sums.items()}))
        write_json(out.parent/'progress.json',dict(method=method,phase=phase,target=target,seed=seed,epoch=epoch+1,epochs=epochs,seconds=time.time()-started,last=history[-1]))
    model.eval()
    probe=torch.from_numpy(np.array(data[0]['x'][:8],copy=True)).cuda()
    with torch.inference_mode():expected=model(probe,1.)[0].cpu()
    checkpoint=dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},method=method,domains=len(sources),seed=seed,
                    sources=sources,target=target,phase=phase,lr=lr,epochs=epochs,cap=cap,progress_at_eval=1.)
    out.parent.mkdir(parents=True,exist_ok=True);weight_path=out.with_suffix('.pt');tmp=out.with_suffix('.pt.part');torch.save(checkpoint,tmp);tmp.replace(weight_path)
    reload=Model(method=method,domains=len(sources)).cuda();reload.load_state_dict(torch.load(weight_path,map_location='cpu',weights_only=False)['state']);reload.eval()
    with torch.inference_mode():observed=reload(probe,1.)[0].cpu()
    assert torch.equal(expected,observed),'Checkpoint exact reload gate failed'
    receipt=dict(method=method,phase=phase,target=target,sources=sources,seed=seed,lr=lr,epochs=epochs,cap=cap,
                 source_examples_per_epoch=sum(counts),history=history,seconds=time.time()-started,shared_initialization_sha256=shared_hash,
                 exposure_sha256=trace.hexdigest(),peak_gamma=peak_gamma,max_gradient_norm_before_clip=max_grad,
                 parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 checkpoint_sha256=sha(weight_path),checkpoint=str(weight_path),exact_reload=True,
                 source_feature_manifests={d:x['manifest']['features_sha256'] for d,x in zip(sources,data)})
    write_json(out.with_suffix('.json'),receipt);return receipt

def metrics(logits,y):
    values=torch.as_tensor(logits,dtype=torch.float64);labels=torch.as_tensor(y,dtype=torch.long)
    predicted=values.argmax(1);acc=float((predicted==labels).double().mean())
    f1=[]
    for c in range(3):
        tp=int(((predicted==c)&(labels==c)).sum());fp=int(((predicted==c)&(labels!=c)).sum());fn=int(((predicted!=c)&(labels==c)).sum())
        f1.append(2*tp/max(1,2*tp+fp+fn))
    return dict(accuracy=acc,cross_entropy=float(F.cross_entropy(values,labels)),macro_f1=float(np.mean(f1)),n=len(y),label_counts=np.bincount(y,minlength=3).tolist())

def predict(root,receipt,domain,split='dev',cap=None,allow_target=False):
    if not allow_target:assert domain in receipt['sources'] or (receipt['phase']=='tune' and domain!=receipt['target'])
    else:assert receipt['phase']=='final' and domain==receipt['target'] and (Path(root)/'FINAL_LOCK.json').exists()
    data=load_domain(root,domain,split,cap);checkpoint=torch.load(receipt['checkpoint'],map_location='cpu',weights_only=False)
    assert sha(receipt['checkpoint'])==receipt['checkpoint_sha256']
    model=Model(method=receipt['method'],domains=len(receipt['sources'])).cuda();model.load_state_dict(checkpoint['state']);model.eval()
    before=state_hash(model.state_dict());outputs=[];audits=[]
    with torch.inference_mode():
        for start in range(0,len(data['y']),128):
            x=torch.from_numpy(np.array(data['x'][start:start+128],copy=True)).cuda()
            logits,audit=model(x,1.);outputs.append(logits.cpu().numpy())
            audits.append({k:float(v) for k,v in audit.items() if v.numel()==1})
    assert state_hash(model.state_dict())==before,'Evaluation mutated model state'
    logits=np.concatenate(outputs);result=metrics(logits,data['y'])
    result['audit']={k:float(np.mean([a[k] for a in audits])) for k in audits[0]}
    return logits,data,result

"""AAAI DMMR evaluation reproduction + original-map DAME and IRNO-inspired controls.

Target labels select epochs by explicit user authorization. These results MUST NOT
be described as source-only model selection or a blind domain-generalization test.
"""
from pathlib import Path
import copy, hashlib, json, os, random, sys, time, traceback
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'official'))
import model as official

ARMS = ['erm', 'dame', 'zero_feedback', 'dame_align', 'broyden', 'broyden_align', 'deep',
        'masked_control', 'irno_ce', 'irno_recon', 'irno_spectral', 'irno_fixed_ms', 'irno_adaptive_ms', 'dmmr']
SEED = 3
BATCH = 256
EPOCHS = 500
ITERATIONS = 3

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, obj):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + '.tmp'); tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(p)

def seed(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n); torch.cuda.manual_seed_all(n)
    torch.set_num_threads(2); torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def normalized_subject(sid, device='cuda'):
    with np.load(ROOT / 'data' / f'subject_{sid:02d}.npz') as d:
        starts = d['starts']; frames = d['frames']
        x = torch.tensor(frames[starts[:, None] + np.arange(10)[None, :]])
        labels = torch.tensor(d['labels'], dtype=torch.long)
        trials = d['trials'].copy()
    low = x.amin(0); high = x.amax(0); span = high - low
    # Exactly official normalize(..., select_dim=0), except an explicit zero-range guard.
    assert (span > 0).all(), 'Official unguarded normalization would be non-finite; inspect before claiming matching'
    x = (x - low) / span
    assert torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1
    return dict(x=x.to(device), y=labels.to(device), trials=trials, starts=starts,
                normalization_sha256=hashlib.sha256(low.numpy().tobytes()+high.numpy().tobytes()).hexdigest())

def spectral_weight(layer):
    sigma = torch.linalg.matrix_norm(layer.weight, 2)
    return layer.weight / sigma.clamp_min(1), sigma / sigma.clamp_min(1)

def causal_average(x, width):
    cumulative = F.pad(x.cumsum(1), (0, 0, 1, 0))
    end = torch.arange(1, x.shape[1]+1, device=x.device)
    start = (end-width).clamp_min(0)
    return (cumulative[:, end] - cumulative[:, start]) / (end-start)[None, :, None]

class DAME(nn.Module):
    def __init__(self, arm, cuda=True):
        super().__init__(); self.arm = arm
        self.attentionLayer = official.Attention(cuda, 310)
        self.sharedEncoder = official.Encoder(310, 64, 1)
        self.base_head = nn.Sequential(nn.Linear(64,64,bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64,4))
        self.mu = nn.Linear(64,32); self.lv = nn.Linear(64,32)
        self.g1 = nn.Linear(32,64); self.g2 = nn.Linear(64,64)
        self.raw_s = nn.Parameter(torch.tensor(float(np.arctanh(.3/.75))))
        self.classifier = nn.Sequential(nn.Linear(32,64,bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64,4))
        # Decoder queried at 10 physical temporal positions and 310 electrode-band coordinates.
        # It has no direct connection to unmasked inputs or target labels.
        self.decoder = nn.Linear(32, 10*310)
        self.scale_gate = nn.Linear(64,4)
        nn.init.zeros_(self.scale_gate.weight); nn.init.zeros_(self.scale_gate.bias)

    def encode(self, x):
        return self.sharedEncoder(self.attentionLayer(x,len(x),10))[0]

    def forward(self, x, steps=4):
        R = self.encode(x); gates = None
        if self.arm in ['irno_fixed_ms', 'irno_adaptive_ms']:
            views = torch.stack([R] + [self.encode(causal_average(x,w)) for w in [3,5,10]], 1)
            gates = self.scale_gate(R).softmax(-1) if self.arm == 'irno_adaptive_ms' else torch.full((len(x),4),.25,device=x.device)
            R = (views * gates[:,:,None]).sum(1)
        if self.arm == 'erm':
            return dict(logits=[self.base_head(R)], z=[R], kl=R.sum()*0, gamma=R.sum()*0, gates=gates)
        wm,nm = spectral_weight(self.mu); w1,n1 = spectral_weight(self.g1); w2,n2 = spectral_weight(self.g2)
        s = .75*self.raw_s.tanh()
        if self.arm == 'zero_feedback': s = s*0
        mu = F.linear(R,wm,self.mu.bias); lv = self.lv(R).clamp(-10,10)
        kl = .5*(mu.square()+lv.exp()-lv-1).sum(-1).mean()
        z = mu + (.5*lv).exp()*torch.randn_like(mu) if self.training else mu
        zs=[z]; eye=torch.eye(32,device=x.device,dtype=x.dtype)[None]
        H=eye.expand(len(x),-1,-1); previous_z=previous_f=None
        for k in range(steps):
            g=F.linear(F.gelu(F.linear(z,w1,self.g1.bias)),w2,self.g2.bias)
            mapped=F.linear(R+s*g,wm,self.mu.bias)
            if self.arm.startswith('broyden'):
                f=z-mapped
                if previous_z is not None:
                    dx=z-previous_z; dy=f-previous_f; hy=(H@dy[:,:,None]).squeeze(-1)
                    updated=H+(dx-hy)[:,:,None]*dy[:,None,:]/(dy.square().sum(1)[:,None,None]+1e-6)
                    offset=updated-eye; size=offset.flatten(1).norm(dim=1).clamp_min(1e-8)
                    H=eye+offset*(2/size).clamp_max(1)[:,None,None]
                direction=(H@f[:,:,None]).squeeze(-1)
                direction=direction*(2*f.norm(dim=1)/direction.norm(dim=1).clamp_min(1e-8)).clamp_max(1)[:,None]
                previous_z=z; previous_f=f; z=z-direction
            else: z=mapped
            zs.append(z)
        return dict(logits=[self.classifier(v) for v in zs[1:]],z=zs,kl=kl,gamma=s.abs()*nm*n1*n2*1.13,gates=gates,R=R,weights=(wm,w1,w2,s))

def residual(model, output):
    if model.arm=='erm': return 0.
    wm,w1,w2,s=output['weights']; z=output['z'][-1]
    g=F.linear(F.gelu(F.linear(z,w1,model.g1.bias)),w2,model.g2.bias)
    return float((F.linear(output['R']+s*g,wm,model.mu.bias)-z).norm(dim=1).mean())

def alignment(z, y, sid, bank):
    # Source-only conditional prototype bank; equal weight per represented source person.
    z=F.normalize(z,dim=1); penalties=[]; updates=[]; prototypes=[]
    for c in range(4):
        if not (y==c).any(): continue
        p=z[y==c].mean(0); prototypes.append(p); updates.append((c,p.detach()))
        other=[v for (s,label),v in bank.items() if s!=sid and label==c]
        if other: penalties.append((p-torch.stack(other).mean(0)).square().sum())
    intra=torch.stack(penalties).mean() if penalties else z.sum()*0
    if len(prototypes)>1:
        p=F.normalize(torch.stack(prototypes),dim=1); sim=p@p.T
        inter=F.relu(sim[~torch.eye(len(p),device=p.device,dtype=torch.bool)]-.2).mean()
    else: inter=z.sum()*0
    for c,p in updates:
        old=bank.get((sid,c)); bank[(sid,c)]=p if old is None else .9*old+.1*p
    return .05*intra+.05*inter

def losses(model, output, y, clean, arm, epoch, sid, bank):
    ce=F.cross_entropy(output['logits'][-1],y)
    if arm=='deep' or arm.startswith('irno_'):
        ce=.7*ce+.3*torch.stack([F.cross_entropy(v,y) for v in output['logits'][:-1]]).mean()
    total=ce+.008*min(1.,(epoch+1)/(EPOCHS*.3))*output['kl']
    metrics=dict(ce=float(ce.detach()),kl=float(output['kl'].detach()),reconstruction=0.,spectral=0.)
    if arm in ['dame_align','broyden_align']:
        total=total+alignment(output['z'][-1],y,sid,bank)
    if arm in ['irno_recon','irno_spectral','irno_fixed_ms','irno_adaptive_ms']:
        recs=[model.decoder(z).reshape(-1,10,310) for z in output['z'][1:]]
        rec=torch.stack([F.mse_loss(v,clean) for v in recs]).mean()
        total=total+.1*rec; metrics['reconstruction']=float(rec.detach())
        if arm!='irno_recon':
            truth=torch.fft.rfft(clean,dim=1,norm='ortho').abs()
            freq=torch.linspace(0,1,truth.shape[1],device=truth.device)[None,:,None]
            terms=[]
            for k,prediction in enumerate(recs,1):
                amplitude=torch.fft.rfft(prediction,dim=1,norm='ortho').abs()
                weights=1+(k/4)*4*freq.square(); weights=weights/weights.mean()
                terms.append(((amplitude-truth).square()*weights).mean())
            spec=torch.stack(terms).mean(); total=total+.1*spec; metrics['spectral']=float(spec.detach())
    assert torch.isfinite(total)
    return total,metrics

@torch.inference_mode()
def evaluate(model, data, official_model=False):
    model.eval(); predictions=[]; residuals=[]; gammas=[]; gates=[]
    for start in range(0,len(data['y']),BATCH):
        x=data['x'][start:start+BATCH]
        if official_model:
            r=model.sharedEncoder(model.attentionLayer(x,len(x),10))[0]
            logits=model.cls_fc(r)
        else:
            o=model(x); logits=o['logits'][-1]; residuals.append(residual(model,o)); gammas.append(float(o['gamma']))
            if o['gates'] is not None: gates.append(o['gates'].cpu())
        predictions.append(logits.cpu())
    logits=torch.cat(predictions); labels=data['y'].cpu(); retained=len(labels)//BATCH*BATCH
    predicted=logits.argmax(1)
    trial_acc=[]
    for t in np.unique(data['trials']):
        mask=torch.tensor(data['trials']==t)
        trial_acc.append(float(logits[mask].mean(0).argmax()==labels[mask][0]))
    return dict(accuracy=float((predicted[:retained]==labels[:retained]).float().mean()),
                full_accuracy=float((predicted==labels).float().mean()),trial_accuracy=float(np.mean(trial_acc)),
                ce=float(F.cross_entropy(logits,labels)),official_samples=retained,full_samples=len(labels),
                residual=float(np.mean(residuals)) if residuals else None,gamma=max(gammas) if gammas else None,
                scale_weights=torch.cat(gates).mean(0).tolist() if gates else None),logits.numpy()

def batch_indices(data, sources, rng, exposure, stream):
    if not stream:
        stream['permutations']={s:rng.permutation(len(data[s]['y'])) for s in sources}
        stream['positions']={s:0 for s in sources}
    permutations=stream['permutations']; positions=stream['positions']
    for iteration in range(ITERATIONS):
        batch={}
        for sid in sources:
            if positions[sid]+BATCH>len(permutations[sid]):
                permutations[sid]=rng.permutation(len(data[sid]['y'])); positions[sid]=0
            ix=permutations[sid][positions[sid]:positions[sid]+BATCH]; positions[sid]+=BATCH
            exposure.update(np.asarray([sid],dtype=np.int64).tobytes()+ix.tobytes())
            batch[sid]=(data[sid]['x'][ix],data[sid]['y'][ix])
        yield iteration,batch

def pretrained(outer, sources, data, folder):
    dest=folder/'pretrained.pt'
    if dest.exists():
        value=torch.load(dest,map_location='cpu',weights_only=False)
        base=official.DMMRPreTrainingModel(True,14,4,BATCH,10).cuda(); base.load_state_dict(value['state']); return base
    seed(SEED); base=official.DMMRPreTrainingModel(True,14,4,BATCH,10).cuda()
    opt=torch.optim.Adam(base.parameters(),lr=.001,weight_decay=.0005)
    rng=np.random.default_rng(SEED); exposure=hashlib.sha256(); began=time.time(); stream={}
    for epoch in range(400):
        base.train(); last_loss=None
        for iteration,batch in batch_indices(data,sources,rng,exposure,stream):
            pools={(s,c):torch.where(batch[s][1]==c)[0].tolist() for s in sources for c in range(4)}
            assert all(pools.values()), 'Official random correspondence requires every class in each source batch'
            m=2/(1+np.exp(-10*float(iteration+1+epoch*3)/400/3))-1
            for domain,sid in enumerate(sources):
                x,y=batch[sid]; correspond=[]
                for other in sources:
                    ix=[random.choice(pools[(other,int(c))]) for c in y.tolist()]
                    correspond.append(batch[other][0][ix])
                opt.zero_grad(set_to_none=True)
                rec,sim=base(x,torch.cat(correspond),torch.full((BATCH,),domain,device='cuda',dtype=torch.long),m,mark=domain)
                loss=rec+.05*sim; assert torch.isfinite(loss); loss.backward(); opt.step(); last_loss=float(loss.detach())
        save(folder/'progress.json',dict(outer=outer,arm='dmmr',phase='official_pretraining',epoch=epoch+1,epochs=400,loss=last_loss,seconds=time.time()-began))
        if (epoch+1)%20==0: print(json.dumps(dict(outer=outer,arm='dmmr',pretrain_epoch=epoch+1,seconds=time.time()-began)),flush=True)
    torch.save(dict(state={k:v.cpu() for k,v in base.state_dict().items()},sources=sources,epochs=400,exposure_sha256=exposure.hexdigest()),dest)
    return base

def fit(outer,arm):
    folder=ROOT/'runs'/f'{outer:02d}'/arm; folder.mkdir(parents=True,exist_ok=True)
    if (folder/'receipt.json').exists(): return
    began=time.time(); data={s:normalized_subject(s) for s in range(1,16)}
    sources=[s for s in range(1,16) if s!=outer]; seed(SEED)
    if arm=='dmmr':
        base=pretrained(outer,sources,data,folder)
        model=official.DMMRFineTuningModel(True,base,14,4,BATCH,10).cuda()
        del base
        seed(SEED+1)  # explicitly recorded RNG reset; avoids dependence on resumed pretraining RNG
    else: model=DAME(arm).cuda()
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0005)
    rng=np.random.default_rng(SEED); mask_rng=torch.Generator(device='cuda').manual_seed(303)
    exposure=hashlib.sha256(); bank={}; history=[]; best=-1.; best_epoch=0; stream={}; initial=hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    for epoch in range(EPOCHS):
        model.train(); last={}
        for iteration,batch in batch_indices(data,sources,rng,exposure,stream):
            for sid in sources:
                clean,y=batch[sid]; x=clean
                if arm=='masked_control' or arm.startswith('irno_'):
                    mask=torch.rand((len(x),10,1),device=x.device,generator=mask_rng)<.2
                    x=x.masked_fill(mask,0)
                opt.zero_grad(set_to_none=True)
                if arm=='dmmr':
                    _,_,loss=model(x,y[:,None]); last=dict(ce=float(loss.detach()))
                else:
                    o=model(x); assert float(o['gamma'].detach())<1
                    loss,last=losses(model,o,y,clean,arm,epoch,sid,bank)
                assert torch.isfinite(loss); loss.backward()
                assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
                opt.step()
        metrics,logits=evaluate(model,data[outer],arm=='dmmr')
        history.append(dict(epoch=epoch+1,**metrics,training_last_batch=last))
        if metrics['accuracy']>best:
            best=metrics['accuracy']; best_epoch=epoch+1
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            torch.save(dict(state=state,outer=outer,arm=arm,epoch=best_epoch,metrics=metrics,selection='TARGET-TEST-BEST official retained-window accuracy'),folder/'best.pt')
            np.savez_compressed(folder/'best_predictions.npz',logits=logits,labels=data[outer]['y'].cpu().numpy(),trials=data[outer]['trials'],starts=data[outer]['starts'])
        save(folder/'history.json',history)
        save(folder/'progress.json',dict(outer=outer,arm=arm,phase='finetuning',epoch=epoch+1,epochs=EPOCHS,best_accuracy=best,best_epoch=best_epoch,last=metrics,seconds=time.time()-began))
        if (epoch+1)%20==0: print(json.dumps(dict(outer=outer,arm=arm,epoch=epoch+1,best=best,seconds=time.time()-began)),flush=True)
    checkpoint=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['state']); final,predictions=evaluate(model,data[outer],arm=='dmmr')
    with np.load(folder/'best_predictions.npz') as stored: assert np.array_equal(stored['logits'],predictions)
    save(folder/'receipt.json',dict(complete=True,outer=outer,arm=arm,seed=SEED,epochs=EPOCHS,best_epoch=best_epoch,metrics=final,
         initialization_sha256=initial,exposure_sha256=exposure.hexdigest(),checkpoint_sha256=sha(folder/'best.pt'),predictions_sha256=sha(folder/'best_predictions.npz'),
         code_sha256=sha(__file__),source_subjects=sources,target_statistics_used=True,target_labels_used_for_epoch_selection=True,
         target_labels_used_for_gradient=False,normalization_sha256={s:d['normalization_sha256'] for s,d in data.items()},seconds=time.time()-began,exact_reload=True))

def check():
    seed(901); x=torch.randn(4,10,310,device='cuda'); a=DAME('dame').cuda().eval(); o=a(x)
    wm,w1,w2,s=o['weights']; z=o['z'][0]
    literal=F.linear(o['R']+s*F.linear(F.gelu(F.linear(z,w1,a.g1.bias)),w2,a.g2.bias),wm,a.mu.bias)
    assert torch.allclose(literal,o['z'][1],atol=1e-6,rtol=1e-5)
    b=DAME('broyden').cuda().eval(); b.load_state_dict(a.state_dict()); assert torch.allclose(o['z'][1],b(x)['z'][1],atol=1e-6,rtol=1e-5)
    for arm in ['dame','zero_feedback','dame_align','broyden','broyden_align','deep','masked_control','irno_ce','irno_recon','irno_spectral','irno_fixed_ms','irno_adaptive_ms']:
        model=DAME(arm).cuda().train(); clean=torch.rand(8,10,310,device='cuda'); output=model(clean*.8)
        loss,_=losses(model,output,torch.arange(8,device='cuda')%4,clean,arm,1,1,{})
        loss.backward(); assert model.g2.weight.grad is not None
        if arm=='irno_adaptive_ms': assert model.scale_gate.weight.grad.norm()>0
        if arm in ['irno_recon','irno_spectral','irno_fixed_ms','irno_adaptive_ms']: assert model.decoder.weight.grad.norm()>0
    # Verify numpy-generated windows and normalization against the untouched official helpers.
    import preprocess
    d=normalized_subject(1,'cpu')
    with np.load(ROOT/'data/subject_01.npz') as packed:
        raw=torch.tensor(packed['frames'][packed['starts'][:,None]+np.arange(10)[None,:]])
    assert torch.equal(d['x'],preprocess.normalize(raw))
    manifest=json.loads((ROOT/'data_manifest.json').read_text())
    assert len(d['x'])==next(v['windows'] for v in manifest['files'] if v['subject']==1)
    save(ROOT/'checks.json',dict(passed=True,literal_original_formula=True,finite_unroll_backward=True,broyden_first_step_equal=True,
         irno_decoder_and_adaptive_gate_gradients=True,official_normalization_exact=True,temporal_fft_axis=1,latent_fft_used=False))

def protocol():
    return dict(dataset='SEED-IV',session=1,classes=4,subjects=list(range(1,16)),arms=ARMS,seed=3,total_models=15*len(ARMS),
        feature='DE_LDS 62x5, ten successive released feature frames, sliding stride1 within each trial',
        normalization='Per-subject MinMax over all windows at each [position,channel-band], including target subject',
        selection='Best TARGET-TEST accuracy across 500 epochs (explicitly authorized AAAI reference setting); NO source-only model-selection claim',
        primary_metric='Window accuracy on first floor(N/256)*256 windows, matching official test drop_last',
        secondary_metrics=['all-window accuracy','equal-trial accuracy from mean logits'],
        evaluation_caveat='Target-statistics preprocessing plus target-label checkpoint selection; not a blind/strict inductive DG estimate',
        train=dict(optimizer='Adam',lr=.001,weight_decay=.0005,batch_per_subject=256,iterations_per_epoch=3,source_subjects=14,epochs=500),
        dmmr=dict(official_pretraining_epochs=400,beta=.05,official_revision=json.loads((ROOT/'official_manifest.json').read_text())['revision'],
                   deviations=['NumPy RNG generates matched source batch permutations instead of DataLoader global torch RNG','Fine-tuning RNG reset seed4 after pretraining for deterministic resumption','No extra random.choice(set(tensor)) copy; uniform source-class index sampling is equivalent in distribution','All-window secondary evaluation added; primary retained windows unchanged']),
        dame=dict(formula='z[k+1]=W_mu(R+s*g(z[k]))+b_mu',R=64,latent=32,steps=4,no_direct_classifier_bypass=True,full_unroll=True,implicit_gradient=False,kl=.008,initial_scale=.3,
                  backbone='Official ABP + single-layer LSTM64, trained from scratch for all non-DMMR arms',
                  alignment='Source-only EMA conditional prototypes .05 plus class-separation margin .2 weight .05',
                  broyden='Guarded inverse-Broyden2 residual updates; underlying map contractive, accelerated composite has no contraction proof'),
        irno=dict(scope='IRNO-inspired DAME ablations, not reproduction of physical-field IRNO benchmark',
                  controls=['masked_control versus irno_ce: shared intermediate CE','irno_ce versus irno_recon: per-round field reconstruction','irno_recon versus irno_spectral: progressive temporal spectrum weighting','irno_spectral versus irno_fixed_ms: four causal temporal averages','irno_fixed_ms versus irno_adaptive_ms: learned softmax scale gating'],
                  masking='Independent20% time positions, same seeded masks and batch exposure across masked arms; evaluation unmasked',
                  reconstruction='Shared linear z32->10x310 decoder at every iteration; MSE coefficient .1; no raw-input decoder bypass',
                  spectral='Temporal rFFT magnitude MSE at each iteration, weight=(1+4*k/K*f^2)/mean(weight), coefficient .1',
                  spectrum_meaning='Spectrum of DE feature evolution, NOT raw EEG oscillation spectrum; physical frame duration not yet verified',
                  scales=[1,3,5,10],causal=True,forecasting=False,capacity_note='Auxiliary decoder instantiated in every DAME arm; fixed/adaptive multi-scale use same four encoder calls'),
        code_sha256=sha(__file__),data_manifest_sha256=sha(ROOT/'data_manifest.json'),disabled_gpus=[0,1],
        caveat='One official seed for initial matched study; multi-seed confirmation pending; public data previously explored')

if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.2)
    try:
        if sys.argv[1]=='check': check()
        elif sys.argv[1]=='protocol': save(ROOT/'PROTOCOL.json',protocol())
        else: fit(int(sys.argv[1]),sys.argv[2])
    except BaseException:
        print(traceback.format_exc(),flush=True); raise

"""Exploratory mandatory-water follow-up; existing public outer data already observed."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,traceback
import numpy as np
from corpus import DOMAINS,sha,write_json

SEEDS=[11,22,33];LRS=[.0003,.001,.003]
CONFIGS=['water_s'+s+'_b'+b for s in ['005','030','060'] for b in ['000','008']]

def make_protocol(root):
    p=dict(task='Mandatory original-DAME water routing; custom MultiNLI LODO',encoder_frozen=True,
        original_formula='z[t+1]=W_mu(R+s*g_phi(z[t]))+b_mu',steps=4,domains=DOMAINS,seeds=SEEDS,
        families=dict(water='classifier(z_T); every prediction passes deterministic recurrence',
                      null='classifier(z_T) with feedback s=0; same bottleneck and selected settings',
                      rain='classifier(concat(z_T,A)); whole-water output, A uses initial latent attention'),
        removed_bypasses=['base_fusion','direct relation output','direct final-prompt representation to classifier'],
        feature_cache='Unchanged audited study_v1/cache',training=dict(source_cap=8192,epochs=3,batch_per_domain=64),
        hpo=dict(family='water',source_cap=1024,epochs=2,validation_cap=1000,learning_rates=LRS,configs=CONFIGS,
                 selection='Minimum heldout SOURCE-domain CE; null/rain inherit matched water settings'),
        parameter_note='Water/null classifiers use32-dimensional latent; rain classifier uses160-dimensional concatenation',
        contraction='Exact norm clipping and bounded scale; all candidates satisfy gamma<1',
        source_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
        disabled_gpus=['0','1'],allowed_gpus=['2','5','7'],
        final_models=45,source_hpo_trials=90,
        caveat='Exploratory architecture follow-up after observing previous public outer-domain results; not a new blind test. No target-driven config selection within this run.')
    write_json(Path(root)/'PROTOCOL.json',p)

def check(root):
    import torch
    import torch.nn.functional as F
    from model import Model
    from engine import initialize,seed_all,state_hash
    seed_all(731);results={}
    for tag in CONFIGS+['null_s030_b008','rain_s030_b008']:
        model=initialize(tag,11,4);model.eval();x=torch.randn(8,13,3584,device='cuda',dtype=torch.float16)
        seen={}
        hook=model.water.register_forward_hook(lambda mod,inp,out:seen.update(z=out[0],A=out[1]))
        head_hook=model.classifier.register_forward_pre_hook(lambda mod,inp:seen.update(classifier_input=inp[0]))
        logits,audit=model(x,.5)
        expected=torch.cat([seen['z'],seen['A']],-1) if tag.startswith('rain') else seen['z']
        assert torch.equal(seen['classifier_input'],expected)
        assert not hasattr(model,'base_fusion') and not hasattr(model,'rain_proj')
        assert float(audit['gamma'].detach())<1
        loss=F.cross_entropy(logits,torch.arange(8,device='cuda')%3);loss.backward()
        assert model.water.mu.weight.grad is not None and model.water.mu.weight.grad.norm()>0
        feedback_grad=float(model.water.g2.weight.grad.norm())
        if tag.startswith('null'):assert feedback_grad==0
        else:assert feedback_grad>0
        hook.remove();head_hook.remove()
        before=state_hash(model.state_dict())
        with torch.inference_mode():a=model(x,1.)[0];b=model(x,1.)[0]
        assert torch.equal(a,b) and state_hash(model.state_dict())==before
        results[tag]=dict(classifier_receives_only_declared_water_outputs=True,mu_gradient=True,g2_gradient_norm=feedback_grad,gamma=float(audit['gamma'].detach()),exact_eval=True)
    write_json(Path(root)/'checks.json',dict(passed=True,scope='Synthetic route/gradient check, not benchmark accuracy',configs=results))

def train(root,target):
    import torch
    from engine import fit,predict
    torch.cuda.set_per_process_memory_fraction(.09)
    root=Path(root);out=root/'runs'/target;out.mkdir(parents=True,exist_ok=True)
    sources=[d for d in DOMAINS if d!=target];inner=DOMAINS[(DOMAINS.index(target)+1)%5]
    selection_file=out/'SOURCE_SELECTION.json'
    if selection_file.exists():selection=json.loads(selection_file.read_text())
    else:
        candidates=[]
        for tag in CONFIGS:
            for i,lr in enumerate(LRS):
                dest=out/'tune'/(tag+'_lr'+str(i))
                receipt=fit(root,tag,[d for d in sources if d!=inner],lr,101,2,1024,dest,'tune',target)
                val=dest.with_suffix('.validation.json')
                if val.exists():value=json.loads(val.read_text())
                else:
                    _,_,value=predict(root,receipt,inner,cap=1000);write_json(val,value)
                candidates.append(dict(method=tag,lr=lr,ce=value['cross_entropy'],accuracy=value['accuracy']))
                write_json(out/'selection_progress.json',dict(candidates=candidates))
                torch.cuda.empty_cache()
        selection=dict(chosen=min(candidates,key=lambda x:(x['ce'],x['method'],x['lr'])),candidates=candidates,
                       validation_domain=inner,training_domains=[d for d in sources if d!=inner])
        write_json(selection_file,selection)
    best=selection['chosen'];entries=[]
    for family in ['water','null','rain']:
        tag=best['method'].replace('water_',family+'_')
        for seed in SEEDS:
            dest=out/'final'/(family+'_seed'+str(seed))
            receipt=fit(root,tag,sources,best['lr'],seed,3,8192,dest,'final',target)
            entries.append(dict(family=family,method=tag,target=target,seed=seed,file=str(dest.with_suffix('.json')),
                                checkpoint=receipt['checkpoint'],checkpoint_sha256=receipt['checkpoint_sha256']))
            torch.cuda.empty_cache()
    write_json(out/'TRAIN_COMPLETE.json',dict(models=entries,selection_sha256=sha(selection_file)))

def evaluate(root,target):
    import torch
    from engine import predict
    torch.cuda.set_per_process_memory_fraction(.09)
    root=Path(root);lock=json.loads((root/'FINAL_LOCK.json').read_text());out=root/'evaluation'/target;out.mkdir(parents=True,exist_ok=True)
    for entry in lock['models']:
        if entry['target']!=target:continue
        path=out/(entry['family']+'_seed'+str(entry['seed'])+'.json')
        if path.exists():continue
        receipt=json.loads(Path(entry['file']).read_text());assert receipt['checkpoint_sha256']==entry['checkpoint_sha256']
        logits,data,value=predict(root,receipt,target,allow_target=True)
        np.savez_compressed(path.with_suffix('.npz'),logits=logits,labels=data['y'],pair=np.array([r['pair'] for r in data['rows']]))
        value.update(family=entry['family'],method=entry['method'],seed=entry['seed'],target=target,checkpoint_sha256=entry['checkpoint_sha256'],predictions_sha256=sha(path.with_suffix('.npz')))
        write_json(path,value);torch.cuda.empty_cache()
    write_json(out/'EVAL_COMPLETE.json',dict(passed=True))

def gpu_rows():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    result=[]
    for line in raw.splitlines():
        x=[s.strip() for s in line.split(',')]
        if x[0] in ['2','5','7'] and x[3].isdigit():result.append(dict(index=x[0],uuid=x[1],free=int(x[2]),util=int(x[3])))
    return result

def schedule(root,mode):
    root=Path(root);pending=list(DOMAINS);running={};failed=[]
    while pending or running:
        for gpu,job in list(running.items()):
            code=job['process'].poll()
            if code is not None:
                if code:failed.append(dict(target=job['target'],code=code,gpu=gpu))
                del running[gpu]
        if failed and not running:raise RuntimeError(str(failed))
        for gpu in sorted(gpu_rows(),key=lambda x:(x['util'],-x['free'])):
            if failed or not pending:break
            if gpu['index'] in running or gpu['free']<4500:continue
            target=pending.pop(0);env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
            with (root/(mode+'_'+target+'.log')).open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-u',__file__,'--root',str(root),'--mode',mode,'--target',target],cwd=Path(__file__).parent,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
            running[gpu['index']]=dict(process=proc,pid=proc.pid,target=target,uuid=gpu['uuid'])
        write_json(root/'campaign_status.json',dict(state='running_'+mode,pending=pending,failed=failed,running=[dict(gpu=g,**{k:v for k,v in job.items() if k!='process'}) for g,job in running.items()],updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        time.sleep(15)

def summarize(root):
    root=Path(root);summary={}
    for family in ['water','null','rain']:
        values=[[json.loads((root/'evaluation'/d/(family+'_seed'+str(s)+'.json')).read_text()) for s in SEEDS] for d in DOMAINS]
        array=np.array([[x['accuracy'] for x in row] for row in values])
        summary[family]=dict(accuracy_pct=float(array.mean()*100),worst_domain_pct=float(array.mean(1).min()*100),seed_means_pct=(array.mean(0)*100).tolist(),domain_means_pct=(array.mean(1)*100).tolist(),
                            ce=float(np.mean([x['cross_entropy'] for row in values for x in row])),target_gamma=float(np.mean([x['audit']['gamma'] for row in values for x in row])))
    write_json(root/'RESULTS.json',dict(complete=True,summary=summary,protocol_sha256=sha(root/'PROTOCOL.json'),lock_sha256=sha(root/'FINAL_LOCK.json'),caution='Exploratory follow-up on already observed public outer domains; no target-driven selection within run; rain/null inherit water source hyperparameters'))

def supervisor(root):
    root=Path(root);make_protocol(root)
    available=sorted([g for g in gpu_rows() if g['free']>=4500],key=lambda x:(x['util'],-x['free']))
    while not available:
        write_json(root/'campaign_status.json',dict(state='waiting_gpu_for_route_checks',disabled_gpus=['0','1']))
        time.sleep(20);available=sorted([g for g in gpu_rows() if g['free']>=4500],key=lambda x:(x['util'],-x['free']))
    gpu=available[0];env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    with (root/'checks.log').open('ab') as log:
        subprocess.run([sys.executable,'-u',__file__,'--root',str(root),'--mode','check'],cwd=Path(__file__).parent,env=env,stdout=log,stderr=log,check=True)
    schedule(root,'train')
    entries=[]
    for d in DOMAINS:entries.extend(json.loads((root/'runs'/d/'TRAIN_COMPLETE.json').read_text())['models'])
    assert len(entries)==45
    for entry in entries:assert sha(entry['checkpoint'])==entry['checkpoint_sha256']
    write_json(root/'FINAL_LOCK.json',dict(models=entries,protocol_sha256=sha(root/'PROTOCOL.json'),locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    schedule(root,'evaluate');summarize(root)
    write_json(root/'campaign_status.json',dict(state='complete',results=str(root/'RESULTS.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--mode',default='supervisor');p.add_argument('--target');a=p.parse_args()
    try:
        if a.mode=='supervisor':supervisor(a.root)
        elif a.mode=='train':train(a.root,a.target)
        elif a.mode=='evaluate':evaluate(a.root,a.target)
        else:
            import torch
            torch.cuda.set_per_process_memory_fraction(.09);check(a.root)
    except BaseException:
        traceback.print_exc()
        if a.mode=='supervisor':write_json(Path(a.root)/'campaign_status.json',dict(state='failed',traceback=traceback.format_exc()))
        raise

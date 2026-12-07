"""Detached, resumable 7B-cache -> source tuning -> fitting -> global lock -> evaluation."""
from pathlib import Path
import argparse,json,os,sys,time,subprocess,traceback,hashlib
import numpy as np
from corpus import DOMAINS,sha,write_json

METHOD_ORDER=['erm','capacity','dann_dg','coral','groupdro','original','no_reflux','zero_feedback','one_step','iter2','iter8',
              'untied_mu','no_spectral','no_kl','ce_only','deterministic_init','old_step_noise',
              'no_society','no_mutual','no_extra_self','fixed_community','no_community','v19_control']
PRIMARY=METHOD_ORDER[:6]
SEEDS=[11,22,33]
LRS=[.0003,.001,.003]

def protocol(root):
    result=dict(task='MultiNLI 3-class natural language inference, custom leave-one-genre-out domain generalization',
        encoder='Qwen2.5-7B-Instruct',encoder_frozen=True,model_revision='a09a35458c702b33eeacc393d103063234e8bc28',
        core_formula='z[t+1] = W_mu(R + s*g_phi(z[t])) + b_mu',contraction='abs(s)*norm(W_mu)*L_g < 1',
        domains=DOMAINS,methods=METHOD_ORDER,seeds=SEEDS,train_cap_per_source=8192,final_epochs=3,
        final_training_examples_per_fold=32768,final_examples_exposed_per_run=98304,
        hpo=dict(methods=PRIMARY,learning_rates=LRS,seed=101,epochs=2,cap_per_source=1024,source_validation_cap=1000,
                 rule='Minimum source-heldout cross entropy; ablations inherit original DAME learning rate'),
        inner_validation={d:DOMAINS[(i+1)%5] for i,d in enumerate(DOMAINS)},
        label_map={'entailment':0,'neutral':1,'contradiction':2},
        fixed_hyperparameters=dict(dim=128,latent=32,steps=4,scale_init=.05,scale_max=.75,kl_init=.008,kl_warmup_fraction=.3,
            motion_floor=.01,motion_weight=.001,adamw_weight_decay=.01,clip_norm=5.,batch_per_domain=64,dann_adversarial_weight=.1,
            coral_weight=1.,groupdro_eta=.01),
        initialization='All matching tensors copied from same seed original-DAME template; common projector/fusion/classifier identical',
        source_exposure='Exact same per-domain permutation in each seed; equal domain batches; all 8192 examples once per epoch',
        target_policy='No target domain in training or source validation; no target-fitted statistics; all final checkpoints locked before outer evaluation',
        feature_policy='Frozen deterministic per-example 7B extraction, no corpus-fitted statistics; curator prepares all domains independently',
        evaluation='Official public dev_matched reused as custom LODO outer evaluation; not official hidden test and not a new blind test',
        pretraining_caveat='Cannot certify target-text absence from foundation-model pretraining; domain exclusion applies to this experiment training',
        baseline_scope='DANN adversarially aligns SOURCE domains only; CORAL source means/covariances; GroupDRO source worst-risk weighting',
        interpretation='Fixed-budget exploratory ablations; no per-ablation HPO; results do not establish global mechanism uselessness',
        training_runs=len(DOMAINS)*len(METHOD_ORDER)*len(SEEDS),tuning_runs=len(DOMAINS)*len(PRIMARY)*len(LRS),
        formula_engineering=dict(fixed_unroll=True,converged_step_assigned=True,noise='one initial source VIB sample; old_step_noise is separate historical control',
            spectral='Exact per-forward norm clipping on W_mu and g layers; GELU Lipschitz upper bound 1.13; original s bounded by .75',
            society='Two GRU rounds; source-only epoch community updates; no_extra_self retains GRU recurrence; per-example memory reset'))
    write_json(Path(root)/'PROTOCOL.json',result);return result

def fold_train(root,target):
    from engine import fit,predict,seed_all
    import torch
    torch.cuda.set_per_process_memory_fraction(.12)
    root=Path(root);out=root/'runs'/target;out.mkdir(parents=True,exist_ok=True)
    sources=[d for d in DOMAINS if d!=target];inner=DOMAINS[(DOMAINS.index(target)+1)%5]
    train_sources=[d for d in sources if d!=inner]
    selection_path=out/'SOURCE_SELECTION.json'
    if selection_path.exists():selection=json.loads(selection_path.read_text())
    else:
        selection={}
        for method in PRIMARY:
            candidates=[]
            for i,lr in enumerate(LRS):
                dest=out/'tune'/(method+'_'+str(i))
                receipt=fit(root,method,train_sources,lr,101,2,1024,dest,'tune',target)
                validation=dest.with_suffix('.validation.json')
                if validation.exists():value=json.loads(validation.read_text())
                else:
                    _,_,value=predict(root,receipt,inner,cap=1000)
                    value.update(validation_domain=inner,checkpoint_sha256=receipt['checkpoint_sha256'])
                    write_json(validation,value)
                candidates.append(dict(lr=lr,cross_entropy=value['cross_entropy'],accuracy=value['accuracy']))
                torch.cuda.empty_cache()
            chosen=min(candidates,key=lambda v:(v['cross_entropy'],v['lr']))
            selection[method]=dict(chosen=chosen,candidates=candidates,validation_domain=inner,training_domains=train_sources)
            write_json(out/'source_selection_progress.json',selection)
        write_json(selection_path,selection)
    receipts=[]
    for method in METHOD_ORDER:
        lr=selection[method if method in PRIMARY else 'original']['chosen']['lr']
        for seed in SEEDS:
            dest=out/'final'/(method+'_seed'+str(seed))
            receipt=fit(root,method,sources,lr,seed,3,8192,dest,'final',target)
            receipts.append(dict(file=str(dest.with_suffix('.json')),checkpoint=receipt['checkpoint'],checkpoint_sha256=receipt['checkpoint_sha256'],
                                 method=method,seed=seed,target=target))
            torch.cuda.empty_cache()
    write_json(out/'TRAIN_COMPLETE.json',dict(target=target,models=receipts,selection_sha256=sha(selection_path)))

def fold_evaluate(root,target):
    import torch
    from engine import predict,metrics
    torch.cuda.set_per_process_memory_fraction(.12)
    root=Path(root);assert (root/'FINAL_LOCK.json').exists()
    locked=json.loads((root/'FINAL_LOCK.json').read_text());out=root/'evaluation'/target;out.mkdir(parents=True,exist_ok=True)
    # Only models that were globally locked before any outer metric is requested.
    entries=[r for r in locked['models'] if r['target']==target];results=[]
    for entry in entries:
        result_path=out/(entry['method']+'_seed'+str(entry['seed'])+'.json')
        if result_path.exists():results.append(json.loads(result_path.read_text()));continue
        receipt=json.loads(Path(entry['file']).read_text());assert receipt['checkpoint_sha256']==entry['checkpoint_sha256']
        logits,data,value=predict(root,receipt,target,allow_target=True)
        prediction_path=result_path.with_suffix('.npz')
        np.savez_compressed(prediction_path,logits=logits,labels=data['y'],pair=np.array([r['pair'] for r in data['rows']]),group=np.array([r['group'] for r in data['rows']]))
        value.update(method=entry['method'],seed=entry['seed'],target=target,checkpoint_sha256=entry['checkpoint_sha256'],predictions_sha256=sha(prediction_path))
        write_json(result_path,value);results.append(value);torch.cuda.empty_cache()
    prefix=root/'cache'/(target+'_dev')
    rows=json.loads(Path(str(prefix)+'.labels.json').read_text());y=np.array([r['y'] for r in rows])
    teacher=np.load(str(prefix)+'.teacher.npy');teacher_result=metrics(teacher,y)
    teacher_result.update(method='qwen7b_zero_shot_ABC',target=target,scope='Fixed prompt, constrained A/B/C single-token scoring; no target calibration')
    write_json(out/'qwen7b_zero_shot_ABC.json',teacher_result)
    write_json(out/'EVAL_COMPLETE.json',dict(target=target,models=len(results),zero_shot=teacher_result))

def report(root):
    root=Path(root);table={}
    for method in METHOD_ORDER:
        cells=[]
        for domain in DOMAINS:
            values=[json.loads((root/'evaluation'/domain/(method+'_seed'+str(seed)+'.json')).read_text()) for seed in SEEDS]
            cells.append(dict(domain=domain,accuracy_mean=float(np.mean([x['accuracy'] for x in values])),
                accuracy_std_seeds=float(np.std([x['accuracy'] for x in values],ddof=1)),
                cross_entropy_mean=float(np.mean([x['cross_entropy'] for x in values])),macro_f1_mean=float(np.mean([x['macro_f1'] for x in values]))))
        table[method]=dict(accuracy=float(np.mean([x['accuracy_mean'] for x in cells])),worst_domain_accuracy=min(x['accuracy_mean'] for x in cells),
                           cross_entropy=float(np.mean([x['cross_entropy_mean'] for x in cells])),macro_f1=float(np.mean([x['macro_f1_mean'] for x in cells])),domains=cells)
    teacher=[json.loads((root/'evaluation'/d/'qwen7b_zero_shot_ABC.json').read_text()) for d in DOMAINS]
    table['qwen7b_zero_shot_ABC']=dict(accuracy=float(np.mean([x['accuracy'] for x in teacher])),worst_domain_accuracy=min(x['accuracy'] for x in teacher),
                                    cross_entropy=float(np.mean([x['cross_entropy'] for x in teacher])),macro_f1=float(np.mean([x['macro_f1'] for x in teacher])),domains=teacher)
    original=table['original']['accuracy']
    for method in table:table[method]['delta_vs_original_pp']=100*(table[method]['accuracy']-original)
    result=dict(complete=True,aggregate='Equal weight over five domains and three seeds',results=table,
                caution='Prior public-dev exploratory experiment; ablations inherit full model hyperparameters; seeds are not independent domains',
                final_lock_sha256=sha(root/'FINAL_LOCK.json'),protocol_sha256=sha(root/'PROTOCOL.json'))
    write_json(root/'RESULTS.json',result)
    lines=['# Qwen2.5-7B + original DAME: strict custom LODO','',
           'Frozen encoder, 4 source genres -> 1 unseen genre; all checkpoint hashes locked before outer evaluation.','',
           '| Method | Accuracy % | Worst domain % | CE | Macro F1 | Delta vs DAME pp |',
           '|---|---:|---:|---:|---:|---:|']
    for method,v in table.items():lines.append(f"| {method} | {100*v['accuracy']:.3f} | {100*v['worst_domain_accuracy']:.3f} | {v['cross_entropy']:.4f} | {v['macro_f1']:.4f} | {v['delta_vs_original_pp']:+.3f} |")
    lines+=['','Ablations use the original model source-selected learning rate. Differences under this budget do not prove mechanisms universally useless.',
            'Public dev_matched is custom outer evaluation, not an official hidden test. Target exclusion applies to this experiment, not unverifiable foundation pretraining.']
    (root/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')

def gpu_rows():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    rows=[]
    for line in output.splitlines():
        x=[s.strip() for s in line.split(',')]
        if x[0] in ['2','5','7'] and x[3].isdigit():rows.append(dict(index=x[0],uuid=x[1],free=int(x[2]),util=int(x[3])))
    return rows

def validate_cache(root):
    root=Path(root);manifest=json.loads((root/'records/manifest.json').read_text());groups={};pairs=set()
    for domain in DOMAINS:
        groups[domain]={}
        for split in ['train','dev']:
            prefix=root/'cache'/(domain+'_'+split);m=json.loads(prefix.with_suffix('.json').read_text())
            assert m['records_sha256']==manifest['files'][domain+'_'+split+'.jsonl']
            for suffix,key in [('.features.npy','features_sha256'),('.teacher.npy','teacher_sha256'),('.labels.json','labels_sha256')]:
                assert sha(str(prefix)+suffix)==m[key]
            rows=json.loads(Path(str(prefix)+'.labels.json').read_text());groups[domain][split]={r['group'] for r in rows}
            assert len(rows)==manifest['counts'][domain][split]
            for r in rows:assert r['pair'] not in pairs;pairs.add(r['pair'])
    for d in DOMAINS:
        for other in DOMAINS:
            assert not groups[d]['train']&groups[other]['dev']
            if d!=other:assert not groups[d]['train']&groups[other]['train']
    write_json(root/'CACHE_AUDIT.json',dict(passed=True,all_hashes_verified=True,no_train_dev_premise_overlap=True,no_cross_domain_training_premise_overlap=True))

def schedule_phase(root,mode):
    root=Path(root);pending=list(DOMAINS);running={};failed=[]
    while pending or running:
        for gpu,job in list(running.items()):
            code=job['process'].poll()
            if code is not None:
                if code:failed.append(dict(domain=job['domain'],gpu=gpu,returncode=code))
                del running[gpu]
        if failed:
            # Do not interrupt successful sibling fits. Re-run resumes completed jobs.
            if running:time.sleep(10);continue
            raise RuntimeError('Fold jobs failed: '+json.dumps(failed))
        for gpu in sorted(gpu_rows(),key=lambda x:(x['util'],-x['free'])):
            if not pending:break
            if gpu['index'] in running or gpu['free']<6000:continue
            domain=pending.pop(0);env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8')
            log=(root/(mode+'_'+domain+'.log')).open('ab')
            process=subprocess.Popen([sys.executable,'-u',__file__,'--root',str(root),'--mode',mode,'--target',domain],cwd=Path(__file__).parent,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
            log.close();running[gpu['index']]=dict(process=process,domain=domain,pid=process.pid,uuid=gpu['uuid'])
        write_json(root/'campaign_status.json',dict(state='running_'+mode,pending=pending,running=[dict(gpu=g,**{k:v for k,v in j.items() if k!='process'}) for g,j in running.items()],failed=failed,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        time.sleep(15)

def supervisor(root):
    root=Path(root);protocol(root)
    while True:
        expected=[root/'cache'/(d+'_'+s+'.json') for d in DOMAINS for s in ['train','dev']]
        ready=sum(p.exists() for p in expected)
        if ready==len(expected):break
        write_json(root/'campaign_status.json',dict(state='waiting_7b_features',complete_splits=ready,total_splits=len(expected),updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        jobs=json.loads((root/'cache_supervisor.json').read_text())
        alive=False
        for job in jobs:
            try:os.kill(job['pid'],0);alive=True
            except ProcessLookupError:pass
        if not alive:raise RuntimeError('Feature workers stopped before all cache manifests completed; inspect cache logs')
        time.sleep(20)
    validate_cache(root)
    assert json.loads((root/'checks.json').read_text())['passed'],'Independent formula/engine checks must finish first'
    schedule_phase(root,'train')
    entries=[]
    for domain in DOMAINS:
        entry=json.loads((root/'runs'/domain/'TRAIN_COMPLETE.json').read_text());entries.extend(entry['models'])
    assert len(entries)==len(DOMAINS)*len(METHOD_ORDER)*len(SEEDS)
    for entry in entries:assert sha(entry['checkpoint'])==entry['checkpoint_sha256']
    write_json(root/'FINAL_LOCK.json',dict(models=entries,protocol_sha256=sha(root/'PROTOCOL.json'),source_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')},
              no_outer_metrics_before_lock=True,locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    schedule_phase(root,'evaluate');report(root)
    write_json(root/'campaign_status.json',dict(state='complete',results=str(root/'RESULTS.json')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--mode',choices=['supervisor','train','evaluate'],default='supervisor');p.add_argument('--target')
    a=p.parse_args()
    try:
        if a.mode=='supervisor':supervisor(a.root)
        elif a.mode=='train':fold_train(a.root,a.target)
        else:fold_evaluate(a.root,a.target)
    except BaseException:
        traceback.print_exc()
        if a.mode=='supervisor':write_json(Path(a.root)/'campaign_status.json',dict(state='failed',traceback=traceback.format_exc()))
        raise

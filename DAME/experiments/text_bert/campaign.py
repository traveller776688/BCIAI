from pathlib import Path
import os,sys,json,time,subprocess,traceback,shutil
import numpy as np
from corpus import DOMAINS,sha,write_json

METHODS=['erm','capacity','dann_dg','coral','groupdro','bottleneck','dame','dame_no_feedback','dame16']
PRIMARY=METHODS[:7];SEEDS=[11,22,33];LRS=[2e-5,5e-5]

def prepare(root):
 from transformers import AutoTokenizer
 root=Path(root);manifest=json.loads((root/'MODEL_MANIFEST.json').read_text())
 tokenizer=AutoTokenizer.from_pretrained(root/'model',local_files_only=True)
 tokens=root/'tokens';tokens.mkdir(exist_ok=True)
 records=Path('/home/Sunsc/DAME_7B_20261117/study_v1/records')
 audit={}
 for d in DOMAINS:
  for split in ['train','dev']:
   dest=tokens/(d+'_'+split+'.npz')
   if dest.exists():audit[dest.name]=sha(dest);continue
   rows=[json.loads(x) for x in (records/(d+'_'+split+'.jsonl')).read_text().splitlines()]
   encoded=tokenizer([r['a'] for r in rows],[r['b'] for r in rows],padding='max_length',truncation='longest_first',max_length=192,return_tensors='np')
   np.savez_compressed(dest,ids=encoded['input_ids'].astype(np.int32),mask=encoded['attention_mask'].astype(np.int8),types=encoded['token_type_ids'].astype(np.int8),
     y=np.array([r['y'] for r in rows]),pair=np.array([r['pair'] for r in rows]))
   audit[dest.name]=sha(dest)
 write_json(root/'TOKENS_MANIFEST.json',dict(files=audit,records_manifest_sha256=sha(records/'manifest.json'),max_length=192,no_fitted_statistics=True))
 protocol=dict(task='Custom five-genre LODO MultiNLI, target absent in each fold fitting and HPO',encoder='google-bert/bert-base-uncased',model_revision=manifest['revision'],
  encoder_frozen=False,encoder_all_layers_trainable=True,inputs='Identical CLS and role-specific mean token representations for every method',max_length=192,
  formula='z[t+1]=W_mu(R+s*g_phi(z[t]))+b_mu',dame_path='BERT -> shared projection/pooling R -> original water z_T -> classifier; no prediction bypass',
  domains=DOMAINS,methods=METHODS,seeds=SEEDS,source_cap=8192,epochs=3,per_domain_batch=8,optimizer='AdamW',weight_decay=.01,
  head_lr_multiplier=10,encoder_lr=LRS,source_hpo_cap=512,source_hpo_epochs=2,source_validation_cap=512,
  hpo_budget='6 baselines x2 LR + DAME x2 LR x2 scale x2 KL per fold =100 trials; DAME receives larger search budget explicitly',
  final_models=135,source_hpo_trials=100,ablation_policy='No-feedback and16-step inherit source-selected DAME hyperparameters',
  scale_candidates=[.05,.6],kl_candidates=[0.,.008],allowed_gpus=['2','4','6','5','7'],disabled_gpus=['0','1'],
  evaluation='Existing public dev_matched as custom outer evaluation; already observed outcomes in prior experiments, exploratory follow-up, not new blind test',
  target_policy='Source-only selection; all135 weights globally locked before outer evaluation',
  pretrained_caveat='Absence of evaluation text in backbone pretraining not certified',tokens_manifest_sha256=sha(root/'TOKENS_MANIFEST.json'),
  source_code_sha256={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
 write_json(root/'PROTOCOL.json',protocol)

def checks(root):
 import torch
 import torch.nn.functional as F
 from transformers import AutoTokenizer
 from model import Model
 from engine import seed_all
 seed_all(901);root=Path(root);t=AutoTokenizer.from_pretrained(root/'model',local_files_only=True)
 a=t(['A dog runs.','No animals are here.','A person reads.'],['An animal moves.','There is a dog.','It is raining.'],padding=True,return_tensors='pt')
 batch={'ids':a['input_ids'].cuda(),'mask':a['attention_mask'].cuda(),'types':a['token_type_ids'].cuda()};results={}
 for method in METHODS:
  seed_all(901);model=Model(root/'model',method,4).cuda();model.train()
  optimizer=torch.optim.AdamW(model.parameters(),lr=1e-5)
  with torch.autocast('cuda',dtype=torch.bfloat16):logits,audit=model(batch,.5)
  loss=F.cross_entropy(logits.float(),torch.tensor([0,2,1],device='cuda'))+model.extra_loss(audit,.5);loss.backward()
  enc_grad=float(model.encoder.embeddings.word_embeddings.weight.grad.norm());assert enc_grad>0 and torch.isfinite(loss)
  if method.startswith('dame'):
   g=float(model.water.g2.weight.grad.norm())
   assert (g==0) if method=='dame_no_feedback' else (g>0)
  optimizer.step();model.eval()
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):x=model(batch,1.)[0];y=model(batch,1.)[0]
  assert torch.equal(x,y)
  results[method]=dict(encoder_gradient_norm=enc_grad,finite_backward=True,optimizer_step=True,repeat_eval_exact=True)
  del optimizer,model;torch.cuda.empty_cache()
 write_json(root/'checks.json',dict(passed=True,scope='Synthetic integration only',methods=results))

def train(root,target):
 import torch
 from engine import fit
 root=Path(root);out=root/'runs'/target;out.mkdir(parents=True,exist_ok=True)
 inner=DOMAINS[(DOMAINS.index(target)+1)%5];selection_file=out/'SOURCE_SELECTION.json'
 if selection_file.exists():selection=json.loads(selection_file.read_text())
 else:
  selection={}
  for method in PRIMARY:
   candidates=[]
   for lr in LRS:
    configs=[dict(lr=lr,scale=s,beta=b) for s in [.05,.6] for b in [0.,.008]] if method=='dame' else [dict(lr=lr,scale=.3,beta=.001)]
    for cfg in configs:
     i=len(candidates);receipt=fit(root,target,method,cfg,101,'tune',out/'tune'/(method+'_'+str(i)),inner)
     candidates.append(dict(cfg=cfg,metrics=receipt['validation']))
     write_json(out/'selection_progress.json',dict(method=method,completed=len(candidates)))
     torch.cuda.empty_cache()
   selection[method]=dict(chosen=min(candidates,key=lambda c:c['metrics']['cross_entropy'])['cfg'],candidates=candidates,validation_domain=inner)
  write_json(selection_file,selection)
 entries=[]
 for method in METHODS:
  cfg=selection[method if method in PRIMARY else 'dame']['chosen']
  for seed in SEEDS:
   dest=out/'final'/(method+'_seed'+str(seed));receipt=fit(root,target,method,cfg,seed,'final',dest)
   entries.append(dict(method=method,seed=seed,target=target,file=str(dest.with_suffix('.json')),checkpoint=receipt['checkpoint'],checkpoint_sha256=receipt['checkpoint_sha256']))
   torch.cuda.empty_cache()
 write_json(out/'TRAIN_COMPLETE.json',dict(models=entries))

def evaluate_fold(root,target):
 import torch
 from engine import tokens,evaluate,seed_all
 from model import Model
 root=Path(root);lock=json.loads((root/'FINAL_LOCK.json').read_text());out=root/'evaluation'/target;out.mkdir(parents=True,exist_ok=True)
 for e in lock['models']:
  if e['target']!=target:continue
  path=out/(e['method']+'_seed'+str(e['seed'])+'.json')
  if path.exists():continue
  receipt=json.loads(Path(e['file']).read_text());cfg=receipt['cfg'];assert sha(e['checkpoint'])==e['checkpoint_sha256']
  seed_all(e['seed']);model=Model(root/'model',e['method'],4,cfg['scale'],cfg['beta']).cuda()
  model.load_state_dict(torch.load(e['checkpoint'],map_location='cpu',weights_only=False)['state'])
  data=tokens(root,target,'dev');z,metrics=evaluate(model,data)
  np.savez_compressed(path.with_suffix('.npz'),logits=z,labels=data['y'],pair=data['pair'])
  metrics.update(method=e['method'],target=target,seed=e['seed'],checkpoint_sha256=e['checkpoint_sha256'],predictions_sha256=sha(path.with_suffix('.npz')))
  write_json(path,metrics);del model;torch.cuda.empty_cache()
 write_json(out/'EVAL_COMPLETE.json',dict(passed=True))

def gpu_rows():
 rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True);result=[]
 for line in rows.splitlines():
  x=[s.strip() for s in line.split(',')]
  if x[0] in ['2','4','6','5','7'] and x[3].isdigit():result.append(dict(index=x[0],uuid=x[1],free=int(x[2]),util=int(x[3])))
 return result

def launch(root,mode,target=None,gpu=None):
 env=dict(os.environ,OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
 if gpu:env['CUDA_VISIBLE_DEVICES']=gpu['uuid']
 with (Path(root)/(mode+('_'+target if target else '')+'.log')).open('ab') as log:
  return subprocess.Popen([sys.executable,'-u',__file__,'--root',str(root),'--mode',mode]+(['--target',target] if target else []),cwd=Path(__file__).parent,env=env,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)

def schedule(root,mode):
 root=Path(root);pending=list(DOMAINS);running={};failed=[]
 while pending or running:
  for gpu,job in list(running.items()):
   code=job['process'].poll()
   if code is not None:
    if code:failed.append(dict(target=job['target'],code=code))
    del running[gpu]
  if failed and not running:raise RuntimeError(str(failed))
  for gpu in sorted(gpu_rows(),key=lambda g:g['util']):
   if failed or not pending:break
   if gpu['index'] in running or gpu['free']<18000 or gpu['util']>20:continue
   target=pending.pop(0);p=launch(root,mode,target,gpu);running[gpu['index']]=dict(process=p,pid=p.pid,target=target)
  write_json(root/'campaign_status.json',dict(state='running_'+mode,pending=pending,failed=failed,running=[dict(gpu=g,**{k:v for k,v in j.items() if k!='process'}) for g,j in running.items()],updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
  time.sleep(20)

def supervisor(root):
 root=Path(root)
 while not (root/'MODEL_MANIFEST.json').exists():
  status=json.loads((root/'download_status.json').read_text()) if (root/'download_status.json').exists() else {}
  if status.get('state')=='failed':raise RuntimeError('Model download failed; inspect download_status.json')
  write_json(root/'campaign_status.json',dict(state='waiting_model_download'));time.sleep(20)
 assert shutil.disk_usage(root).free>70e9,'Insufficient space for135 full encoder checkpoints'
 prepare(root)
 available=[]
 while not available:
  available=[g for g in gpu_rows() if g['free']>=18000 and g['util']<20]
  if not available:time.sleep(20)
 check=launch(root,'check',gpu=available[0]);assert check.wait()==0,'Integration check failed'
 schedule(root,'train');entries=[]
 for d in DOMAINS:entries.extend(json.loads((root/'runs'/d/'TRAIN_COMPLETE.json').read_text())['models'])
 assert len(entries)==135
 for e in entries:assert sha(e['checkpoint'])==e['checkpoint_sha256']
 write_json(root/'FINAL_LOCK.json',dict(models=entries,protocol_sha256=sha(root/'PROTOCOL.json'),locked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
 schedule(root,'evaluate');summary={}
 for m in METHODS:
  a=np.array([[json.loads((root/'evaluation'/d/(m+'_seed'+str(s)+'.json')).read_text())['accuracy'] for s in SEEDS] for d in DOMAINS])
  summary[m]=dict(accuracy_pct=float(a.mean()*100),worst_domain_pct=float(a.mean(1).min()*100),domain_means_pct=(a.mean(1)*100).tolist())
 write_json(root/'RESULTS.json',dict(complete=True,summary=summary,protocol_sha256=sha(root/'PROTOCOL.json'),lock_sha256=sha(root/'FINAL_LOCK.json')))
 write_json(root/'campaign_status.json',dict(state='complete'))

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--mode',default='supervisor');p.add_argument('--target');a=p.parse_args()
 try:
  if a.mode=='supervisor':supervisor(a.root)
  else:
   import torch
   torch.cuda.set_per_process_memory_fraction(.7)
   if a.mode=='train':train(a.root,a.target)
   elif a.mode=='evaluate':evaluate_fold(a.root,a.target)
   else:checks(a.root)
 except BaseException:
  traceback.print_exc()
  if a.mode=='supervisor':write_json(Path(a.root)/'campaign_status.json',dict(state='failed',traceback=traceback.format_exc()))
  raise

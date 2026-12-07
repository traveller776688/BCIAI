"""Recompute saved results without fitting or changing target checkpoint selection."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
ROOT=Path(sys.argv[1]).resolve()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
protocol=read(ROOT/'PROTOCOL.json');arms=protocol['arms'];grid={a:[] for a in arms};extra={a:[] for a in arms}
initialization={};exposure={}
for subject in range(1,16):
 with np.load(ROOT/'data'/f'subject_{subject:02d}.npz') as data:
  labels=data['labels'].copy();trials=data['trials'].copy();starts=data['starts'].copy()
 for arm in arms:
  folder=ROOT/'runs'/f'{subject:02d}'/arm;r=read(folder/'receipt.json');history=read(folder/'history.json')
  assert r['complete'] and r['outer']==subject and r['arm']==arm and r['seed']==3 and r['epochs']==500
  assert sorted(r['source_subjects'])==[s for s in range(1,16) if s!=subject]
  assert r['code_sha256']==sha(ROOT/'campaign.py') and r['exact_reload']
  assert r['checkpoint_sha256']==sha(folder/'best.pt') and r['predictions_sha256']==sha(folder/'best_predictions.npz')
  assert r['target_statistics_used'] and r['target_labels_used_for_epoch_selection'] and not r['target_labels_used_for_gradient']
  assert len(history)==500
  with np.load(folder/'best_predictions.npz') as data:
   assert np.array_equal(data['labels'],labels) and np.array_equal(data['trials'],trials) and np.array_equal(data['starts'],starts)
   logits=data['logits'].astype(np.float64)
  assert logits.shape==(len(labels),4) and np.isfinite(logits).all()
  pred=logits.argmax(1);retained=len(labels)//256*256
  accuracy=float((pred[:retained]==labels[:retained]).mean());full=float((pred==labels).mean())
  trial=float(np.mean([logits[trials==t].mean(0).argmax()==labels[trials==t][0] for t in np.unique(trials)]))
  maximum=logits.max(1);ce=float(np.mean(np.log(np.exp(logits-maximum[:,None]).sum(1))+maximum-logits[np.arange(len(labels)),labels]))
  assert abs(accuracy-r['metrics']['accuracy'])<1e-7 and abs(full-r['metrics']['full_accuracy'])<1e-7
  assert abs(trial-r['metrics']['trial_accuracy'])<1e-7 and abs(ce-r['metrics']['ce'])<1e-5
  best=max(v['accuracy'] for v in history);first=next(v['epoch'] for v in history if v['accuracy']==best)
  assert abs(best-accuracy)<1e-7 and first==r['best_epoch']
  grid[arm].append(accuracy);extra[arm].append(dict(subject=subject,accuracy_pct=100*accuracy,full_accuracy_pct=100*full,trial_accuracy_pct=100*trial,
    last_epoch_accuracy_pct=100*history[-1]['accuracy'],best_epoch=r['best_epoch'],residual=r['metrics']['residual'],scale_weights=r['metrics']['scale_weights']))
  if arm!='dmmr':
   initialization.setdefault(subject,set()).add(r['initialization_sha256']);exposure.setdefault(subject,set()).add(r['exposure_sha256'])
assert all(len(v)==1 for v in initialization.values()) and all(len(v)==1 for v in exposure.values())
manifest=read(ROOT/'data_manifest.json')
for row in manifest['files']:assert sha(ROOT/'data'/row['file'])==row['sha256']
official=read(ROOT/'official_manifest.json')
for name,digest in official['sha256'].items():assert sha(ROOT/'official'/name)==digest
summary={}
for arm in arms:
 rows=extra[arm];v=np.array(grid[arm])*100
 summary[arm]=dict(accuracy_pct=float(v.mean()),subject_std_pct=float(v.std()),worst_subject_pct=float(v.min()),
  full_accuracy_pct=float(np.mean([r['full_accuracy_pct'] for r in rows])),trial_accuracy_pct=float(np.mean([r['trial_accuracy_pct'] for r in rows])),
  last_epoch_accuracy_pct=float(np.mean([r['last_epoch_accuracy_pct'] for r in rows])),median_best_epoch=float(np.median([r['best_epoch'] for r in rows])))
rng=np.random.default_rng(20261129);indices=rng.integers(0,15,size=(20000,15));comparisons={}
for a,b in [('dame','erm'),('zero_feedback','dame'),('dame_align','dame'),('broyden','dame'),('broyden_align','dame_align'),('deep','dame'),
 ('irno_ce','masked_control'),('irno_recon','irno_ce'),('irno_spectral','irno_recon'),('irno_fixed_ms','irno_spectral'),('irno_adaptive_ms','irno_fixed_ms'),
 ('irno_recon','dame'),('irno_recon','dmmr')]:
 d=(np.array(grid[a])-np.array(grid[b]))*100;ci=np.percentile(d[indices].mean(1),[2.5,97.5])
 comparisons[a+'_minus_'+b]=dict(mean_pp=float(d.mean()),subjects_positive=int((d>1e-10).sum()),subjects_negative=int((d < -1e-10).sum()),exploratory_subject_bootstrap95=ci.tolist())
report=dict(passed=True,models=210,metrics_recomputed=True,weights_predictions_code_data_hashes_verified=True,all_target_best_epochs_verified=True,
 paired_nonDMMR_initialization_and_exposure_verified=True,summary=summary,comparisons=comparisons,per_subject=extra,
 limitations=['One seed3','Target statistics and target-label checkpoint selection; not strict source-only DG',
 'DMMR has400extra source-pretraining epochs; documented RNG deviations','Exploratory multiple comparisons, unadjusted intervals',
 'Original-map ABP-LSTM core, not full v6; not emotion forecasting'])
(ROOT/'INDEPENDENT_AUDIT_20261129.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report))

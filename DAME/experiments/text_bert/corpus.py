"""Dataset curator. Training reads only source files; targets are sealed separately."""
import collections
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path
import numpy as np

DOMAINS = ['fiction','government','slate','telephone','travel']
LABELS = {'entailment':0,'neutral':1,'contradiction':2}
TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]", re.I)

def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC',s).casefold().split())

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)

def digest(s):return hashlib.sha256(s.encode()).hexdigest()

def read_corpus(archive):
    train={d:[] for d in DOMAINS}; test={d:[] for d in DOMAINS}
    seen={}; audit=collections.Counter(); cross_genre={}
    with zipfile.ZipFile(archive) as z:
        for split, suffix, destination in [('train','multinli_1.0_train.jsonl',train),('eval','multinli_1.0_dev_matched.jsonl',test)]:
            name=next(n for n in z.namelist() if n.endswith(suffix))
            for lineno, raw in enumerate(z.open(name),1):
                r=json.loads(raw);genre=r['genre'];label=r['gold_label']
                if genre not in DOMAINS or label not in LABELS:
                    audit['excluded_invalid_or_unselected']+=1;continue
                premise, hypothesis=r['sentence1'],r['sentence2']
                group=digest(normalize(premise));pair=digest(normalize(premise)+'\n'+normalize(hypothesis))
                if pair in seen:
                    audit['duplicate_pair_dropped']+=1;continue
                seen[pair]=(genre,split)
                cross_genre.setdefault(group,set()).add(genre)
                destination[genre].append(dict(a=premise,b=hypothesis,y=LABELS[label],genre=genre,
                    group=group,pair=pair,id=r.get('pairID',str(lineno)),raw_split=split,raw_line=lineno))
    ambiguous={g for g,domains in cross_genre.items() if len(domains)>1}
    # One predeclared corpus-wide ownership rule, independent of fold outcomes.
    for destination in [train,test]:
        for d in DOMAINS:
            before=len(destination[d]);destination[d]=[r for r in destination[d] if r['group'] not in ambiguous]
            audit['cross_genre_premise_rows_dropped']+=before-len(destination[d])
    # Prevent any official-dev premise from appearing in training, before folds.
    eval_groups={r['group'] for rows in test.values() for r in rows}
    for d in DOMAINS:
        before=len(train[d]);train[d]=[r for r in train[d] if r['group'] not in eval_groups]
        audit['train_eval_premise_overlap_dropped']+=before-len(train[d])
        train[d].sort(key=lambda r:digest('20261116:'+r['pair']))
        test[d].sort(key=lambda r:digest('20261116:'+r['pair']))
    return train,test,dict(audit)

def make_vocab(rows,max_vocab=20000):
    count=collections.Counter(t for r in rows for key in ['a','b'] for t in TOKEN.findall(r[key].casefold()))
    # Ties deterministic. No target frequency or target text is consulted here.
    tokens=sorted(count,key=lambda t:(-count[t],t))[:max_vocab-2]
    return {'<pad>':0,'<unk>':1,**{t:i+2 for i,t in enumerate(tokens)}}

def encode(rows,vocab,length,domain_ids):
    arrays={k:np.zeros((len(rows),length),dtype=np.int32) for k in ['a','b']}
    trunc=0;unknown=0;total=0
    for i,r in enumerate(rows):
        for key in ['a','b']:
            tokens=TOKEN.findall(r[key].casefold()) or ['<unk>']
            trunc+=int(len(tokens)>length)
            # Keep beginning and ending; truncation is fixed across methods.
            if len(tokens)>length:tokens=tokens[:length//2]+tokens[-(length-length//2):]
            ids=[vocab.get(t,1) for t in tokens]
            unknown+=sum(j==1 for j in ids);total+=len(ids)
            arrays[key][i,:len(ids)]=ids
    arrays.update(y=np.array([r['y'] for r in rows],np.int64),
                  domain=np.array([domain_ids.get(r['genre'],-1) for r in rows],np.int64),
                  group=np.array([r['group'] for r in rows]),pair=np.array([r['pair'] for r in rows]))
    return arrays,dict(rows=len(rows),truncated_sentences=trunc,unknown_rate=unknown/max(1,total),
                       label_counts=dict(collections.Counter(str(r['y']) for r in rows)))

def prepare(root,train_cap=8192,tune_cap=1024,length=80,vocab_size=20000,eval_cap=2000):
    root=Path(root);output=root/'data'
    if (output/'manifest.json').exists():
        existing=json.loads((output/'manifest.json').read_text())
        expected=dict(train_cap=train_cap,tune_cap=tune_cap,length=length,vocab_size=vocab_size,eval_cap=eval_cap)
        if existing['settings']!=expected:raise RuntimeError('Existing dataset settings differ; use a new version directory')
        for path,h in existing['files'].items():
            if sha(output/path)!=h:raise RuntimeError('Dataset hash mismatch: '+path)
        return existing
    train,test,audit=read_corpus(root.parent/'multinli_1.0.zip')
    manifest=dict(dataset='MultiNLI 1.0',archive_sha256=sha(root.parent/'multinli_1.0.zip'),
        labels=LABELS,domains=DOMAINS,protocol='LODO domain generalization; target unseen until final evaluation',
        test_provenance='Official public dev_matched reused as custom outer evaluation, not official hidden test or a new blind test',
        settings=dict(train_cap=train_cap,tune_cap=tune_cap,length=length,vocab_size=vocab_size,eval_cap=eval_cap),
        audit=audit,available_train={d:len(train[d]) for d in DOMAINS},available_eval={d:len(test[d]) for d in DOMAINS},folds={},files={})
    for oi,outer in enumerate(DOMAINS):
        source=[d for d in DOMAINS if d!=outer]
        inner=source[oi%len(source)]
        entry=dict(target=outer,source_domains=source,inner_validation_domain=inner,phases={})
        for phase in ['tune','final']:
            training=[d for d in source if d!=inner] if phase=='tune' else source
            cap=tune_cap if phase=='tune' else train_cap
            rows=[r for d in training for r in train[d][:cap]]
            vocab=make_vocab(rows,vocab_size)
            base=output/outer/phase;base.mkdir(parents=True,exist_ok=True)
            write_json(base/'vocab.json',vocab)
            ids={d:i for i,d in enumerate(training)}
            arrays,stats=encode(rows,vocab,length,ids);np.savez_compressed(base/'source_train.npz',**arrays)
            info=dict(training_domains=training,stats=stats,vocab_size=len(vocab),vocab_provenance='Only this phase training texts',
                      files=['source_train.npz','vocab.json'])
            if phase=='tune':
                valrows=test[inner][:min(eval_cap,1000)]
                assert not {r['group'] for r in rows}&{r['group'] for r in valrows}
                arrays,stats=encode(valrows,vocab,length,ids);np.savez_compressed(base/'source_validation.npz',**arrays)
                info.update(validation=stats,validation_domain=inner);info['files'].append('source_validation.npz')
            else:
                targetrows=test[outer][:eval_cap]
                assert not {r['group'] for r in rows}&{r['group'] for r in targetrows}
                assert outer not in ids
                arrays,stats=encode(targetrows,vocab,length,{})
                sealed=output/'sealed_targets';sealed.mkdir(exist_ok=True)
                np.savez_compressed(sealed/(outer+'.npz'),**arrays)
                info['target_curator_stats']=stats
            entry['phases'][phase]=info
        manifest['folds'][outer]=entry
    for p in output.rglob('*'):
        if p.is_file() and p.name!='manifest.json':manifest['files'][p.relative_to(output).as_posix()]=sha(p)
    write_json(output/'manifest.json',manifest)
    return manifest

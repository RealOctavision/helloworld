"""Six service pools; January/February only until a frozen March readout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from pilot.prepare_data import quality

CLASSES=['youtube','instagram','tiktok','snapchat','spotify','discord']
CODES=[14,31,35,36,48,50]
SOURCE=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_SHA='6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'


def digest(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,value):
    temp=Path(str(path)+'.tmp');temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temp.replace(path)


def hashes(x):
    clipped=np.array(x,dtype='<i4',copy=True)
    np.clip(clipped[:,0],0,65000,out=clipped[:,0]);np.clip(clipped[:,2],1,1500,out=clipped[:,2])
    clipped.transpose(0,2,1)[clipped[:,1]==0]=0
    return np.asarray([hashlib.sha256(r.tobytes()).hexdigest() for r in clipped],dtype='S64')


def subset(a,indexes):return {k:v[indexes] for k,v in a.items()}


def scan(prefix):
    pieces=[];daily=[]
    with tables.open_file(SOURCE,mode='r') as h5:
        for table in h5.root.flows:
            if not table.name.startswith('D'+prefix):continue
            app=table.col('APP'); indexes=np.flatnonzero(np.isin(app,CODES))
            if not len(indexes):continue
            x=table.read_coordinates(indexes,field='PPI')
            ids=table.read_coordinates(indexes,field='ID')
            good,reasons=quality(x)
            a=dict(X=x[good].astype(np.int32),y=np.asarray([CODES.index(int(k)) for k in app[indexes][good]],dtype=np.int64),
                   id=ids[good],date=np.full(int(good.sum()),table.name[1:],dtype='U8'))
            a['hash']=hashes(a['X']);pieces.append(a)
            daily.append(dict(date=table.name[1:],raw_target_rows=len(indexes),quality_rows=int(good.sum()),
                              rejections={k:int(v.sum()) for k,v in reasons.items()}))
    if not pieces:raise ValueError('No source tables for '+prefix)
    a={k:np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    if len(np.unique(a['id']))!=len(a['id']):raise ValueError('Repeated source ID in '+prefix)
    first={};ambiguous=set()
    for i,(h,y) in enumerate(zip(a['hash'],a['y'])):
        old=first.setdefault(h,i)
        if a['y'][old]!=y:ambiguous.add(h)
    keep=np.asarray(sorted(i for h,i in first.items() if h not in ambiguous),dtype=np.int64)
    report=dict(raw_quality_rows=len(a['y']),unique_unambiguous_rows=len(keep),ambiguous_hashes=len(ambiguous),
                duplicate_or_ambiguous_removed=len(a['y'])-len(keep),daily=daily)
    return subset(a,keep),report


def counts(a):return np.bincount(a['y'],minlength=6).tolist()


def save(path,a):
    np.savez_compressed(path,**a)
    return dict(rows=len(a['y']),class_counts=counts(a),sha256=digest(path),dates=sorted(set(a['date'].tolist())))


def prepare_development():
    out=HERE/'data';out.mkdir(exist_ok=True)
    if (out/'manifest.json').exists():
        m=json.loads((out/'manifest.json').read_text())
        if m['script_sha256']!=digest(__file__):raise ValueError('Preparation script changed')
        for f,item in m['artifacts'].items():
            if digest(out/f)!=item['sha256']:raise ValueError('Artifact changed '+f)
        print('Reused prepared development data',flush=True);return
    started=time.monotonic()
    if digest(SOURCE)!=SOURCE_SHA:raise ValueError('Source checksum differs')
    train,report_train=scan('202501');val,report_val=scan('202502')
    shared=np.isin(val['hash'],train['hash']);val=subset(val,~shared)
    if min(counts(train))<800 or min(counts(val))<200:
        write_json(out/'insufficient_support.json',dict(classes=CLASSES,train=counts(train),validation=counts(val)))
        raise ValueError('Insufficient deduplicated support; see insufficient_support.json')
    if np.intersect1d(train['id'],val['id']).size or np.intersect1d(train['hash'],val['hash']).size:
        raise ValueError('Training/development leakage')
    artifacts={}
    artifacts['pool_train.npz']=save(out/'pool_train.npz',train)
    artifacts['pool_validation.npz']=save(out/'pool_validation.npz',val)
    for seed in [42,43,44]:
        rng=np.random.default_rng(seed)
        train_order=[rng.permutation(np.flatnonzero(train['y']==i)) for i in range(6)]
        val_order=[rng.permutation(np.flatnonzero(val['y']==i)) for i in range(6)]
        for budget,ntrain,nval in [(50,40,10),(200,160,40),(1000,800,200)]:
            for role,a,order,n in [('train',train,train_order,ntrain),('validation',val,val_order,nval)]:
                idx=np.concatenate([indices[:n] for indices in order]);b=subset(a,idx)
                assert counts(b)==[n]*6
                name=f'seed{seed}_n{budget}_{role}.npz';artifacts[name]=save(out/name,b)
    m=dict(status='prepared',classes=CLASSES,codes=CODES,source=str(SOURCE),source_sha256=SOURCE_SHA,
           script_sha256=digest(__file__),source_scope='CESNET-QUICEXT-25-XS, not the complete dataset',
           training_month='202501',validation_month='202502',test_month_unread='202503',
           observation='All first 30 packets; official clipping; no temporal crop',
           sampling='Within-month exact-input deduplication, exclude ambiguous-label hashes; exclude February hashes seen anywhere in January; per-class random nested subsets',
           budget_definition='Supervised optimization + selected development labels per class; source labelling/class selection is not free',
           train_pool=counts(train),validation_pool=counts(val),validation_matches_january_removed=int(shared.sum()),
           quality_and_duplicates=dict(train=report_train,validation=report_val),artifacts=artifacts,
           prepare_seconds=time.monotonic()-started)
    write_json(out/'manifest.json',m)
    print(json.dumps(dict(status='prepared',train_pool=counts(train),validation_pool=counts(val),seconds=m['prepare_seconds'])),flush=True)


def prepare_test():
    if not (HERE/'frozen_selection.json').exists():raise ValueError('Freeze experiment selection before reading March')
    out=HERE/'data'
    if (out/'test_manifest.json').exists():raise ValueError('March readout has already been prepared')
    test,report=scan('202503')
    with np.load(out/'pool_train.npz',allow_pickle=False) as a: train_hash=a['hash']
    with np.load(out/'pool_validation.npz',allow_pickle=False) as a: val_hash=a['hash']
    overlap=np.isin(test['hash'],np.concatenate([train_hash,val_hash]));test=subset(test,~overlap)
    available=counts(test);n=min(200,min(available))
    if n<10:raise ValueError('Insufficient March support '+str(available))
    rng=np.random.default_rng(20261005)
    idx=np.concatenate([rng.permutation(np.flatnonzero(test['y']==i))[:n] for i in range(6)])
    a=subset(test,idx);artifact=save(out/'test_march.npz',a)
    write_json(out/'test_manifest.json',dict(artifact=artifact,classes=CLASSES,available_per_class=available,
        fixed_per_class=n,overlap_excluded=int(overlap.sum()),quality_and_duplicates=report,
        scope='Held out from this campaign; not asserted globally unopened by all previous project experiments',
        frozen_selection_sha256=digest(HERE/'frozen_selection.json')))
    print(json.dumps(dict(status='test_prepared',available=available,n=n)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test',action='store_true');a=p.parse_args()
    prepare_test() if a.test else prepare_development()

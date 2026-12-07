"""Refit the baseline's candidate experts, reference tables and rule for 51 labels."""
import argparse
import json
import os
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(Path(os.environ.get('MERGED51_EXPERIMENTS',ROOT.parent))/'2026-11-22_widehead_macro95'))
import train as t
import reference as ref
META=json.loads((ROOT/'labels.json').read_text())
NAMES=META['labels']
MAP=np.asarray(META['mapping'])
ORIG=ROOT.parent/'2026-11-19_ads_drift/cache'
COMMON=ROOT/'reference'

def build():
    COMMON.mkdir(exist_ok=True)
    if (COMMON/'complete.json').exists():return
    src=t.SOURCE/'train'
    xx,stats,y=(t.read(src,k) for k in ('X','s','y'))
    counts=np.zeros((ref.VIEWS,ref.BINS+1,51),dtype='u4')
    support=np.bincount(MAP[y],minlength=51)
    for lo in range(0,len(y),24000):
        sl=slice(lo,lo+24000)
        bins=ref.views(xx[sl],stats[sl]);labels=MAP[y[sl]]
        for v in range(ref.VIEWS):
            np.add.at(counts[v],(bins[:,v],labels),1)
    for view in counts:assert np.array_equal(view.sum(0),support)
    counts[:,ref.BINS,:]=0
    np.save(COMMON/'counts.npy',counts)
    np.save(COMMON/'prior.npy',support/support.sum())
    (COMMON/'complete.json').write_text(json.dumps(dict(rows=len(y),support=support.tolist())))
    print('Built 51-label reference tables',len(y),flush=True)

class Rows(t.Inputs):
    def __init__(self,part):
        src=t.CACHE/part
        self.y=t.read(src,'y')
        own=part in ('spare','blind')
        raw=ORIG/part if own else t.SOURCE/('test' if part=='test' else 'selection')
        ix=np.arange(len(self.y)) if own else t.read(src,'ix')
        assert np.array_equal(MAP[t.read(raw,'y')[ix]],self.y)
        super().__init__(t.read(raw,'X'),t.read(raw,'s'),t.read(src,'z'),ix)

def metric(y,p):
    cm=np.bincount(y.astype('i8')*51+p,minlength=51**2).reshape(51,51)
    tp=cm.diagonal();obs=cm.sum(1);pred=cm.sum(0)
    f1=2*tp/np.maximum(obs+pred,1)
    return dict(macro_f1=float(f1.mean()),accuracy=float(tp.sum()/len(y)),f1=f1.tolist(),
                support=obs.tolist(),predicted=pred.tolist(),recall=(tp/np.maximum(obs,1)).tolist())

def configure(seed):
    t.HERE=ROOT/str(seed);t.CACHE=t.HERE/'cache'
    t.LABELS=ref.LABELS=NAMES
    t.metric=ref.metric=metric
    ref.ROOT=t.HERE/'reference';ref.HERE=t.HERE;ref.CACHE=t.CACHE
    ref.ROOT.mkdir(exist_ok=True)
    for name in ('counts.npy','prior.npy'):
        f=ref.ROOT/name
        if not f.exists():f.symlink_to(COMMON/name)
    (t.HERE/'models').mkdir(exist_ok=True)
    t.Rows=ref.Rows=Rows
    t.load_experts=lambda:[lgb.Booster(model_file=str(t.HERE/'models'/f'{i:02}.txt')) for i in range(51)]

def run(seed):
    configure(seed)
    if not (t.HERE/'training.json').exists():t.train()
    if not (t.HERE/'reference_fit.json').exists():ref.train_memory()
    if not (t.HERE/'selected.json').exists():
        ref.select()
        path=t.HERE/'selected.json'
        selected=json.loads(path.read_text());selected['selection']='12-month validation 51-class macro-F1'
        t.dump('selected.json',selected)
    ref.evaluate_selected()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=('build','fit'))
    ap.add_argument('--seed',type=int,default=815)
    a=ap.parse_args()
    if a.stage=='build':build()
    else:run(a.seed)

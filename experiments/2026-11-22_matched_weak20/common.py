"""Frozen packets-and-whole-flow 90.51% baseline and its natural-frequency splits."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / '2026-11-21_macro95'
sys.path.insert(0, str(PREV))
from train import Rows, CACHE, LABELS, SOURCE, corrections, read
from reference import mem_delta

LOCK = json.loads((PREV/'selected.json').read_text())
SEED = 221195


def dump(name, value):
    (ROOT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def table(name, rows):
    with (ROOT/name).open('w', newline='', encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def confusion(y,p):
    return np.bincount(y.astype('i8')*53+p,minlength=53**2).reshape(53,53)


def scores(cm):
    tp = np.diag(cm)
    return 2*tp / np.maximum(cm.sum(0)+cm.sum(1),1)


def utility(odds, top):
    ref=LOCK['base']
    freq=(np.array(ref['predicted'])+ref['support'])/sum(ref['support'])
    return (expit(odds)-np.array(ref['f1'])[top]/2)/(freq[top]**LOCK['choice']['utility'])


def prepare(part):
    dst=ROOT/'cache'/part
    dst.mkdir(parents=True,exist_ok=True)
    ds=Rows(part)
    opt=LOCK['choice']
    odds=ds.odds+opt['class_weight']*corrections(ds)+opt['reference_weight']*mem_delta(ds)
    u=utility(odds,ds.top)
    order=np.argsort(-u,axis=1,kind='stable')
    top=np.take_along_axis(ds.top,order,axis=1)
    ranked=np.take_along_axis(odds,order,axis=1)
    if part in ('blind','test'):
        assert np.array_equal(top[:,0],read(PREV,part+'_pred'))
    np.save(dst/'top.npy',top)
    np.save(dst/'odds.npy',ranked)
    print('Prepared',part,len(top),float(scores(confusion(ds.y,top[:,0])).mean()),flush=True)


class Data:
    def __init__(self,part):
        self.part=part
        src=ROOT/'cache'/part if part=='archive' else CACHE/part
        self.y=read(src,'y')
        self.z=read(src,'z')
        self.top=read(ROOT/'cache'/part,'top')
        self.odds=read(ROOT/'cache'/part,'odds')
        if part=='archive':
            folder=CACHE/'old_archive'
            self.ix=read(src,'ix')
        elif part in ('blind','spare'):
            folder=src
            self.ix=np.arange(len(self.y))
        else:
            folder=SOURCE/('test' if part=='test' else 'selection')
            self.ix=read(src,'ix')
        self.ids=read(folder,'id')
        self.x=read(folder,'X')
        self.s=read(folder,'s')
        assert np.array_equal(self.y,read(folder,'y')[self.ix])

    def totals(self):
        s=self.s[self.ix,:4].astype('f8')
        return np.stack([s[:,2]+s[:,3],s[:,0]+s[:,1]],axis=1)

    def features(self,rows):
        xx=self.x[self.ix[rows]]
        stats=self.s[self.ix[rows]]
        sz,dr=xx[:,2],xx[:,1]
        z=self.z[rows]
        z-=z.max(1,keepdims=True)
        cols=[z,sz*dr,np.log1p(xx[:,0]),np.log1p(stats)]
        for sign in (1,-1):
            for threshold in (0,95,383):
                active=(dr==sign)&(sz>threshold)
                idx=np.argsort(~active,axis=1,kind='stable')[:,:12]
                val=np.where(active,sz,-1)
                cols.append(np.take_along_axis(val,idx,axis=1))
                # Last same-direction sizes also distinguish exchanges that moved in position.
                n=active.sum(1)
                last=(n[:,None]-np.arange(1,5)).clip(0,29)
                order=np.argsort(~active,axis=1,kind='stable')
                cols.append(np.where(n[:,None]>=np.arange(1,5),np.take_along_axis(val,np.take_along_axis(order,last,axis=1),axis=1),-1))
        return np.column_stack(cols).astype('f4')


if __name__=='__main__':
    for name in sys.argv[1:]:
        prepare(name)

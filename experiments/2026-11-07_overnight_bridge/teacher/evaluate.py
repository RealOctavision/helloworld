"""Confirm already locked teacher cells without changing selection or data."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import matrix as m
q=m.q

SCHOOL=m.ROOT/'experiments/2026-10-30_midterm_restart/prepared/google_included20'
COMMON=m.ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'
SAMPLE=m.ROOT/'experiments/2026-11-06_mixed20_paired_final/review/replication/S_May.npz'
SPLITS=('202504','202505','MayS')


def get_data(split):
    if split=='MayS':
        with np.load(SAMPLE) as a:
            x,y,d,ids,w = (a[k] for k in ('X','y','day','id','weight'))
        manifest=q.read(SAMPLE.parent/'manifest.json')
        assert manifest['classes']==q.read(m.SRC/'data.json')['classes']
        assert len(y)==65270 and int(round(w.sum()))==634288
        return x.astype('f4',copy=False),y,d,ids,w,q.sha(SAMPLE)
    path=COMMON/f'google_included20_{split}.npz'
    with np.load(path) as a:
        x,y,ids=(a[k] for k in ('X','y','id'))
    metapath=SCHOOL/f'evaluation_{split}.npz'
    with np.load(metapath) as b:
        mask=np.isin(b['id'],ids)
        np.testing.assert_array_equal(b['id'][mask],ids)
        np.testing.assert_array_equal(b['y'][mask],y)
        day=b['day'][mask]
    return x.astype('f4',copy=False),y,day,ids,np.ones(len(y)),q.sha(path)


def confusion(y,p,w):
    return np.bincount(y*20+p,weights=w,minlength=400).reshape(20,20)


def metrics(a):
    a=np.asarray(a,dtype=np.float64)
    sup=a.sum(axis=-1,keepdims=True)
    b=np.divide(a,sup,out=np.zeros_like(a),where=sup>0)
    def scores(x):
        den=x.sum(-1)+x.sum(-2)
        return np.divide(2*x.diagonal(axis1=-2,axis2=-1),den,out=np.zeros_like(den),where=den>0)
    return {'natural':scores(a).mean(axis=-1),'uniform':scores(b).mean(axis=-1),
            'accuracy':a.trace(axis1=-2,axis2=-1)/a.sum(axis=(-1,-2)),'services':scores(a)}


def csvwrite(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    tmp.replace(path)


class MatrixModel:
    def __init__(self, cell, lock):
        for name,h in lock.items():
            assert q.sha(cell/f'{name}.pt')==h
        model=q.lib.Teacher(20)
        model.load_state_dict(torch.load(cell/'single.pt',weights_only=True,map_location='cpu'))
        self.extractor=q.TemporalFeatures(model.eval(),20)
        self.heads={}
        for mode in m.FEATURE_MODES:
            ckpt=torch.load(cell/f'{mode}.pt',weights_only=True,map_location='cpu')
            head=q.FeatureHead(len(ckpt['mean']),20)
            head.load_state_dict(ckpt['model'])
            self.heads[mode]=head.eval(), ckpt['mean'].numpy(), ckpt['std'].numpy()

    @torch.inference_mode()
    def predict(self,x):
        out={k:[] for k in ('single',*m.FEATURE_MODES)}
        for offset in range(0,len(x),2048):
            z,prior=self.extractor.extract(x[offset:offset+2048])
            out['single'].append(prior.argmax(1).astype('u1'))
            for k,(net,mean,std) in self.heads.items():
                features=m.normalize(z,mean,std,k)
                logits=q.infer(net,features,512)
                out[k].append((.75*q.softmax(logits)+.25*prior).argmax(1).astype('u1'))
        return {k:np.concatenate(v) for k,v in out.items()}


def main():
    lock=q.read(m.HERE/'matrix_lock.json')
    assert q.sha(m.HERE/'design_lock.json')==lock['design_sha256']
    out=m.HERE/'readout';out.mkdir(exist_ok=True)
    rows=[];services=[];receipt={}
    for split in SPLITS:
        x,y,day,ids,w,h=get_data(split)
        np.testing.assert_array_equal(np.unique(y),np.arange(20))
        receipt[split]={'n':len(y),'source_sha256':h,'id_sha256':m.rowhash(ids),'y_sha256':m.rowhash(y)}
        if split!='MayS':
            sx=m.SRC/'readout'/f'{split}_301.json'; assert q.read(sx)['source_sha256']==h
        for n in m.SIZES:
            for seed in m.SEEDS:
                for date in m.MONTHS:
                    cell=m.mkcell(date,n,seed)
                    archive=out/f'{split}_{cell.name}.npz'
                    state=out/f'{split}_{cell.name}.json'
                    if state.exists():
                        record=q.read(state); assert q.sha(archive)==record['archive_sha256']
                        assert record['source_sha256']==h and record['model_hashes']==lock['cells'][cell.name]
                        with np.load(archive) as z:
                            np.testing.assert_array_equal(z['id'],ids)
                            pred={k:z[k] for k in ('single',*m.FEATURE_MODES)}
                    else:
                        model=MatrixModel(cell,lock['cells'][cell.name])
                        pred=model.predict(x)
                        m.to_npz(archive,id=ids,y=y,day=day,weight=w,**pred)
                        q.dump(state,dict(source_sha256=h,archive_sha256=q.sha(archive),model_hashes=lock['cells'][cell.name]))
                    for name,p in pred.items():
                        mm=metrics(confusion(y,p,w))
                        rows.append(dict(split=split,seed=seed,fit_time=date,fit_labels=n,readout=name,
                                         n=len(y),weighted_n=float(w.sum()),**{k:float(mm[k]) for k in ('natural','uniform','accuracy')}))
                        for cls,num in enumerate(mm['services']):
                            services.append(dict(split=split,seed=seed,fit_time=date,fit_labels=n,readout=name,
                                                 service=q.read(m.SRC/'data.json')['classes'][cls],f1=float(num),support=int((y==cls).sum())))
                    print(split,cell.name,'done',flush=True)
    csvwrite(out/'per_seed.csv',rows)
    csvwrite(out/'per_service.csv',services)
    q.dump(out/'verification.json',dict(source=receipt,lock=q.sha(m.HERE/'matrix_lock.json'),script=q.sha(Path(__file__)),
                                             score_rows=len(rows),service_rows=len(services)))


if __name__=='__main__':
    m.setup();main()

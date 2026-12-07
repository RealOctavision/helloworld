"""Memory-augmented multi-month teacher, with locked validation and inference modes."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits
import sys

import matrix as m
import evaluate as ev
REPLAY=m.ROOT/'side_experiments/2026-11-05_temporal_robustness'
sys.path.insert(0,str(REPLAY));import replay_core as rc
q=m.q
OUT=m.HERE/'retrieval'
K_LIST=(16,64)
MIXES=(0,.2,.4,.6,.8)
RECIPE=m.HERE/'RETRIEVAL_PROTOCOL.md'


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)


class Index:
    def __init__(self, arrays):
        self.center=arrays['center'];self.transform=arrays['transform']
        self.centroids=arrays['centroids'];self.vectors=arrays['vectors'];self.y=arrays['y']
        self.order=np.argsort(arrays['assign'],kind='stable')
        self.vectors=self.vectors[self.order]
        self.y=self.y[self.order]
        self.offsets=np.searchsorted(arrays['assign'][self.order],np.arange(len(self.centroids)+1))
        self.center_norm=np.einsum('ij,ij->i',self.centroids,self.centroids)/2

    @classmethod
    def fit(cls,seed,out):
        with np.load(m.SRC/f'fit_{seed}.npz') as a: ids=a['id']; y=a['y']
        with np.load(m.SRC/f'teacher_candidates_{seed}.npz') as a: np.testing.assert_array_equal(a['id'],ids)
        with np.load(m.SRC/f'teacher_features_{seed}.npz') as a: raw=a['fit'][:,:896].astype('f4')
        assert raw.shape==(len(y),896)
        idx=np.random.default_rng(seed+17123).choice(len(raw),min(20000,len(raw)),replace=False)
        sample=raw[idx].astype('f8'); center=sample.mean(0)
        sample-=center
        eig,axes=np.linalg.eigh(sample.T@sample/len(sample));take=np.argsort(eig)[-64:][::-1]
        transform=(axes[:,take]/np.power(np.maximum(eig[take],1e-9),.25)).astype('f4')
        center=center.astype('f4')
        vectors=np.empty((len(raw),64),'f4')
        for lo in range(0,len(raw),2048):
            vectors[lo:lo+2048]=unit((raw[lo:lo+2048]-center)@transform)
        del raw
        km=MiniBatchKMeans(n_clusters=256,n_init=1,random_state=seed+17123,batch_size=1024,max_iter=50,
                           max_no_improvement=12,reassignment_ratio=.01)
        km.fit(vectors)
        arrays=dict(center=center,transform=transform,centroids=km.cluster_centers_.astype('f4'),vectors=vectors,
                    assign=km.labels_.astype('int32'),y=y.astype('int16'),id=ids.astype('int64'))
        m.to_npz(out,**arrays)
        return cls(arrays)

    def predict_many(self,raw,want=K_LIST):
        v=unit((raw[:,:896].astype('f4',copy=False)-self.center)@self.transform)
        k=max(want)
        top=np.argpartition(-(v@self.centroids.T-self.center_norm),3,axis=1)[:,:4]
        scores=np.full((len(v),k),-np.inf,dtype='f4')
        labels=np.zeros((len(v),k),dtype='int16')
        present=np.unique(top)
        for cluster in present:
            lo,hi=self.offsets[cluster:cluster+2]
            indices=np.flatnonzero(np.any(top==cluster,axis=1))
            if hi==lo:continue
            for start in range(0,len(indices),256):
                rows=indices[start:start+256]
                local=v[rows]@self.vectors[lo:hi].T
                limit=min(k,hi-lo)
                if limit==hi-lo:
                    chosen=np.broadcast_to(np.arange(limit),(len(rows),limit))
                else:
                    chosen=np.argpartition(-local,limit-1,axis=1)[:,:limit]
                candidates=np.concatenate((scores[rows],np.take_along_axis(local,chosen,axis=1)),axis=1)
                classes=np.concatenate((labels[rows],self.y[lo+chosen]),axis=1)
                keep=np.argpartition(-candidates,k-1,axis=1)[:,:k]
                scores[rows]=np.take_along_axis(candidates,keep,axis=1)
                labels[rows]=np.take_along_axis(classes,keep,axis=1)
        order=np.argsort(-scores,axis=1,kind='stable')
        scores=np.take_along_axis(scores,order,axis=1)
        labels=np.take_along_axis(labels,order,axis=1)
        assert np.isfinite(scores[:,0]).all()
        row=np.arange(len(v))[:,None]
        out={}
        for kk in want:
            weights=np.exp((scores[:,:kk]-scores[:,:1])/.05)
            weights/=weights.sum(1,keepdims=True)
            prob=np.zeros((len(v),m.C),dtype='f4')
            np.add.at(prob,(row,labels[:,:kk]),weights)
            out[kk]=prob
        return out


class ServingTeacher:
    """Run on canonical X=[N,3,30]. The selected setting is fixed by March data."""
    def __init__(self,seed,which='selected'):
        lock=q.read(OUT/'selection_lock.json')
        if which not in ('baseline','selected','diagnostic'):raise ValueError(which)
        if which=='baseline':
            self.k,self.mix=16,0.
        else:
            cfg=lock[which]
            self.k,self.mix=cfg['k'],cfg['mix']
        self.teacher=rc.Teacher('mixed20',seed)
        self.index=None
        if self.mix:
            path=OUT/f'index_{seed}.npz';assert q.sha(path)==lock['indices'][str(seed)]
            with np.load(path) as d:self.index=Index(d)

    def prob(self,x):
        if self.index is None:return self.teacher.prob(x)
        probs=[]
        for lo in range(0,len(x),1024):
            f,b=rc.extract('mixed20',self.teacher.old,x[lo:lo+1024])
            b=self.teacher.from_features(f,b)
            local=self.index.predict_many(f,(self.k,))[self.k]
            probs.append((1-self.mix)*b+self.mix*local)
        return np.concatenate(probs)

    def predict(self,x):
        return self.prob(x).argmax(1)


def components(t,index,x):
    buf={'base':[],'16':[],'64':[]}
    for start in range(0,len(x),1024):
        f,old=rc.extract('mixed20',t.old,x[start:start+1024])
        q0=t.from_features(f,old)
        local=index.predict_many(f)
        buf['base'].append(q0)
        for k in K_LIST:buf[str(k)].append(local[k])
    return {k:np.concatenate(v) for k,v in buf.items()}


def component_pred(components,k,mix):
    return ((1-mix)*components['base']+mix*components[str(k)]).argmax(1)


def rules(rows,base):
    grouped={}
    for row in rows:
        key=(row['k'],row['mix'])
        ref=base[(row['seed'],row['period'])]
        grouped.setdefault(key,[]).append((row['natural']-ref['natural'],row['uniform']-ref['uniform']))
    cand=[]
    for (k,mix),d in grouped.items():
        d=np.asarray(d)
        cand.append(dict(k=k,mix=mix,min_natural=float(d[:,0].min()),mean_natural=float(d[:,0].mean()),
                         min_uniform=float(d[:,1].min()),eligible=bool(d[:,0].min()>=0 and d[:,1].min()>=-.003)))
    sort=lambda c:(c['min_natural'],c['mean_natural'],-c['mix'],-c['k'])
    selected=max((c for c in cand if c['eligible']),key=sort)
    diagnostic=max((c for c in cand if c['mix']!=0),key=sort)
    return selected,diagnostic,cand


def fit_select():
    OUT.mkdir(exist_ok=True)
    protocol_lock=dict(recipe=q.sha(RECIPE),script=q.sha(Path(__file__)),k=list(K_LIST),alpha=list(MIXES),
                       seed=list(m.SEEDS),source_sha={str(s):q.sha(m.SRC/f'teacher_features_{s}.npz') for s in m.SEEDS},
                       fit_sha={str(s):q.sha(m.SRC/f'fit_{s}.npz') for s in m.SEEDS},
                       current_teacher=q.sha(REPLAY/'mixed20/teacher_selected.json'),
                       q1_archive=q.sha(m.SRC/'lock.json'),val_sha=q.sha(m.VAL))
    m.jsonlocked(OUT/'design.json',protocol_lock)
    inds={};rows=[];base={}
    with np.load(m.VAL) as a: val={k:a[k] for k in ('X','y','id','time_first')}
    for seed in m.SEEDS:
        path=OUT/f'index_{seed}.npz'
        if not path.exists():idx=Index.fit(seed,path)
        else:
            with np.load(path) as a:idx=Index(a)
        inds[str(seed)]=q.sha(path)
        cached=OUT/f'dev_probs_{seed}.npz'
        if not cached.exists():
            t=rc.Teacher('mixed20',seed)
            comp=components(t,idx,val['X'])
            np.testing.assert_allclose(comp['base'][:64],t.prob(val['X'][:64]),rtol=.001,atol=.00004)
            m.to_npz(cached,id=val['id'],**comp)
        with np.load(cached) as a:
            np.testing.assert_array_equal(a['id'],val['id'])
            comp={k:a[k] for k in ('base','16','64')}
        for k in K_LIST:
            for mix in MIXES:
                if k!=K_LIST[0] and mix==0:continue
                pred=component_pred(comp,k,mix)
                for period,mask in zip(('early','late'),q.block_masks(val)):
                    r=q.metrics(val['y'][mask],pred[mask],m.C)
                    row=dict(seed=seed,period=period,k=k,mix=mix,n=int(mask.sum()),
                             natural=r['macro_f1'],uniform=r['uniform_macro_f1'],accuracy=r['accuracy'])
                    rows.append(row)
                    if mix==0:base[seed,period]=row
        del comp,idx
        print('validated neighbor',seed,flush=True)
    ev.csvwrite(OUT/'development.csv',rows)
    selected,diagnostic,candidates=rules(rows,base)
    lock=dict(selected=selected,diagnostic=diagnostic,candidates=candidates,indices=inds,validation_probability_sha={str(s):q.sha(OUT/f'dev_probs_{s}.npz') for s in m.SEEDS},
              design_sha=q.sha(OUT/'design.json'),development_sha=q.sha(OUT/'development.csv'))
    m.jsonlocked(OUT/'selection_lock.json',lock)
    print('chosen',selected,'diagnostic',diagnostic,flush=True)


def ext_data():
    r=m.ROOT/'experiments/2026-11-06_mixed20_paired_final/review'
    t=r/'external_new_source/archive_extension/sample.npz'
    extracted=q.read(t.with_name('extraction.json')); assert q.sha(t)==extracted['sample_sha256']
    yield 'Technion',t,'X'
    receipt=q.read(r/'external_tehran/extraction.json')
    paths=[p for p in Path('/private/tmp').glob('capstone-tehran.*/sample.npz') if q.sha(p)==receipt['sample_sha256']]
    if not paths:raise FileNotFoundError('hash-verified Tehran sample unavailable')
    yield 'Tehran',paths[0],None


def confirm():
    lock=q.read(OUT/'selection_lock.json')
    assert q.sha(OUT/'development.csv')==lock['development_sha']
    rows=[];external=[];service=[];cost=[]
    cols={k:(v['k'],v['mix']) for k,v in [('selected',lock['selected']),('diagnostic',lock['diagnostic'])]}
    cols['baseline']=(16,0)
    for seed in m.SEEDS:
        ix=OUT/f'index_{seed}.npz';assert q.sha(ix)==lock['indices'][str(seed)]
        with np.load(ix) as a:idx=Index(a)
        t=rc.Teacher('mixed20',seed)
        for split in ev.SPLITS:
            x,y,day,ids,w,h=ev.get_data(split)
            dest=OUT/f'pred_{split}_{seed}.npz'
            if dest.exists():
                with np.load(dest) as a:
                    np.testing.assert_array_equal(a['id'],ids);np.testing.assert_array_equal(a['y'],y)
                    p={name:a[name] for name in cols}
            else:
                parts=components(t,idx,x)
                p={name:component_pred(parts,*cfg).astype('u1') for name,cfg in cols.items()}
                del parts
                m.to_npz(dest,id=ids,y=y,day=day,weight=w,**p)
            if split!='MayS':
                with np.load(REPLAY/f'mixed20/confirmation/{split}_reference_{seed}.npz') as a:
                    np.testing.assert_array_equal(a['id'],ids);np.testing.assert_array_equal(a['y'],y)
                    # Vectorized inference can differ in near-boundary decisions between
                    # hardware/BLAS; record exact disagreements and enforce a tight bound.
                    different=int(np.count_nonzero(a['teacher']!=p['baseline']))
                assert different/len(y)<.0001
            else:different=None
            for name,a in p.items():
                cm=ev.confusion(y,a,w);mm=ev.metrics(cm)
                rows.append(dict(seed=seed,split=split,model=name,k=cols[name][0],alpha=cols[name][1],n=len(y),
                                 weighted_n=float(w.sum()),baseline_disagreement=different,
                                 **{k:float(mm[k]) for k in ('natural','uniform','accuracy')}))
                for c,f in enumerate(mm['services']):service.append(dict(seed=seed,split=split,model=name,
                                      service=q.read(m.SRC/'data.json')['classes'][c],f1=float(f),support=int((y==c).sum())))
            print('retrieval confirmation',split,seed,flush=True)
        for name,path,feature in ext_data():
            with np.load(path) as z:
                key=feature or ('x' if 'x' in z.files else 'X')
                x=z[key].astype('f4');y=z['y'].astype(int)
                if name=='Technion':assert len(y)==204
            comp=components(t,idx,x)
            for family,cfg in cols.items():
                yp=component_pred(comp,*cfg)
                c=np.bincount(y,minlength=m.C);ok=np.bincount(y[yp==y],minlength=m.C)
                external.append(dict(site=name,seed=seed,model=family,n=len(y),observed_classes=int((c>0).sum()),
                                     balanced_recall=float((ok[c>0]/c[c>0]).mean()),accuracy=float((yp==y).mean()),
                                     support=c.astype(int).tolist(),hits=ok.astype(int).tolist(),source_sha256=q.sha(path)))
        cfg=lock['diagnostic'];candidate=ServingTeacher(seed,'diagnostic')
        with np.load(m.VAL) as a:
            xr=a['X'][np.random.default_rng(70112).choice(len(a['id']),364,replace=False)]
        timings={name:[] for name in ['baseline','diagnostic']}
        gen=np.random.default_rng(seed)
        for i,row in enumerate(xr):
            for label in gen.permutation(['baseline','diagnostic']):
                start=time.perf_counter_ns()
                model=t if label=='baseline' else candidate
                model.predict(row[None])
                if i>=32:timings[label].append((time.perf_counter_ns()-start)/1e6)
        for label,times in timings.items():
            cost.append(dict(seed=seed,model=label,n=len(times),p50_ms=float(np.percentile(times,50)),
                             p95_ms=float(np.percentile(times,95)),index_archive_bytes=ix.stat().st_size if label!='baseline' else 0))
    ev.csvwrite(OUT/'scores.csv',rows);ev.csvwrite(OUT/'services.csv',service)
    ev.csvwrite(OUT/'external.csv',external);ev.csvwrite(OUT/'cost.csv',cost)
    q.dump(OUT/'receipt.json',dict(lock=q.sha(OUT/'selection_lock.json'),score_sha=q.sha(OUT/'scores.csv'),
                                   services_sha=q.sha(OUT/'services.csv'),external_sha=q.sha(OUT/'external.csv'),
                                   cost_sha=q.sha(OUT/'cost.csv'),script_sha=q.sha(Path(__file__))))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['fit','test']);a=ap.parse_args()
    m.setup()
    with threadpool_limits(limits=1):
        if a.phase=='fit':fit_select()
        else:confirm()

"""Learn service evidence from the 4.73M original training flows, then rank candidates."""
import argparse
import json

import lightgbm as lgb
import numpy as np
import os
from train import CACHE, SOURCE, HERE, LABELS, SEED, Rows, corrections, decide, dump, metric, read, burst25, HCOLS
MEMFEATS = os.environ.get('MEMFEATS') == '1'  # pattern ranker also sees burst + visible header features (needs FEATS=1)

BINS = 1 << 17
VIEWS = 16
ROOT = HERE / 'reference'
ROOT.mkdir(exist_ok=True)


def views(xx, stats):
    size = xx[:,2].astype('i4')
    direction = xx[:,1].astype('i4')
    n = (direction != 0).sum(1)
    output = []
    def add(values, keep):
        h = np.full(len(size), np.uint64(14695981039346656037))
        for column in values.T:
            h = (h ^ (column.astype('i8') + 65536).astype('u8')) * np.uint64(1099511628211)
        h ^= h >> np.uint64(32)
        output.append(np.where(keep,(h & np.uint64(BINS-1)).astype('i4'),BINS))
    for lo,hi,step in ((0,8,2),(3,11,8),(8,18,16),(16,26,16)):
        vals = ((size[:,lo:hi]+step//2)//step + 1)*direction[:,lo:hi]
        add(vals,n >= hi)
    heads = []
    for dr in (1,-1):
        for threshold in (0,95):
            m = (direction==dr)&(size>threshold)
            count = m.sum(1)
            order = np.argsort(~m,axis=1,kind='stable')
            a = np.take_along_axis(np.where(m,size,-500),order,axis=1)
            add((a[:,:5]+2)//4,count>=5)
            idx = np.maximum(0,count[:,None]-np.arange(1,6))
            tail = np.take_along_axis(a,idx,axis=1)
            add((tail+4)//8,count>=5)
            if threshold==95:
                heads.append(a[:,:4])
    for step in (8,32):
        add(np.column_stack([(v+step//2)//step for v in heads]),(heads[0][:,2]>=0)&(heads[1][:,2]>=0))
    for dr, j in ((1,0),(-1,1)):
        mask = direction==dr
        remaining = np.maximum(stats[:,j]-(size*mask).sum(1),0)
        beyond = np.maximum(stats[:,2+j]-mask.sum(1),0)
        volume = np.rint(np.log1p(np.maximum(stats[:, :2],0))*4).astype('i4')
        add(np.column_stack([volume,np.rint(np.log1p(remaining)*3),np.rint(np.log1p(beyond)*4),np.minimum(45,stats[:,2+j])]),n>0)
    assert len(output)==VIEWS
    return np.column_stack(output)


def build():
    x,s,y = [read(SOURCE/'train',k) for k in ('X','s','y')]
    counts = np.zeros((VIEWS,BINS+1,53),'u4')
    for lo in range(0,len(y),24000):
        sl=slice(lo,lo+24000)
        bins=views(x[sl],s[sl])
        for v in range(VIEWS):
            np.add.at(counts[v], (bins[:,v],y[sl]), 1)
    for v in range(VIEWS):
        assert np.array_equal(counts[v].sum(0),np.bincount(y,minlength=53))
    counts[:,BINS,:]=0
    np.save(ROOT/'counts.npy',counts)
    np.save(ROOT/'prior.npy',np.bincount(y,minlength=53)/len(y))
    print('Built reference table from',len(y),'training flows.',flush=True)


class Memory:
    def __init__(self):
        self.counts=read(ROOT,'counts')
        self.tot=self.counts.sum(2,dtype='u4')
        self.prior=read(ROOT,'prior')

    def matrix(self,data,rows):
        z,top,odds=data.z[rows],data.top[rows],data.odds[rows]
        vals=np.take_along_axis(z,top,axis=1)
        mask=(vals[:,:1]-vals < 9) & (vals[:,:1]-vals[:,1:2] < 9)
        r,k=np.nonzero(mask)
        candidates=top[r,k]
        idx=data.index[rows]
        x,s=data.x[idx],data.s[idx]
        bins=views(x,s)
        fr=[candidates,top[r,0],top[r,1],k,odds[r,k],odds[r,0],odds[r,1],
            (x[:,1]!=0).sum(1)[r]]
        for v in range(VIEWS):
            key=bins[r,v]
            count=self.counts[v,key,candidates]
            total=self.tot[v,key]
            expected=(total+24)*self.prior[candidates]
            ratio=np.log((count+24*self.prior[candidates])/expected)
            fr.extend([ratio,np.log1p(total)])
        if MEMFEATS:
            h,e,t=(np.asarray(v[rows]) for v in data.visible)
            extra=np.column_stack([burst25(x),h[:,HCOLS].astype('f4'),e.astype('f4'),t.astype('f4')])[r]
            fr.extend(extra.T)
        return r,k,np.column_stack(fr).astype('f4')


def train_memory():
    ref=Memory()
    root=CACHE/'spare'
    data=Rows('spare')
    metadata=json.loads((root/'cohort_ready.json').read_text())
    iw=np.array(metadata['all_eligible'])/metadata['support']
    support=np.array(metadata['all_eligible'])
    weight=np.sqrt(support.max()/support).clip(1,18)
    truth,base,xx,weights=[],[],[],[]
    for lo in range(0,len(data.y),12000):
        rows=np.arange(lo,min(lo+12000,len(data.y)))
        r,k,f=ref.matrix(data,rows)
        candidate=data.top[rows[r],k]
        y=data.y[rows[r]]
        xx.append(f)
        truth.append(y==candidate)
        base.append(data.odds[rows[r],k])
        weights.append(iw[y]*weight[candidate])
    w=np.concatenate(weights)
    ds=lgb.Dataset(np.concatenate(xx),label=np.concatenate(truth).astype('i4'),init_score=np.concatenate(base).astype('f8'),
                   weight=w/w.mean(),categorical_feature=[0,1,2])
    net=lgb.train(dict(objective='binary',num_leaves=63,min_data_in_leaf=100,lambda_l2=6,
                       learning_rate=.06,max_bin=127,num_threads=3,verbosity=-1,feature_fraction=.87,
                       seed=SEED,force_col_wise=True,deterministic=True),ds,num_boost_round=200)
    net.save_model(str(ROOT/'ranker.txt'))
    dump('reference_fit.json',dict(reference_rows=int(read(SOURCE/'train','y').size),head_flows=len(data.y),
                                  candidate_examples=len(w),bucket_count=BINS,views=VIEWS))
    print('Trained reference scorer on',len(w),'candidate decisions.',flush=True)


def mem_delta(data, ref=None, net=None):
    ref=Memory() if ref is None else ref
    net=lgb.Booster(model_file=str(ROOT/'ranker.txt')) if net is None else net
    delta=np.zeros_like(data.odds)
    for lo in range(0,len(data.z),12000):
        rows=np.arange(lo,min(lo+12000,len(data.z)))
        r,k,f=ref.matrix(data,rows)
        delta[rows[r],k]=net.predict(f,raw_score=True,num_threads=3)
    return delta


def select():
    data=Rows('valid')
    a=corrections(data)
    b=mem_delta(data)
    base=metric(data.y,data.top[:,0])
    grid=[]
    for wa,wb in [(0,0),(.5,0),(1,0),(0,.5),(0,1),(.5,.5),(.35,.85),(.75,.45)]:
        d=wa*a+wb*b
        for u in (0.,.4,1.):
            p=decide(data,d,(1.,u),base)
            m=metric(data.y,p)
            grid.append(dict(class_weight=wa,reference_weight=wb,utility=u,f1=m['macro_f1'],accuracy=m['accuracy']))
    best=max(grid,key=lambda m:m['f1'])
    dump('selected.json',dict(choice=best,validation_rows=len(data.y),base=base,options=grid,labels=LABELS,
                              selection='12-month validation 53-class macro-F1'))
    print('Locked',best,'baseline',base['macro_f1'],flush=True)


def evaluate_selected():
    lock=json.loads((HERE/'selected.json').read_text())
    best=lock['choice']
    for part in ('blind','test'):
        ds=Rows(part)
        a=corrections(ds) if best['class_weight'] else 0.
        b=mem_delta(ds) if best['reference_weight'] else 0.
        pred=decide(ds,best['class_weight']*a+best['reference_weight']*b,(1.,best['utility']),lock['base'])
        before,after=metric(ds.y,ds.top[:,0]),metric(ds.y,pred)
        np.save(HERE/(part+'_pred.npy'),pred)
        dump(part+'.json',dict(rows=len(pred),before=before,after=after,
                               fixed=int(((pred==ds.y)&(ds.top[:,0]!=ds.y)).sum()),
                               lost=int(((pred!=ds.y)&(ds.top[:,0]==ds.y)).sum())))
        print(part,before['macro_f1'],after['macro_f1'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['build','train_memory','select','evaluate_selected'])
    globals()[parser.parse_args().stage]()

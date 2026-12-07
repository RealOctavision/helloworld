"""Causal server-history reranker. Inputs are prior model predictions and current candidate scores."""
from pathlib import Path
import argparse,json
import numpy as np
def columns(data,keys):
    arrays=[np.asarray(data[k]) for k in keys]
    if any(x.ndim!=1 or len(x)!=len(arrays[0]) for x in arrays):raise ValueError('Expected equally long one-dimensional history metadata')
    return arrays
def distance(scores,top,choice):
    idx=(top==choice[:,None]).argmax(1);return scores.max(1)-scores[np.arange(len(top)),idx]
def correction(past,now,config):
    end,host,group,label=columns(past,['end','host','group','pred']);start,host1,group1=columns(now,['start','host','group'])
    top=np.asarray(now['top']);scores=np.asarray(now['scores'],'f4')
    if top.shape!=(len(start),4) or scores.shape!=top.shape or not np.issubdtype(top.dtype,np.integer) or np.any(top<0) or np.any(top>=53):raise ValueError('Expected four service indices and scores per row')
    if not np.isfinite(scores).all() or not np.isfinite(end).all() or not np.isfinite(start).all() or not np.isin(label,np.arange(53)).all():raise ValueError('Invalid times, scores, or service index')
    if not len(end) or not len(start):return scores.copy()
    w=int(config['window']);alpha=float(config['alpha']);weight=float(config['weight']);p=np.asarray(config['prior'],'f8')
    if p.shape!=(53,) or not (p>0).all() or not np.isclose(p.sum(),1):raise ValueError('Invalid training service frequencies')
    t=np.ceil(end+float(config.get('time_guard',3600))).astype('i8');u=np.floor(start).astype('i8')
    origin=min(int(u.min()),int(t.min()))-w-1;t-=origin;u-=origin;span=int(max(t.max(),u.max()))+w+2
    def counts(sorted_table,key):return (np.searchsorted(sorted_table,key,'left')-np.searchsorted(sorted_table,key-w,'left')).astype('f4')
    def layer(a,b,parent,smooth):
        labels=np.asarray(label,'i8');assert (int(max(a.max(initial=0),b.max(initial=0)))*53+54)*span<2**63
        table=np.sort(a*span+t);events=np.sort((a*53+labels)*span+t);res=np.empty_like(parent)
        for lo in range(0,len(b),65536):
            sl=slice(lo,lo+65536);idx=b[sl];c=top[sl].astype('i8');tm=u[sl]
            n=counts(table,idx*span+tm);v=counts(events,(idx[:,None]*53+c)*span+tm[:,None])
            res[sl]=(v+smooth*parent[sl])/(n[:,None]+smooth)
        return res
    def indices(a,b):
        if a.dtype.kind!=b.dtype.kind:raise ValueError('Use the same identifier encoding in history and input')
        _,ix=np.unique(np.concatenate([a,b]),return_inverse=True);return ix[:len(a)],ix[len(a):]
    prior=p[top].astype('f4');glob=layer(np.zeros(len(t),'i8'),np.zeros(len(u),'i8'),prior,100)
    sub=layer(*indices(group,group1),glob,alpha);individual=layer(*indices(host,host1),sub,alpha)
    drift=np.log(np.maximum(1.e-9,glob)/np.maximum(1.e-9,prior)).clip(-5,5)
    bias=np.log(np.maximum(1.e-9,individual)/np.maximum(1.e-9,glob)).clip(-5,5)
    return scores+weight*(.25*drift+bias)
def classify(past,now,config,mode='learned'):
    top=now['top'];raw=now['scores'];rows=np.arange(len(top));base=top[rows,raw.argmax(1)]
    scores=correction(past,now,config);proposed=top[rows,scores.argmax(1)]
    if mode=='unrestricted':return proposed
    focus=np.array(config['focus']);active=np.isin(base,focus)|np.isin(proposed,focus)
    if mode=='protected':return np.where(active,base,proposed)
    if mode!='learned':raise ValueError('Unknown correction mode')
    rule=config.get('guard')
    if rule is None:raise ValueError('No learned service guard in this configuration')
    threshold=np.asarray(rule,'f4')[base.astype('i8')*53+proposed]
    return np.where(active&(distance(scores,top,base)<=threshold),base,proposed)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('past');p.add_argument('now');p.add_argument('config');p.add_argument('output');p.add_argument('--mode',choices=['unrestricted','protected','learned'],default='learned')
    a=p.parse_args()
    with np.load(a.past,allow_pickle=False) as h,np.load(a.now,allow_pickle=False) as n:
        np.save(a.output,classify(h,n,json.loads(Path(a.config).read_text()),a.mode))

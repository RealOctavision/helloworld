"""Hierarchical, past-only server and packet-shape evidence for frozen candidates."""
from flow_history import D,P,read,folder,dump,setup,threadpool_limits,measure,summarize,local_evaluation
from flow_history import ORIGIN,SPAN,range_counts,dataset,pred
from itertools import product
import numpy as np
import json,sys,time
def signature(x):
    d=x[:,1];s=x[:,2];n=(d!=0).sum(1);up=(d>0).sum(1)
    server=np.max(np.where(d<0,s,0),axis=1)
    flips=((d[:,1:]!=d[:,:-1])&(d[:,1:]!=0)).sum(1)
    return (((np.digitize(n,[15,24,30])*3+np.digitize(up/np.maximum(n,1),[.39,.59]))*3+np.digitize(server,[900,1300]))*2+(flips>=7)).astype('i8')
def shape(part):
    name=D/(part+'_shape.npy')
    if name.is_file():return np.load(name)
    if part.startswith('fresh'):x=read(D,part+'_X');ix=np.arange(len(x))
    else:x=read(folder(part),'X');ix=read(P/'cache'/part,'ix')
    a=np.concatenate([signature(np.asarray(x[rr])) for rr in np.array_split(ix,max(1,(len(ix)+16383)//16384))]);np.save(name,a);return a
def facts(part):
    if part.startswith('fresh'):
        loc={k:read(D,part+'_'+k) for k in ['group','start','end']}
        ids=read(D,part+'_id')
    else:
        with np.load(D/(part+'_meta.npz')) as z:loc=dict(z)
        ids=read(folder(part),'id')[read(P/'cache'/part,'ix')]
    return dict(**loc,host=read(D,part+'_host'),shape=shape(part),id=ids)
def history(a,b):
    p=json.loads((P/'final_lock.json').read_text())['header_only']
    aa=facts(a);bb=facts(b)
    aa['pred']=read(P/'cache'/a,p+'_pred');bb['pred']=read(P/'cache'/b,p+'_pred')
    covered=np.isin(bb['id'],aa['id']);return {k:np.concatenate([aa[k],bb[k][~covered]]) for k in aa}
def numeric(ref,query):
    unique,num=np.unique(ref,return_inverse=True);i=np.searchsorted(unique,query);hit=(i<len(unique))&(unique[i.clip(0,len(unique)-1)]==query)
    return num,np.where(hit,i,len(unique))
def count_group(ge,gq,et,qt,y,top,window):
    times=np.sort(ge*SPAN+et);event=np.sort((ge*53+y)*SPAN+et)
    assert (ge.max(initial=0)*53+53)*SPAN<np.iinfo('i8').max
    n=np.empty((len(qt),1),'f4');v=np.empty(top.shape,'f4')
    for lo in range(0,len(top),65536):
        sl=slice(lo,lo+65536);t=qt[sl];g=gq[sl];c=top[sl].astype('i8')
        n[sl,0]=range_counts(times,g*SPAN+t,window)
        v[sl]=range_counts(event,(g[:,None]*53+c)*SPAN+t[:,None],window)
    return n,v
def prepare(part,out):
    h=history('blind','test');q=facts(part);top=out['top']
    et=np.ceil(h['end']+3600).astype('i8')-ORIGIN;qt=np.floor(q['start']).astype('i8')-ORIGIN;y=h['pred'].astype('i8')
    assert et.min()>30*86400 and max(et.max(),qt.max())<SPAN-30*86400
    host,th=numeric(h['host'],q['host']);prefix,tp=numeric(h['group'],q['group']);shape0,ts=h['shape'],q['shape'];assert shape0.max()<72
    # Preserve host/prefix consistency while disconnecting them from labels and geometry inside each date.
    days=np.floor(h['end']/86400).astype('i4');order=np.arange(len(days));rng=np.random.default_rng(22213)
    for d in np.unique(days):
        ii=np.flatnonzero(days==d);order[ii]=rng.permutation(ii)
    pairs={'world':(np.zeros(len(y),'i8'),np.zeros(len(qt),'i8')),'shape':(shape0,ts),'prefix':(prefix,tp),'host':(host,th),
           'prefix_shape':(prefix*72+shape0,tp*72+ts),'host_shape':(host*72+shape0,th*72+ts),
           'shuffled_prefix':(prefix[order],tp),'shuffled_host':(host[order],th),
           'shuffled_prefix_shape':(prefix[order]*72+shape0,tp*72+ts),'shuffled_host_shape':(host[order]*72+shape0,th*72+ts)}
    return dict(pairs=pairs,et=et,qt=qt,y=y,top=top,rows=len(y),day=(q['start']//86400).astype('i4'))
def smooth(count,parent,alpha):
    n,k=count;return (k+alpha*parent)/(n+alpha)
def logratio(v,b):return np.log(np.maximum(1.e-9,v)/np.maximum(1.e-9,b)).clip(-5,5)
MODES=('shape','prefix','host','hierarchy','shuffled')
def adjustments(c,prior,a):
    global_p=smooth(c['world'],prior,100);shape_p=smooth(c['shape'],global_p,32)
    offset=logratio(global_p,prior);shape=logratio(shape_p,global_p);z={'shape':(.25*offset,shape)}
    for tag in ('','shuffled_'):
        pr=smooth(c[tag+'prefix'],global_p,a);ho=smooth(c[tag+'host'],pr,a)
        prs=smooth(c[tag+'prefix_shape'],shape_p,a);hos=smooth(c[tag+'host_shape'],prs,a)
        if not tag:
            z['prefix']=(.25*offset,logratio(pr,global_p));z['host']=(.25*offset,logratio(ho,global_p))
        k='shuffled' if tag else 'hierarchy';z[k]=(logratio(ho,global_p)+.25*offset,logratio(hos,shape_p)+.25*offset)
    return z
def run(part):
    cfgfile=D/'server_lock.json';dev=part=='valid'
    if dev and cfgfile.exists():return
    cfg={} if dev else json.loads(cfgfile.read_text())['methods']
    d=dataset(part);ss=d['scores'];top=d['top'];base=d['pred'];s=prepare(part,d)
    prior=np.bincount(read(P/'cache/train','y'),minlength=53)+1.;prior=(prior/prior.sum())[top].astype('f4')
    if dev:
        y=read(P/'cache/valid','y');floor=measure(y,base)['macro_f1'];best={k:dict(accuracy=-1) for k in MODES}
    else:predictions={};coverage={}
    for window in ([86400,7*86400,28*86400] if dev else sorted({v['window'] for v in cfg.values()})):
        c={k:count_group(*pair,s['et'],s['qt'],s['y'],top,window) for k,pair in s['pairs'].items()}
        for a in ([2,10,48] if dev else sorted({v['alpha'] for v in cfg.values() if v['window']==window})):
            shifts=adjustments(c,prior,a)
            for mode,(a0,a1) in shifts.items():
                if not dev and (cfg[mode]['window'],cfg[mode]['alpha'])!=(window,a):continue
                weights=[.0,.25,.55,.90,1.4,2.] if dev else [cfg[mode]['weight']]
                mixes=([0,.4,.75,1.] if mode in ('hierarchy','shuffled') else [1.]) if dev else [cfg[mode]['mix']]
                for m,w in product(mixes,weights):
                    b=(1-m)*a0+m*a1 if mode in ('hierarchy','shuffled') else a0+a1
                    p=pred(top,ss+w*b)
                    if dev:
                        acc=float((p==y).mean())
                        if acc<best[mode]['accuracy']:continue
                        f1=measure(y,p)['macro_f1']
                        if f1>=floor and (acc,f1)>(best[mode]['accuracy'],best[mode].get('f1',0.)):
                            best[mode]=dict(window=window,alpha=a,weight=w,mix=m,accuracy=acc,f1=f1)
                    else:
                        predictions[mode]=p;coverage[mode]=int((c['host'][0]>0).sum())
        print(part,'completed history window',window,flush=True)
    if dev:
        with cfgfile.open('x') as f:json.dump(dict(methods=best,base_accuracy=float((base==y).mean()),base_f1=floor,history=s['rows'],selection='development only, held-out outcomes not read'),f,indent=2)
        return
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');ev=local_evaluation()
    out={}
    for k,p in {'base':base,**predictions}.items():
        v=summarize(y,s['day'],p,base);v.update(ev.number(y,p),needed_for_95=max(0,int(np.ceil(.95*len(y))-(p==y).sum())));out[k]=v
        np.save(D/(part+'_server_'+k+'_pred.npy'),p)
    dump(D/(part+'_server_results.json'),dict(rows=len(y),observed_classes=len(np.unique(y)),history=s['rows'],coverage=coverage,results=out))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])

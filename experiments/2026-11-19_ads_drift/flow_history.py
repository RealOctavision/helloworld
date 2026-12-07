"""Correct four candidate scores with strictly earlier, label-free service counts."""
from shared import *
from history_rows import D
from itertools import product
from dataclasses import dataclass
from scipy.special import logsumexp
import hashlib
WINDOWS=(3600,86400,7*86400)
# Enough separation between two buckets throughout both releases, including each lookback.
SPAN=400000000
ORIGIN=1600000000
@dataclass
class Bank:
    groups:np.ndarray
    times:np.ndarray
    per_group:np.ndarray
    per_service:np.ndarray
    per_pair:np.ndarray
def bank(group,end,p,perm=False):
    group=np.asarray(group).copy()
    if perm:
        day=np.floor(end/86400).astype('i4');rng=np.random.default_rng(534691)
        for d in np.unique(day):
            i=np.flatnonzero(day==d);group[i]=rng.permutation(group[i])
    groups,g=np.unique(group,return_inverse=True);t=np.ceil(end+3600).astype('i8')-ORIGIN
    assert t.min()>max(WINDOWS) and t.max()<SPAN-max(WINDOWS)
    k=np.asarray(p,'i8')
    return Bank(groups,np.sort(t),np.sort(g*SPAN+t),np.sort(k*SPAN+t),np.sort((g*53+k)*SPAN+t))
def range_counts(sorted_values,key,window):
    return np.searchsorted(sorted_values,key,side='left')-np.searchsorted(sorted_values,key-window,side='left')
def context(b,group,start,top,w):
    g=np.searchsorted(b.groups,group);match=(g<len(b.groups))&(b.groups[g.clip(0,len(b.groups)-1)]==group)
    g=np.where(match,g,len(b.groups)).astype('i8');t=np.floor(start).astype('i8')-ORIGIN
    c=np.asarray(top,'i8')
    total=range_counts(b.times,t,w);local=range_counts(b.per_group,g*SPAN+t,w)
    glob=range_counts(b.per_service,c*SPAN+t[:,None],w)
    per=range_counts(b.per_pair,(g[:,None]*53+c)*SPAN+t[:,None],w)
    return tuple(v.astype('f4') for v in (total[:,None],local[:,None],glob,per))
def adjustment(counts,prior,alpha,mode):
    total,local,glob,per=counts
    gp=(glob+80*prior)/(total+80)
    target=gp if mode=='global' else (per+alpha*gp)/(local+alpha)
    return np.log(np.maximum(1.e-8,target/prior)).clip(-4,4)
def history():
    with np.load(D/'blind_meta.npz') as z:meta=dict(z)
    c=json.loads((P/'final_lock.json').read_text())['header_only']
    p=read(P/'cache/blind',c+'_pred')
    return meta,p
def dataset(part):
    with np.load(D/(part+'_outputs.npz')) as z:data=dict(z)
    if part.startswith('fresh'):data.update({k:read(D,part+'_'+k) for k in ['group','start','end']})
    else:
        with np.load(D/(part+'_meta.npz')) as z:data.update(dict(z))
    return data
def pred(top,scores):return top[np.arange(len(top)),scores.argmax(1)]
def options():
    return [dict(window=w,alpha=a,weight=q) for w,a,q in product(WINDOWS,[4,24,128],[0,.15,.35,.6,1.,1.5,2.2])]
def run(part):
    history_rows,oldp=history();d=dataset(part);top=d['top'];s=d['scores'];parent=d['pred'];assert np.array_equal(parent,pred(top,s))
    train=np.bincount(read(P/'cache/train','y'),minlength=53);prior=(train+1)/(train.sum()+53)
    isdev=part=='valid';lock=D/'lock_hourguard.json'
    if isdev and lock.exists():return
    if not isdev:cfg=json.loads(lock.read_text())
    if isdev:y=read(P/'cache/valid','y')
    modes=('group','global','shuffled');best={};locked_predictions={};coverage={}
    for mode in modes:
        b=bank(history_rows['group'],history_rows['end'],oldp,mode=='shuffled')
        opts=options() if isdev else [cfg['methods'][mode]]
        stats=[]
        for w in sorted({v['window'] for v in opts}):
            relevant=[v for v in opts if v['window']==w]
            # Bound test-cohort working memory; the inference result does not use any truth labels.
            pieces=[];data0=0
            for lo in range(0,len(s),50000):
                sl=slice(lo,lo+50000);cc=context(b,d['group'][sl],d['start'][sl],top[sl],w)
                data0+=int((cc[1]>0).sum());this={}
                for a in sorted({v['alpha'] for v in relevant}):
                    delta=adjustment(cc,prior[top[sl]],a,mode)
                    for v in [v for v in relevant if v['alpha']==a]:
                        this[a,v['weight']]=pred(top[sl],s[sl]+v['weight']*delta)
                pieces.append(this)
            if not isdev:coverage[mode]=data0
            for f in relevant:
                pp=np.concatenate([blk[f['alpha'],f['weight']] for blk in pieces])
                if isdev:
                    mm=measure(y,pp);stats.append(dict(**f,accuracy=mm['accuracy'],f1=mm['macro_f1']))
                else:locked_predictions[mode]=pp
        if isdev:
            basef=measure(y,parent)['macro_f1'];eligible=[r for r in stats if r['f1']>=basef-1.e-12]
            best[mode]=max(eligible,key=lambda r:(r['accuracy'],r['f1'],-r['weight']));print(mode,best[mode],flush=True)
    if isdev:
        with lock.open('x') as f:json.dump(dict(methods=best,source='valid only; fresh labels closed',history_rows=len(oldp),base_rows=len(y),base_accuracy=float((parent==y).mean()),prior=prior.tolist()),f,indent=2)
        return
    # Only now open the evaluation labels.
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');day=np.floor(d['start']/86400).astype('i4');classes=np.unique(y)
    out={};ev=local_evaluation()
    for k,p in {'base':parent,**locked_predictions}.items():
        q=summarize(y,day,p,parent);a=ev.number(y,p);q.update(a,needed_for_95=max(0,int(np.ceil(.95*len(y)))-a['correct']))
        cm=np.bincount(y.astype('i8')*53+p,minlength=2809).reshape(53,53);f1=2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1);q['observed_macro_f1']=float(f1[classes].mean())
        out[k]=q;np.save(D/(part+'_'+k+'_hourguard_pred.npy'),p)
    receipt=dict(rows=len(y),classes=len(classes),days=int(len(np.unique(day))),history_rows=len(oldp),useful_history_rows=coverage,results=out)
    dump(D/(part+'_hourguard_results.json'),receipt);print(part,{k:(v['accuracy'],v['macro_f1']) for k,v in out.items()},flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])

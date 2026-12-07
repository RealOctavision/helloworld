"""Accuracy intervals by capture day and server; report transfer to unseen validation-server identities."""
from shared import *
from server_history import facts
from history_rows import D
def interval(y,p,b,unit):
    _,i=np.unique(unit,return_inverse=True);counts=np.bincount(i);a=np.bincount(i,weights=p==y);before=np.bincount(i,weights=b==y);rng=np.random.default_rng(58379)
    top=[];diff=[];den=np.column_stack([counts,a,a-before])
    for _ in range(25):
        w=rng.poisson(1,(60,len(counts)));s=w@den;ok=s[:,0]>0;z=100*s[ok,1:]/s[ok,0,None];top.extend(z[:,0]);diff.extend(z[:,1])
    return dict(groups=len(counts),absolute=np.quantile(top,[.025,.975]),delta=np.quantile(diff,[.025,.975]))
def run():
    dev=np.unique(read(D,'valid_host'));everything={}
    for part in ('test','blind','fresh2','fresh3','fresh4'):
        q=facts(part);y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');t=(q['start']//86400).astype('i4');host=q['host'];seen=np.isin(host,dev);out={}
        for label,pp,bb in [('teacher',part+'_teacher_chosen_pred',part+'_teacher_base_pred'),('compact',part+'_compact_head_pred',part+'_compact_guard_raw'),('bounded',part+'_packed_under180k_pred',part+'_compact_guard_raw')]:
            fn=D/(pp+'.npy')
            if not fn.exists():continue
            p=np.load(fn,mmap_mode='r')
            if label=='teacher':b=read(D,bb)
            else:
                with np.load(D/(part+'_compact_outputs.npz')) as z:b=z['pred']
            slices={}
            for k,m in [('known',seen),('previously_absent',~seen)]:
                if m.any():slices[k]=dict(rows=int(m.sum()),unique=int(np.unique(host[m]).size),acc=float((p[m]==y[m]).mean()),base=float((b[m]==y[m]).mean()))
            out[label]=dict(acc=float((y==p).mean()),day=interval(y,p,b,t),host=interval(y,p,b,host),dev_host_presence=slices,successes=int((y==p).sum()),required_for95=int(np.ceil(.95*len(y))))
        everything[part]=dict(rows=len(y),models=out)
    dump(D/'uncertainty.json',everything)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run()

"""Isolate how much the other shortlisted services and the coupled solve matter."""
from shared import *
from crossfit import EDGES,solve
from graph_scan import scan
MODES=['one','star','three','vote','uniform','complete']
def change(t,z,d,w,mode,reg):
    w=w.copy()
    if mode=='one':w[:,1:]=0
    if mode=='star':w[:,3:]=0
    if mode=='three':w[:,[2,4,5]]=0
    if mode=='uniform':w=(w>0).astype('f4')
    if mode=='vote':
        out=np.zeros_like(z);den=np.full_like(z,reg)
        for k,(a,b) in enumerate(EDGES):
            strength=w[:,k]*np.exp(z[:,b].clip(-12,0)*.5)
            out[:,a]+=strength*d[:,k].clip(-10,10);out[:,b]-=strength*d[:,k].clip(-10,10)
            den[:,a]+=strength;den[:,b]+=strength
        return out/den
    return solve((range(len(t)),t,z,d,w),'all' if mode=='uniform' else 'closest',reg)
def inputs(part,anchor):
    scan(part,anchor,True);path=P/'cache'/part;score=read(path,'score')
    raw=read(path,'edge_'+anchor+'_delta');sup=read(path,'edge_'+anchor+'_weight')
    for lo in range(0,len(score),12288):
        sl=slice(lo,lo+12288);ii=np.flatnonzero(sup[sl].max(1)>0);ids=ii+lo
        if not len(ids):continue
        b=score[ids];t=np.argsort(-b,axis=1,kind='stable')[:,:4];z=np.take_along_axis(b,t,1);z-=z[:,:1]
        yield ids,t,z,raw[ids],sup[ids]
def fit(anchor):
    path=P/'runs'/('fold_'+anchor);cfg=json.loads((path/'lock.json').read_text())
    y=read(P/'cache/valid','y');base=read(P/'cache/valid','score').argmax(1)
    data=list(inputs('valid',anchor));kind=cfg.get('feature_kind',anchor)
    for mode in MODES:
        dest=P/'runs'/('mask_'+anchor+'_'+mode);dest.mkdir(exist_ok=True)
        if (dest/'lock.json').exists():continue
        opts=[]
        for reg in (.15,1.,4.):
            deltas=[change(t,z,d,w,mode,reg) for ix,t,z,d,w in data]
            for gain in (.5,.85,1.2,1.6):
                p=base.copy()
                for (ix,t,z,*_),delta in zip(data,deltas):p[ix]=t[np.arange(len(ix)),(z+gain*delta).argmax(1)]
                m=measure(y,p);opts.append(dict(reg=reg,w=gain,acc=m['accuracy'],f1=m['macro_f1']))
        choice=max(opts,key=lambda o:(o['acc'],o['f1']));dump(dest/'lock.json',dict(choice=choice,opts=opts,
            feature_kind=kind,anchor=anchor,mode=mode,same_trained_edges=len(cfg['models'])))
        print('matched graph',anchor,mode,choice,flush=True)
def apply(part,name):
    cfg=json.loads((P/'runs'/('mask_'+name)/'lock.json').read_text());o=cfg['choice']
    p=read(P/'cache'/part,'score').argmax(1)
    for ix,t,z,d,w in inputs(part,cfg['anchor']):
        delta=change(t,z,d,w,cfg['mode'],o['reg']);p[ix]=t[np.arange(len(ix)),(z+o['w']*delta).argmax(1)]
    return p
if __name__=='__main__':
    with threadpool_limits(limits=2):fit(sys.argv[1])

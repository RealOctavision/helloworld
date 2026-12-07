"""Combine limited packet and training views on the identical four-service decisions."""
from shared import *
from graph_scan import scan
CONFIGS={
 'canonical_views':['aligned_mid','mass_mid'],
 'canonical_support':['aligned_mid','aligned_supportgold','aligned_supportweak'],
 'canonical_scale':['aligned_mid','aligned_frequent4','aligned_conditional'],
 'canonical_conditional10':['aligned_conditional','aligned_frequent10','aligned_mid'],
 'canonical_conditional24':['aligned_conditional','aligned_frequent24','aligned_mid'],
 'canonical_conditionalmass':['aligned_conditional','mass_mid','aligned_frequent10'],
 'tls_conditional10':['aligned_conditional','tls_mid','aligned_frequent10'],
 'tls_conditionalmass':['aligned_conditional','masstls_mid','aligned_frequent10'],
 'canonical_deep':['mass_mid','aligned_frequent10','aligned_supportweak'],
 'tls_views':['aligned_mid','tls_mid'],
 'tls_mass':['tls_mid','masstls_mid','mass_mid'],
 'tls_support':['tls_mid','tls_supportweak','aligned_supportweak'],
 'tls_scale':['tls_mid','tls_conditional','aligned_frequent4'],
}
def combine(arrays,weights,uncertainty):
    stack=np.stack(arrays).astype('f4');w=np.asarray(weights,'f4')[:,None,None];mean=(stack*w).sum(0)
    if uncertainty:
        # Disagreement in a common additive logit shift changes no decision.
        # Measure only variation in relative margins.
        centered=stack-stack.mean(2,keepdims=True);center=(centered*w).sum(0)
        sd=np.sqrt(((centered-center)**2*w).sum(0).mean(1,keepdims=True))
        mean*=np.exp(-uncertainty*sd)
    return mean
def collect(part,members):
    root=P/'cache'/part
    for a in members:scan(part,a)
    return [read(root,'graph_'+m+'_choice') for m in members]
def fit(name):
    dst=P/'runs'/('blend_'+name);dst.mkdir(exist_ok=True)
    if (dst/'lock.json').exists():return
    members=CONFIGS[name];mat=collect('valid',members);root=P/'cache/valid';z=read(root,'score');y=read(root,'y')
    top=np.argsort(-z,axis=1,kind='stable')[:,:4];base=np.take_along_axis(z,top,axis=1);base-=base[:,:1];rr=np.arange(len(y))
    n=len(members);weights=[np.ones(n)/n]
    for i in range(n):
        w=np.full(n,.4/(n-1));w[i]=.6;weights.append(w)
        if n==2:
            w=np.full(n,.2);w[i]=.8;weights.append(w)
    opts=[]
    for w in weights:
        for uncert in (0,.2,.55):
            d=combine(mat,w,uncert)
            for g in (.9,1.,1.1):
                p=top[rr,(base+g*d).argmax(1)];v=measure(y,p);opts.append(dict(weights=w.tolist(),uncert=uncert,gain=g,acc=v['accuracy'],f1=v['macro_f1']))
    opt=max(opts,key=lambda c:(c['acc'],c['f1']))
    dump(dst/'lock.json',dict(members=members,choice=opt,opts=opts,feature_kind='tls' if name.startswith('tls') else 'aligned'))
    print('combined view',name,opt,flush=True)
def apply(part,name):
    cfg=json.loads((P/'runs'/('blend_'+name)/'lock.json').read_text());mat=collect(part,cfg['members']);o=cfg['choice']
    base=read(P/'cache'/part,'score');pred=np.empty(len(base),'u1')
    for lo in range(0,len(base),8192):
        sl=slice(lo,lo+8192);b=base[sl];t=np.argsort(-b,axis=1,kind='stable')[:,:4];z=np.take_along_axis(b,t,1);z-=z[:,:1]
        d=combine([a[sl] for a in mat],o['weights'],o['uncert']);pred[sl]=t[np.arange(len(t)),(z+o['gain']*d).argmax(1)]
    return pred
if __name__=='__main__':
    with threadpool_limits(limits=2):fit(sys.argv[1])

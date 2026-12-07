"""Train the metric across both rich and previously exhausted service classes."""
from neighbours import *

def fit_balanced(name):
    kind,variant=name.split('_');dst=ROOT/name;dst.mkdir(exist_ok=True)
    if (dst/'metric_ready.json').exists():return
    torch.manual_seed(54623);rng=np.random.default_rng(1974);a,s=normalization(kind)
    m=PacketMetric(len(a),variant);op=torch.optim.AdamW(m.parameters(),lr=.0011,weight_decay=.016)
    parts=['mined','train','old_archive'];labels={p:read(P/'cache'/p,'y') for p in parts}
    y=labels['train'];mine=labels['mined'];ids=[np.flatnonzero(labels['old_archive']==c) for c in range(53)]
    natural=np.asarray(read(PREV/'cache/adapt','eligible_prior'),'f8')+1;natural/=natural.sum()
    counts=np.bincount(mine,minlength=53)
    biases={
        'natural':torch.zeros(53),
        'balanced':torch.from_numpy((-np.log(natural)).astype('f4')),
        'mined':torch.from_numpy(np.log(np.maximum(1.e-10,counts/counts.sum()/natural)).astype('f4'))}
    sub={p:np.zeros(len(labels[p]),'u1') for p in parts}
    host={p:read(P/'cache'/p,'subtype')[:,1] for p in parts}
    for c in range(53):
        rr={p:np.flatnonzero(labels[p]==c) for p in parts};hh=np.concatenate([host[p][rr[p]] for p in parts]);k,n=np.unique(hh,return_counts=True)
        for j,idx in enumerate(np.argsort(-n)[:5],1):
            if n[idx]<70:continue
            for p in parts:sub[p][rr[p][host[p][rr[p]]==k[idx]]]=j
    vy=read(P/'cache/valid','y');vix=np.sort(rng.choice(len(vy),80000,replace=False));best=-1.
    for ep,steps in enumerate([850,900,1000,1050,1100,1150,1150,1200]):
        m.train();op.param_groups[0]['lr']=.0011*(1-.88*ep/8)
        for step in range(steps):
            role=['mined','natural','mined','balanced'][step%4];part={'mined':'mined','balanced':'old_archive','natural':'train'}[role]
            if role=='balanced':
                cs=rng.integers(53,size=640);rows=np.array([ids[c][rng.integers(len(ids[c]))] for c in cs])
            else:rows=rng.integers(len(labels[part]),size=640)
            f=input_features(part,rows,kind,a,s);yy=torch.from_numpy(labels[part][rows].astype('i8'))
            h,z,v=m(f);loss=F.cross_entropy(z+biases[role],yy)
            loss+=.23*F.cross_entropy(v[torch.arange(len(rows)),yy],torch.from_numpy(sub[part][rows].astype('i8')))
            op.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),4);op.step()
        pred=np.concatenate([feature(m,'valid',ii,kind,a,s)[1].argmax(1) for ii in np.array_split(vix,35)])
        met=measure(vy[vix],pred);o=dict(epoch=ep+1,acc=met['accuracy'],f1=met['macro_f1'])
        if o['acc']>best:
            best=o['acc'];torch.save(dict(state=m.state_dict(),mean=torch.from_numpy(a),sd=torch.from_numpy(s)),dst/'metric.pt');dump(dst/'dev.json',o)
        print('supported metric',name,o,flush=True)
    dump(dst/'metric_ready.json',dict(reference=[len(mine),len(y),len(labels['old_archive'])],development=len(vix),classes_per_source=[int((counts>0).sum()),len(ids)]))

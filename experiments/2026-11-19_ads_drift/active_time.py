"""Past-only monthly updates with 500 purchased labels and a fixed historical archive."""
from rolling500 import *
import copy
from scipy.spatial.distance import cdist

def choose_labels(pool,method,seed):
    rng=np.random.default_rng(seed)
    if method in ['natural','predicted_quota']:return select(pool,method,seed)
    z=pool['z'].astype('f4');h=pool['h'].astype('f4');base=z.argmax(1)
    rank=np.partition(z,-2,axis=1)[:,-2:];gap=rank.max(1)-rank.min(1)
    if method=='uncertain':return np.sort(np.lexsort((rng.random(len(z)),gap))[:500])
    # The first 125 labels estimate the recent error of observable predicted
    # services. The second sample spreads labels within high-risk services using
    # the distance to the closest already labelled packet embedding.
    pilot=rng.choice(len(z),125,replace=False)
    support=np.bincount(base[pilot],minlength=53);miss=np.bincount(base[pilot],weights=base[pilot]!=pool['y'][pilot],minlength=53)
    avg=(miss.sum()+1)/(len(pilot)+2)
    risk=(miss+8*avg)/(support+8)
    cnt=np.bincount(base,minlength=53)
    score=np.sqrt(np.maximum(1,cnt))*np.sqrt(np.maximum(.02,risk))
    desired=375*score/score.sum()
    quota=np.floor(desired).astype('i4')
    rest=375-int(quota.sum());quota[np.argsort(quota-desired)[:rest]]+=1
    used=np.zeros(len(z),bool);used[pilot]=True
    for c in range(53):
        ids=np.flatnonzero((base==c)&~used)
        if not len(ids) or not quota[c]:continue
        reps=np.flatnonzero((base==c)&used)
        x=h[ids];near=(x@h[reps].T).max(1) if len(reps) else np.zeros(len(ids))
        # Bounded uncertainty prevents a recurring low-margin pair from taking
        # every label assigned to this service. All selection signals are local.
        u=1/(1+np.exp(gap[ids].clip(0,8)-2))
        for _ in range(min(len(ids),quota[c])):
            p=(1-near+.025)*(.25+.75*u);p[used[ids]]=-1
            k=int(np.argmax(p));used[ids[k]]=True
            near=np.maximum(near,x@x[k])
    left=500-int(used.sum())
    if left:used[rng.choice(np.flatnonzero(~used),left,replace=False)]=True
    selected=np.flatnonzero(used);assert len(selected)==500
    return selected

def enc_joint(net,t,f):
    with torch.no_grad():
        a,c=net.encode(t.long(),f);return torch.cat([a,c],1).numpy()

def cache_joint(name):
    ck=torch.load(OUT/(name+'.pt'),weights_only=True)
    net=Compact(len(ck['avg']));net.load_state_dict(ck['state']);net.eval()
    av,sd=ck['avg'].numpy(),ck['std'].numpy()
    for mo in PERIODS:
        for role in ['pool','query']:
            f=LOC/f'{name}_{mo}_{role}_joint.npy'
            if f.exists():continue
            if role=='query':
                d,_,_=matrices([mo],av,sd)
                vec=[enc_joint(net,t,ff) for t,ff in zip(d['tok'].split(768),d['f'].split(768))]
            else:
                d=month(mo,'train',True);rng=np.random.default_rng(91256+int(mo))
                ids=np.sort(rng.choice(len(d['y']),min(12000,len(d['y'])),replace=False))
                with np.load(LOC/f'{name}_{mo}_{role}.npz') as ref:assert np.array_equal(d['key'][ids],ref['key'])
                vec=[]
                for lo in range(0,len(ids),768):
                    ix=ids[lo:lo+768];x,s,e=d['x'][ix],d['s'][ix],d['e'][ix]
                    vals=np.column_stack([geometry(x,s,e),ledger(x,s),headers(d['q'][ix],d['ev'][ix])])
                    ff=np.clip((vals-av)/sd,-8,8);vec.append(enc_joint(net,torch.from_numpy(tokenize(x)),torch.from_numpy(ff)))
            np.save(f,np.concatenate(vec).astype('f2'))
    archive=LOC/(name+'_archive.npz')
    if not archive.exists():
        fields=[[],[],[]];rng=np.random.default_rng(93719)
        for mo in HIST:
            yy=read(OUT/mo,'y');ix=np.unique(np.concatenate([rng.choice(len(yy),220,replace=False),
                *[rng.choice(rows,min(3,len(rows)),replace=False) for c in range(53) if len(rows:=np.flatnonzero(yy==c))]]))
            f=np.clip((read(OUT/mo,'f')[ix]-av)/sd,-8,8);t=read(OUT/mo,'tok')[ix]
            v=enc_joint(net,torch.from_numpy(t),torch.from_numpy(f));fields[0].append(v);fields[1].append(yy[ix]);fields[2].append(np.full(len(ix),-1))
        np.savez(archive,joint=np.concatenate(fields[0]).astype('f4'),y=np.concatenate(fields[1]),age=np.concatenate(fields[2]))
    return net,ck

def forward(head,arr):
    with torch.inference_mode():return torch.cat([head(chunk) for chunk in torch.from_numpy(arr).split(2048)]).numpy()

def adapt(net,ck,history,archive,mode,seed,query):
    apply=lambda h:nn.Sequential(copy.deepcopy(h.fuse),copy.deepcopy(h.out))
    head=apply(net).eval();head[0][3].p=0
    hist=history[-1:] if mode=='recent' else history
    fields=[(archive['joint'],archive['y'],np.full(len(archive['y']),.42),True)]
    if mode=='recent':fields=[]
    bias=ck['choice']['tilt']*ck['lp'].numpy()
    work=history[-1];z=work['z'];cr=(z.argmax(1)!=work['y'])
    counts=np.bincount(work['y'],minlength=53);err=np.bincount(work['y'],weights=cr,minlength=53)
    risk=(err+5*np.mean(cr))/(counts+5)
    for k,d in enumerate(hist):
        age=len(hist)-k-1;w=np.full(len(d['y']),.72**age)
        if mode=='risk':w*=.7+1.3*risk[d['y']] if age==0 else 1-.5*risk[d['y']]
        fields.append((d['joint'],d['y'],w,False))
    x=np.concatenate([v[0] for v in fields]).astype('f4');y=np.concatenate([v[1] for v in fields]).astype('i8')
    weight=np.concatenate([v[2] for v in fields]).astype('f4');weight/=weight.mean()
    anchor=torch.from_numpy(forward(head,x));src=torch.from_numpy(x);label=torch.from_numpy(y);b=torch.from_numpy(bias)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0007,weight_decay=.02);gen=torch.Generator().manual_seed(seed)
    for _ in range(100):
        ix=torch.randint(len(y),(128,),generator=gen);raw=head(src[ix]);pred=raw-b
        loss=F.cross_entropy(pred,label[ix],reduction='none')
        if mode=='risk':
            # Preserve only the non-target logits, and relax old relationships
            # when the labelled recent examples disagree with the model.
            pp=raw.clone();aa=anchor[ix].clone();pp.scatter_(1,label[ix,None],-1.e4);aa.scatter_(1,label[ix,None],-1.e4)
            kd=-(aa/2).softmax(1).mul((pp/2).log_softmax(1)).sum(1)*4
            loss=loss+.22*kd*torch.from_numpy(1-risk[y[ix]]).float()
        loss=(loss*torch.from_numpy(weight[ix])).mean()
        optimizer.zero_grad();loss.backward();nn.utils.clip_grad_norm_(head.parameters(),3);optimizer.step()
    return forward(head,query)-bias

def run_active(name):
    net,ck=cache_joint(name);history={};locks={};out={}
    archive=dict(np.load(LOC/(name+'_archive.npz')))
    for j in range(1,len(PERIODS)):
        mo=PERIODS[j];prev=PERIODS[j-1]
        pool=dict(np.load(LOC/f'{name}_{prev}_pool.npz'));query=dict(np.load(LOC/f'{name}_{mo}_query.npz'))
        xx=read(LOC,f'{name}_{prev}_pool_joint');qx=np.array(read(LOC,f'{name}_{mo}_query_joint'),'f4')
        base=query['z'].astype('f4');y=query['y'];res={};preds={}
        for method in ['natural','predicted_quota','uncertain','risk_diverse']:
            for seed in SEEDS:
                rows=choose_labels(pool,method,seed+int(prev));h=history.setdefault((method,seed),[])
                h.append(dict(joint=xx[rows].astype('f4'),z=pool['z'][rows].astype('f4'),y=pool['y'][rows]))
                for mode in ['recent','replay','risk']:
                    key=method+'_'+mode;raw=adapt(net,ck,h,archive,mode,seed,qx)
                    weights=[.4,.75,1,1.3] if j==1 else [locks[key]]
                    for w in weights:
                        pred=(base+w*(raw-base)).argmax(1);m=measure(y,pred)
                        res.setdefault((key,w),[]).append([m['accuracy'],m['macro_f1']]);preds.setdefault((key,w),[]).append(pred.astype('u1'))
        if j==1:
            for k,_ in res:
                locks[k]=max([w for key,w in res if key==k],key=lambda w:np.mean(res[k,w],0)[1])
            dump(LOC/(name+'_active_lock.json'),locks)
        out[mo]={k:dict(acc=np.mean(res[k,w],0)[0],f1=np.mean(res[k,w],0)[1],seeds=res[k,w]) for k,w in locks.items()}
        np.savez(LOC/f'{name}_active_{mo}.npz',y=y,day=query['day'],**{k:np.stack(preds[k,w]) for k,w in locks.items()})
        print('rolling',name,mo,max(v['f1'] for v in out[mo].values()),flush=True)
    dump(LOC/(name+'_active.json'),dict(months=out,lock=locks,rows_per_month=500,archive=len(archive['y'])))

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:run_active(name)

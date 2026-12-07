"""Learn short ordered packet motifs inside each recurring service disagreement."""
from shared import *
from sequence import source
from graph_scan import scan
from cycle_calibration import load_model,solve_np
import lightgbm as lgb
import fcntl

ANCHOR='aligned_mid'
PARENT='cycle_aligned_mid_local'
DIM=12

def packets(part):
    rt=P/'cache'/part
    if part.startswith('mine_'):return read(P/'cache/mined','X'),read(rt,'original_row_index')
    if (rt/'X.npy').exists():return read(rt,'X'),None
    ix,x,_,_=source(part);return x,ix

def signed(x):
    # Offset by one so a real zero-length UDP payload differs from padding.
    return (x[:,1]*(x[:,2]+1)).astype('i2')

def templates(seq,truth):
    # The discovery sample has equal class sizes within a service pair.
    # Count a triplet once per flow, even if it repeats throughout a burst.
    quant=np.sign(seq)*np.maximum(1,(abs(seq)+12)//24)
    enc=quant.astype('i4')+66
    k=enc[:,:-2]*133**2+enc[:,1:-1]*133+enc[:,2:]
    n=len(seq);valid=(seq[:,:-2]!=0)&(seq[:,1:-1]!=0)&(seq[:,2:]!=0)
    h=np.unique((np.arange(n,dtype='i8')[:,None]*133**3+k)[valid])
    case=h//133**3;code=h%133**3;keys,rev=np.unique(code,return_inverse=True)
    a=np.bincount(rev,weights=truth[case],minlength=len(keys));b=np.bincount(rev,minlength=len(keys))-a
    val=np.log((a+4)/(b+4))*np.sqrt((a+b)/(a+b+90))*np.log1p(a+b)
    out=[]
    for side in (1,-1):
        for i in np.argsort(-side*val,kind='stable'):
            if a[i]+b[i]<15 or side*val[i]<=0:continue
            q=np.array([keys[i]//133**2,keys[i]//133%133,keys[i]%133],dtype='i4')-66
            if not (np.any(q>0) and np.any(q<0)):continue
            q=q*24
            if any(np.all(np.sign(z)==np.sign(q)) and np.sum(abs(z-q))<100 for z in out):continue
            out.append(q)
            if len(out)==(DIM//2 if side==1 else DIM):break
    return np.array(out,dtype='f4').reshape(-1,3)

def distances(seq,motifs,elastic):
    """Minimum cost of matching three reference packets in chronological order."""
    n=len(seq);m=len(motifs);out=np.empty((n,m),'f4')
    ind=np.arange(30,dtype='f4')
    for lo in range(0,n,1024):
        s=seq[lo:lo+1024,None,:].astype('f4');q=motifs[None,:,:];last=None
        for j in range(3):
            v=q[:,:,j,None]
            cost=np.minimum(2.5,abs(abs(s)-abs(v))/(8+.07*abs(v)))+2*(np.sign(s)!=np.sign(v))
            cost=np.where(s==0,20,cost)
            if j:
                if elastic:
                    # Each extra unaligned packet costs a fixed fraction of a size mismatch.
                    tail=np.minimum.accumulate(last-.17*ind,axis=2)+.17*ind
                else:tail=last
                cost[:,:,1:]+=tail[:,:,:-1];cost[:,:,0]+=20
            last=cost
        out[lo:lo+len(s)]=last.min(2)
    return out

def adjusted(part,parent=PARENT):
    name='motif_parent' if parent==PARENT else 'four_scores_'+parent
    with (P/'cache'/part/(name+'.lock')).open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        return _adjusted(part,parent,name)

def _adjusted(part,parent,name):
    root=P/'cache'/part;base=read(root,'score');dest=root/(name+'.npz')
    if dest.exists():
        with np.load(dest) as a:return a['top'],a['logit']
    cfg=json.loads((P/'runs'/parent/'lock.json').read_text());anchor=cfg['anchor']
    scan(part,anchor,True);t=[];p=[]
    model=load_model(P/'runs'/parent);edge=read(root,'edge_'+anchor+'_delta');wt=read(root,'edge_'+anchor+'_weight')
    cor=read(root,'graph_'+anchor+'_choice')
    for lo in range(0,len(base),8192):
        sl=slice(lo,lo+8192);v=base[sl];top=np.argsort(-v,axis=1,kind='stable')[:,:4]
        z=np.take_along_axis(v,top,1);z-=z[:,:1];pp=z+cor[sl]
        rr=np.flatnonzero(wt[sl].max(1)>0)
        if len(rr):pp[rr]=solve_np(model,cfg['mode'],cfg['choice'],top[rr],z[rr],edge[sl][rr],wt[sl][rr],pp[rr])
        t.append(top.astype('u1'));p.append(pp)
    t=np.concatenate(t);p=np.concatenate(p);np.savez(dest,top=t,logit=p);return t,p

def risks(top,z):
    rank=np.argsort(-z,axis=1,kind='stable');pair=np.take_along_axis(top,rank[:,:2],1).astype('i4');sorted_z=np.take_along_axis(z,rank,1)
    key=pair.min(1)*53+pair.max(1);return pair,key,sorted_z[:,0]-sorted_z[:,1],sorted_z[:,1]-sorted_z[:,2]

def inputs(seq,m,mode,pair,gap,third,i):
    data=[np.where(pair[:,0]==i,gap,-gap),third,(seq!=0).sum(1),(seq>0).sum(1)]
    if mode!='scores':data.append(distances(seq,m,mode=='elastic'))
    return np.column_stack(data).astype('f4')

def modify(top,z,x,cfg,models):
    pair,key,gap,third=risks(top,z);pred=pair[:,0].copy();sig=signed(x);mode=cfg['mode'];o=cfg['choice']
    if o['mix']==0:return pred
    for k,(net,m) in models.items():
        rr=np.flatnonzero((key==k)&(gap<o['cut']))
        if not len(rr):continue
        i,j=divmod(k,53);f=inputs(sig[rr],m,mode,pair[rr],gap[rr],third[rr],i)
        diff=net.predict(f,raw_score=True,num_threads=1,num_iteration=o['trees'])
        pred[rr]=np.where(f[:,0]+o['mix']*diff>0,i,j)
    return pred

def load(path):
    cfg=json.loads((path/'lock.json').read_text());nets={}
    for k,m in cfg['motifs'].items():nets[int(k)]=(lgb.Booster(model_file=str(path/(k+'.txt'))),np.array(m,'f4').reshape(-1,3))
    return cfg,nets

def prototype_data():
    from duels import gate
    part='trainplus';x,ix=packets(part);y=read(P/'cache'/part,'y');key,lead,gap=gate(part)
    path=P/'runs/motif_prototypes.json'
    if path.exists():return json.loads(path.read_text())
    # The three named pairs and other frequent disagreements are set from training alone.
    wrong=(lead!=y)&(gap<5);hist=np.bincount(key[wrong],minlength=53*53)
    chosen=list(dict.fromkeys([int(min(a,b)*53+max(a,b)) for a,b in PAIRS]+[int(k) for k in np.argsort(-hist)[:19]]))
    out={};rng=np.random.default_rng(730085)
    for k in chosen:
        i,j=divmod(k,53);mask=(key==k)&(gap<6)
        aa=np.flatnonzero(mask&(y==i));bb=np.flatnonzero(mask&(y==j));n=min(10000,len(aa),len(bb))
        if n<100:continue
        rows=np.sort(np.r_[rng.choice(aa,n,False),rng.choice(bb,n,False)])
        m=templates(signed(x[rows if ix is None else ix[rows]]),y[rows]==i)
        if len(m)>=2:out[str(k)]=m.tolist()
    dump(path,out);return out

def fit():
    proto=prototype_data();stages={}
    for part in ('spare','mine_middle','valid'):
        top,z=adjusted(part);pair,key,gap,third=risks(top,z);y=read(P/'cache'/part,'y');x,ix=packets(part)
        stages[part]=(pair,key,gap,third,y,x,ix);print('prepared motif cohort',part,len(y),flush=True)
    stored={}
    src=P/'cache/spare/cohort_ready.json';dist=json.loads(src.read_text());rate=np.array(dist['all_eligible'])/dist['support']
    # Source weighting reconstructs the natural joint mass within margin and label cells.
    for mode in ('scores','contiguous','elastic'):
        dst=P/'runs'/('motif_'+mode);dst.mkdir(exist_ok=True)
        if (dst/'lock.json').exists():continue
        pp,_,_,_,vy,_,_=stages['valid'];baseline=pp[:,0].copy()
        pred={(nt,w,c):baseline.copy() for nt in (36,90,165) for w in (0,.25,.5,.85,1.2) for c in (2,4,6)}
        used={};rng=np.random.default_rng(555210)
        for k,m in proto.items():
            i,j=divmod(int(k),53);m=np.array(m,'f4');blocks=[];truth=[];cells=[];valid=None
            for part,(pair,keys,gap,third,y,x,ix) in stages.items():
                mask=(keys==int(k))&(gap<6)
                if part!='valid':mask &= (y==i)|(y==j)
                rows=np.flatnonzero(mask)
                if part!='valid' and len(rows)>85000:rows=np.sort(rng.choice(rows,85000,replace=False))
                raw=x[rows if ix is None else ix[rows]];f=inputs(signed(raw),m,mode,pair[rows],gap[rows],third[rows],i)
                if part=='valid':valid=(rows,f);continue
                labels=y[rows]==i;blocks.append(f);truth.append(labels)
                cells.append(np.searchsorted([-3.,-1.,0.,1.,3.],f[:,0])*2+labels)
            if min(truth[0].sum(),(~truth[0]).sum())<30:continue
            ref=np.bincount(cells[0],weights=rate[np.where(truth[0],i,j)],minlength=12)
            counts=[np.bincount(c,minlength=12) for c in cells];cap=np.minimum(counts[1],counts[0]*1.5)
            share=np.stack([counts[0],cap]);share=share/np.maximum(1,share.sum(0))
            w=np.concatenate([((ref+.5)*share[q]/np.maximum(1,counts[q]))[c] for q,c in enumerate(cells)])
            xx=np.concatenate(blocks);yy=np.concatenate(truth);ds=lgb.Dataset(xx,label=yy.astype('i4'),init_score=xx[:,0].astype('f8'),weight=w/w.mean())
            net=lgb.train(dict(objective='binary',learning_rate=.045,num_leaves=19,min_data_in_leaf=55,
                max_bin=71,feature_fraction=.86,bagging_fraction=.88,bagging_freq=1,verbosity=-1,num_threads=2,
                seed=34182,force_col_wise=True),ds,num_boost_round=165)
            net.save_model(str(dst/(k+'.txt')));used[k]=m.tolist();rows,f=valid
            if not len(rows):continue
            for nt in (36,90,165):
                d=net.predict(f,raw_score=True,num_threads=1,num_iteration=nt)
                for (trees,weight,cut),out in pred.items():
                    if trees!=nt or weight==0:continue
                    eligible=abs(f[:,0])<cut;a=f[eligible,0]+weight*d[eligible]
                    out[rows[eligible]]=np.where(a>0,i,j)
        opts=[]
        for (nt,w,c),q in pred.items():
            v=measure(vy,q);opts.append(dict(trees=nt,mix=w,cut=c,acc=v['accuracy'],f1=v['macro_f1']))
        o=max(opts,key=lambda q:(q['acc'],q['f1']))
        dump(dst/'lock.json',dict(parent=PARENT,anchor=ANCHOR,mode=mode,choice=o,options=opts,motifs=used))
        print('packet motif',mode,o,flush=True)
def apply(part,mode):
    path=P/'runs'/('motif_'+mode);cfg,models=load(path)
    top,z=adjusted(part);x,ix=packets(part);out=np.empty(len(top),'u1')
    for lo in range(0,len(top),4096):
        sl=slice(lo,lo+4096);out[sl]=modify(top[sl],z[sl],x[sl if ix is None else ix[sl]],cfg,models)
    return out
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):fit()

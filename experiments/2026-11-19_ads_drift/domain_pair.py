"""Resolve calibrated rival services using a separate frozen domain-recognition embedding."""
from shared import *
from motif import PARENT,ANCHOR,adjusted,packets,risks
from cesnet_models.models import Model_30pktTCNET_256_Weights,model_30pktTCNET_256
from scipy.linalg import eigh
import lightgbm as lgb
import fcntl
import os
H=P/'domain_pair';H.mkdir(exist_ok=True)
META=Model_30pktTCNET_256_Weights.DEFAULT.value
WEIGHTS=P.parents[1]/'research/2026-09-22_plan_support/models'/META.file_name
def encoder(device='cpu'):
    net=model_30pktTCNET_256(weights=None);d=torch.load(WEIGHTS,weights_only=True,map_location='cpu');d.pop('arcface_module.W',None)
    net.load_state_dict(d);return net.eval().to(device)
@torch.inference_mode()
def embedding(net,x,device='cpu'):
    if not len(x):return np.empty((0,net.embedding_size),'f4')
    a=np.ascontiguousarray(META.transforms['ppi_transform'](x.astype('f4',copy=True)))
    return np.concatenate([net(v.to(device)).cpu().numpy() for v in torch.from_numpy(a).split(512)])
def keyset():
    path=H/'keys.json'
    if path.exists():return json.loads(path.read_text())
    root=P/'cache/spare';t,z=adjusted('spare');rank,k,gap,third=risks(t,z);y=read(root,'y')
    use=(gap<5)&(rank[:,0]!=y)&(rank[:,1]==y);n=np.bincount(k[use],minlength=2809);keys=np.argsort(-n)[:45]
    selected=[int(i) for i in keys if n[i]>=16];dump(path,selected);return selected
def proposals(part,device):
    target=H/(part+'.npz')
    with (H/(part+'.lock')).open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        if target.exists():return
        t,z=adjusted(part);rank,k,gap,third=risks(t,z);sel=np.flatnonzero(np.isin(k,keyset())&(gap<5))
        if part=='mine_middle' and len(sel)>320000:sel=np.sort(np.random.default_rng(14492).choice(sel,320000,False))
        x,ix=packets(part);net=encoder(device);arr=[]
        for lo in range(0,len(sel),3072):
            r=sel[lo:lo+3072];arr.append(embedding(net,x[r if ix is None else ix[r]],device).astype('f2'))
        np.savez(target,rows=sel,h=np.concatenate(arr),key=k[sel],first=rank[sel,0],gap=gap[sel],third=third[sel])
        print('domain-embedding cases',part,len(sel),flush=True)
def project(h,y,margin,day,mode):
    # Train each basis on two calendar halves, conditional on the original score difference.
    r=np.random.default_rng(41922);dim=h.shape[1];n=12;u=h.astype('f8')
    ctr=u.mean(0);u-=ctr;cov=(u.T@u)/len(u)
    if mode=='raw':return np.eye(dim,dtype='f4')
    if mode=='random':
        q,_=np.linalg.qr(r.standard_normal((dim,n)));return q.astype('f4')
    if mode=='variance':return np.linalg.eigh(cov)[1][:,-n:].astype('f4')
    period=day>np.median(day);bins=np.digitize(margin,[-2.,-.5,.5,2.]);means=[];drift=[]
    for b in range(5):
        cell=b==bins;d=[]
        for era in (False,True):
            pos=u[cell&(period==era)&y];neg=u[cell&(period==era)&~y]
            if min(len(pos),len(neg))>=7:
                v=pos.mean(0)-neg.mean(0);d.append((v,pos.mean(0),neg.mean(0)))
        if len(d)==2:
            a,b1=d;means.extend([a[0],b1[0]]);drift.extend([a[1]-b1[1],a[2]-b1[2]])
    if len(means)<2:return np.linalg.eigh(cov)[1][:,-n:].astype('f4')
    sb=np.array(means).T@np.array(means)/len(means);sd=np.array(drift).T@np.array(drift)/len(drift)
    reg=cov+.5*sd+np.eye(dim)*max(.00001,.15*np.trace(cov)/dim)
    _,q=eigh(sb+.015*cov,reg,subset_by_index=[dim-n,dim-1]);return (q/np.linalg.norm(q,axis=0)).astype('f4')
def vectors(margin,third,h,basis):
    return np.column_stack([margin,third,h.astype('f4')@basis]).astype('f4')
def fit():
    sources=['spare','mine_middle'];data={}
    for p in sources+['valid']:
        proposals(p,'cpu')
        with np.load(H/(p+'.npz')) as ar:data[p]=dict(ar)
    info=json.loads((P/'cache/spare/cohort_ready.json').read_text());rate=np.array(info['all_eligible'])/info['support'];natural=np.array(info['all_eligible']);natural=natural/natural.sum()
    vw=data['valid'];vy=read(P/'cache/valid','y');vt,vz=adjusted('valid');base=vt[np.arange(len(vt)),vz.argmax(1)]
    for mode in ('stable','variance','raw','random'):
        dst=P/'runs'/('domain_'+mode);dst.mkdir(exist_ok=True)
        if (dst/'lock.json').exists():continue
        preds={(n,w):base.copy() for n in (36,100,185) for w in (0.,.35,.65,1.,1.35)};models=[]
        for k in keyset():
            i,j=divmod(k,53);chunks=[];targets=[];times=[];margins=[];third=[];cells=[]
            for p in sources:
                e=data[p];rr=np.flatnonzero(e['key']==k);y=read(P/'cache'/p,'y')[e['rows'][rr]];keep=(y==i)|(y==j);rr=rr[keep];y=y[keep]
                if len(rr)>70000:ii=np.sort(np.random.default_rng(k+8241).choice(len(rr),70000,False));rr,y=rr[ii],y[ii]
                mar=np.where(e['first'][rr]==i,e['gap'][rr],-e['gap'][rr]);chunks.append(e['h'][rr].astype('f4'));targets.append(y==i);margins.append(mar)
                third.append(e['third'][rr]);times.append(read(P/'cache'/p,'day')[e['rows'][rr]]);cells.append(np.digitize(mar,[-3,-1,0,1,3])*2+(y==i))
            if min(targets[0].sum(),(~targets[0]).sum())<25:continue
            cnt=[np.bincount(v,minlength=12) for v in cells];ref=np.bincount(cells[0],weights=rate[np.where(targets[0],i,j)],minlength=12)
            shares=np.stack([cnt[0],np.minimum(cnt[1],cnt[0]*1.5)]);shares=shares/np.maximum(1,shares.sum(0))
            w=np.concatenate([((ref+.4)*shares[t]/np.maximum(1,cnt[t]))[c] for t,c in enumerate(cells)])
            h=np.concatenate(chunks);y=np.concatenate(targets);ma=np.concatenate(margins);dt=np.concatenate(times);th=np.concatenate(third)
            q=project(h,y,ma,dt,mode);np.save(dst/f'{k}.npy',q);f=vectors(ma,th,h,q)
            model=lgb.train(dict(objective='binary',learning_rate=.045,num_leaves=21,min_data_in_leaf=max(22,min(95,len(y)//115)),max_bin=71,
                bagging_fraction=.85,bagging_freq=1,feature_fraction=.8,num_threads=2,force_col_wise=True,verbosity=-1,seed=54128),
                lgb.Dataset(f,label=y.astype('i4'),init_score=ma.astype('f8'),weight=w/w.mean()),num_boost_round=185)
            model.save_model(str(dst/f'{k}.txt'));models.append(k);vv=np.flatnonzero(vw['key']==k)
            if len(vv):
                r=vw['rows'][vv];m=np.where(vw['first'][vv]==i,vw['gap'][vv],-vw['gap'][vv]);ff=vectors(m,vw['third'][vv],vw['h'][vv],q)
                for nt in (36,100,185):
                    pred=model.predict(ff,num_iteration=nt,raw_score=True,num_threads=1)
                    for weight in (.35,.65,1.,1.35):preds[(nt,weight)][r]=np.where(m+weight*pred>0,i,j)
        opts=[]
        for (nt,w),p in preds.items():
            v=measure(vy,p);opts.append(dict(trees=nt,mix=w,acc=v['accuracy'],f1=v['macro_f1']))
        opt=max(opts,key=lambda a:(a['acc'],a['f1']));dump(dst/'lock.json',dict(parent=PARENT,anchor=ANCHOR,models=models,mode=mode,choice=opt,features=12 if mode!='raw' else 256,options=opts))
        print('conditional domain basis',mode,opt,flush=True)
def load(dst):
    cfg=json.loads((dst/'lock.json').read_text());models={}
    for k in cfg['models']:models[k]=(lgb.Booster(model_file=str(dst/f'{k}.txt')),np.load(dst/f'{k}.npy'))
    return cfg,models,encoder()
def decide(k,first,gap,third,h,models,opt):
    result=first.copy()
    for key in np.unique(k):
        if key not in models:continue
        r=np.flatnonzero(k==key);i,j=divmod(int(key),53);m=np.where(first[r]==i,gap[r],-gap[r]);net,q=models[key]
        v=net.predict(vectors(m,third[r],h[r],q),num_iteration=opt['trees'],raw_score=True,num_threads=1)
        result[r]=np.where(m+opt['mix']*v>0,i,j)
    return result
def direct(raw,top,z,cfg,models,net):
    pr,k,gap,third=risks(top,z);out=pr[:,0].copy();rr=np.flatnonzero(np.isin(k,cfg['models'])&(gap<5))
    if len(rr):out[rr]=decide(k[rr],out[rr],gap[rr],third[rr],embedding(net,raw[rr]).astype('f2'),models,cfg['choice'])
    return out
def apply(part,mode):
    cfg,models,net=load(P/'runs'/('domain_'+mode));proposals(part,'cpu');top,z=adjusted(part);out=top[np.arange(len(top)),z.argmax(1)]
    with np.load(H/(part+'.npz')) as e:out[e['rows']]=decide(e['key'],e['first'],e['gap'],e['third'],e['h'],models,cfg['choice'])
    return out
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        if sys.argv[1]=='fit':fit()
        else:
            for p in sys.argv[2:]:proposals(p,sys.argv[1])

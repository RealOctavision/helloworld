"""Re-fit the stronger historical teacher with exactly 500 observed prior-month labels."""
from time_trials import *
from scipy.special import softmax

D=P/'strong500';D.mkdir(exist_ok=True)
def acquire(pool,method,seed):
    rng=np.random.default_rng(seed);n=len(pool['y'])
    if method=='natural':return np.sort(rng.choice(n,500,replace=False))
    p=pool['z'].argmax(1);rows=[]
    for c in rng.permutation(53):
        group=np.flatnonzero(p==c);rows+=rng.choice(group,min(7,len(group)),replace=False).tolist()
    left=np.setdiff1d(np.arange(n),rows);rows+=rng.choice(left,500-len(rows),replace=False).tolist()
    return np.sort(rows)

def fit_special(base,recent,archive,method,seed):
    r=len(recent['y']);s=ft.support_set(recent,archive,True);x,m,b=ft.fixed_inputs(base,s)
    net=copy.deepcopy(base).eval();net.requires_grad_(False)
    for part in (net.base.backbone.cnn_ppi[-1],net.base.head,net.residual):part.requires_grad_(True)
    param=[p for p in net.parameters() if p.requires_grad];optimizer=torch.optim.AdamW(param,lr=.0002,weight_decay=.01)
    y=torch.from_numpy(s['y']);old=torch.from_numpy(s['z']);gen=torch.Generator().manual_seed(97001);rng=np.random.default_rng(seed+235)
    h=s['h'].astype('f4');h/=np.maximum(1.e-6,np.linalg.norm(h,axis=1,keepdims=True))
    # Historical positive partners share a true service; similarity uses packet
    # embedding and observable competing services only. This is training-only.
    partner=np.empty(r,'i4');rel=np.zeros(r,'f4');random=np.empty(r,'i4');found=np.zeros(r,bool)
    for c in range(53):
        q=np.flatnonzero(recent['y']==c);a=r+np.flatnonzero(archive['y']==c)
        if not len(q):continue
        if not len(a):
            partner[q]=rng.integers(r,len(s['y']),len(q));random[q]=partner[q];continue
        sim=h[q]@h[a].T
        rz=s['z'][q].copy();az=s['z'][a].copy();rz[:,c]=-1.e7;az[:,c]=-1.e7
        rivals=rz.argmax(1)[:,None]==az.argmax(1)[None,:];distance=sim if method=='geometry_only' else sim+.11*rivals
        nearest=distance.argmax(1);partner[q]=a[nearest];random[q]=rng.choice(a,len(q),replace=True)
        rel[q]=((sim[np.arange(len(q)),nearest]-.25)/.65).clip(0,1);found[q]=True
    rec=np.bincount(recent['y'],minlength=53);arc=np.bincount(archive['y'],minlength=53)
    # All active arms use the identical sample-prior estimate; balance changes
    # the update's actual sampling distribution and must change its offset.
    freq=(.5*(rec+.15)/(rec.sum()+53*.15)+.5*(arc+.15)/(arc.sum()+53*.15))
    adjust=torch.tensor(np.log(freq/prior),dtype=torch.float32)
    for _ in range(96):
        i=torch.randint(0,r,(64,),generator=gen)
        j=torch.randint(r,len(y),(64,),generator=gen)
        if method in ('matched','random_partner','paired_without_loss','geometry_only'):
            take=i[:24].numpy();kk=np.where(found[take],(random if method=='random_partner' else partner)[take],j[:24].numpy())
            j[:24]=torch.from_numpy(kk.astype('i8'))
        ix=torch.cat([i,j]);z=b[ix]+.75*ft.neural(net,net.base.features(x[ix]),m[ix]);loss=F.cross_entropy(z+adjust,y[ix])
        if method in ('matched','random_partner','geometry_only'):
            good=torch.from_numpy(found[i[:24].numpy()]);agreement=torch.from_numpy(rel[i[:24].numpy()])
            # Match distributions over the two labels that currently compete
            # with the true service, with a lower weight for dissimilar pairs.
            rlog=z[:24];alog=z[64:88];lab=y[i[:24]];score=old[i[:24]].clone();score.scatter_(1,lab[:,None],-1.e5)
            rivals=score.topk(2,1).indices
            rz=(rlog.gather(1,rivals)-rlog.gather(1,lab[:,None])).clip(-8,8)
            az=(alog.gather(1,rivals)-alog.gather(1,lab[:,None])).clip(-8,8)
            err=F.smooth_l1_loss(rz,az,reduction='none').mean(1)
            loss+=.10*(err*agreement*good).sum()/(agreement*good).sum().clamp_min(1)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(param,5);optimizer.step()
    return net

def stage(mo,policy,seed):
    fn=D/f'{mo}_{policy}_{seed}.npz'
    if not fn.exists():
        base=ft.network(seed);data=load(mo,'test' if mo==202503 else 'fresh',seed);qq=ft.fixed_inputs(base,data)
        pool=load(mo-1,'natural',seed);numeric_seed=9511+SEEDS.index(seed)
        src=acquire(pool,policy,numeric_seed+mo);recent={k:v[src] for k,v in pool.items()}
        archive=load(202412,'quota',seed);combined=ft.support_set(recent,archive,True)
        fx=ft.fixed_inputs(base,combined);pred={'frozen':data['z'],'plain':logits(update(base,combined,fx,'plain',len(src)),qq)}
        for name in ('balanced','random_partner','matched'):
            pred[name]=logits(fit_special(base,recent,archive,name,numeric_seed),qq)
        # Form a matched ensemble to distinguish different initial outputs and
        # a mere average of stochastic parameter updates.
        pred['mean']=.5*(pred['plain']+pred['balanced']);pred['matched_mean']=.5*(pred['plain']+pred['matched'])
        np.savez(fn,**pred,y=data['y'],w=data['w'],selection=src)
    return dict(np.load(fn))

def run():
    npolicy=['natural','predicted_quota'];modes=['frozen','plain','balanced','random_partner','matched','mean','matched_mean']
    locks={}
    for policy in npolicy:
        d=stage(202503,policy,SEEDS[0]);out={}
        for k in modes:
            opts=[]
            for tilt in (0,.3,.6):
                for mix in (.7,1.,1.25):
                    p=(d['frozen']+mix*(d[k]-d['frozen'])-tilt*np.log(prior)).argmax(1);met=score(d['y'],p,d['w'])
                    opts.append(dict(tilt=tilt,mix=mix,acc=met['accuracy'],f1=met['f1']))
            out[k]=max(opts,key=lambda q:q['f1'])
        locks[policy]=out
    (D/'lock.json').write_text(json.dumps(locks,indent=2))
    result={}
    for policy in npolicy:
        result[policy]={}
        for mo in (202504,202505):
            dates=np.load(CACHE/f'{mo}_fresh_days.npy');n=int(dates.max()+1);draw=np.random.default_rng(4119+mo).multinomial(n,np.full(n,1/n),size=1000)
            values={k:[] for k in modes};samples={k:[] for k in modes}
            for seed in SEEDS:
                d=stage(mo,policy,seed)
                for k,opt in locks[policy].items():
                    raw=d['frozen']+opt['mix']*(d[k]-d['frozen'])-opt['tilt']*np.log(prior)
                    pred=raw.argmax(1);met=score(d['y'],pred,d['w']);values[k].append([met['accuracy'],met['f1']])
                    daily=day_counts(d,pred,dates);samples[k].append((200*(draw@daily[:,:,0])/np.maximum(1,draw@daily[:,:,1])).mean(1))
            result[policy][mo]={k:dict(acc=float(np.mean(values[k],0)[0]),f1=float(np.mean(values[k],0)[1]),seeds=values[k],
                vs_plain_day95=np.quantile(np.mean(samples[k],0)-np.mean(samples['plain'],0),[.025,.975]).tolist()) for k in modes}
            (D/'results.json').write_text(json.dumps(result,indent=2));print('strong prior500',policy,mo,[(k,round(q['f1'],2)) for k,q in result[policy][mo].items()],flush=True)
if __name__=='__main__':
    ft.setup(2)
    with threadpool_limits(limits=2):run()

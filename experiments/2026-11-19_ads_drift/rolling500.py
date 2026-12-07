"""A fixed 500-label prior-month adaptation budget on strictly forward, withheld groups."""
from chron_model import Compact,OUT,HIST,DEV,FUTURE,matrices
from chron_data import month
from sequence import tokenize
from flights import geometry,ledger,headers
from shared import *
from scipy.special import softmax
from torch.nn import functional as F
from torch import nn
import csv

LOC=P/'rolling500';LOC.mkdir(exist_ok=True)
SEEDS=[9547,11267,28919]
PERIODS=['202412','202501',*FUTURE]

@torch.inference_mode()
def encoded(net,t,f):
    a,c=net.encode(t.long(),f);h=net.fuse(torch.cat([a,c],1));z=net.out(h)
    return F.normalize(h,dim=1).numpy(),z.numpy()

def collect(name):
    ck=torch.load(OUT/(name+'.pt'),weights_only=True)
    net=Compact(len(ck['avg']));net.load_state_dict(ck['state']);net.eval()
    avg,std=ck['avg'].numpy(),ck['std'].numpy()
    for mo in PERIODS:
        for role in ['query','pool']:
            dest=LOC/f'{name}_{mo}_{role}.npz'
            if dest.exists():continue
            if role=='query':
                d,_,_=matrices([mo],avg,std);sample=np.arange(len(d['y']))
                day=read(OUT/mo,'day');key=read(OUT/mo,'key')
                chunks=[encoded(net,t,f) for t,f in zip(d['tok'].split(768),d['f'].split(768))]
                y=d['y'].numpy()
            else:
                d=month(mo,'train',True);rng=np.random.default_rng(91256+int(mo))
                sample=np.sort(rng.choice(len(d['y']),min(12000,len(d['y'])),replace=False))
                chunks=[];day=d['day'][sample];key=d['key'][sample];y=d['y'][sample]
                for lo in range(0,len(sample),768):
                    ix=sample[lo:lo+768];x,s,e=d['x'][ix],d['s'][ix],d['e'][ix]
                    f=np.column_stack([geometry(x,s,e),ledger(x,s),headers(d['q'][ix],d['ev'][ix])])
                    ff=np.clip((f-avg)/std,-8,8)
                    chunks.append(encoded(net,torch.from_numpy(tokenize(x)),torch.from_numpy(ff)))
            h,z=[np.concatenate(a) for a in zip(*chunks)]
            # Preserve the same earlier December/January calibration for all arms.
            z-=ck['choice']['tilt']*ck['lp'].numpy()
            np.savez(dest,h=h.astype('f2'),z=z.astype('f2'),y=y,day=day,key=key)
    dump(LOC/(name+'_ready.json'),{'periods':PERIODS,'budget':500})

def select(pool,regime,seed):
    rng=np.random.default_rng(seed);n=len(pool['y'])
    if regime=='natural':return np.sort(rng.choice(n,500,replace=False))
    # Assign near-equal coverage by the frozen prediction, never by hidden labels.
    pred=pool['z'].argmax(1);chosen=[]
    for c in rng.permutation(53):
        ids=np.flatnonzero(pred==c);chosen.extend(rng.choice(ids,min(8,len(ids)),replace=False).tolist())
    rest=np.setdiff1d(np.arange(n),chosen);chosen.extend(rng.choice(rest,500-len(chosen),replace=False))
    return np.sort(chosen)

def estimates(pool,query,rows):
    h=pool['h'][rows].astype('f4');z=pool['z'][rows].astype('f4');y=pool['y'][rows].astype('i8')
    H=query['h'].astype('f4');base=query['z'].astype('f4');prior=softmax(z,axis=1)
    yy=np.eye(53,dtype='f4')[y];residual=yy-prior
    # Intercept fit and linear-head fine tuning are budget-matched controls.
    torch.manual_seed(33419)
    def head(linear):
        dim=h.shape[1] if linear else 1
        head=nn.Linear(dim,53);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        src=torch.from_numpy(h if linear else np.zeros((len(y),1),'f4'))
        dest=torch.from_numpy(H if linear else np.zeros((len(H),1),'f4'))
        opt=torch.optim.AdamW(head.parameters(),lr=.025,weight_decay=.1)
        for step in range(85):
            out=head(src);loss=F.cross_entropy(torch.from_numpy(z)+out,torch.from_numpy(y))+.03*out.square().mean()
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():return head(dest).numpy()
    outputs={'bias':head(False),'linear':head(True)}
    components={k:[] for k in ['shape','conditioned','conditioned_shuffle']}
    sbase=z.argmax(1);permutation=np.random.default_rng(1728).permutation(len(y))
    for lo in range(0,len(base),2048):
        sl=slice(lo,lo+2048);cos=np.clip(H[sl]@h.T,-1,1);bz=base[sl]
        qprob=softmax(bz,1)
        # Normalize over support neighbours, keeping an explicit no-change
        # pseudo-count. Restrict evidence to the same competing applications.
        sim=np.exp((cos-1)*18).astype('f4')
        top=np.argsort(-bz,axis=1,kind='stable')[:,:3]
        compatible=np.any(top[:,:,None]==sbase[None,None,:],axis=1)
        for name,kernel,delta in [('shape',sim,residual),('conditioned',sim*compatible,residual),
                                  ('conditioned_shuffle',sim*compatible,residual[permutation])]:
            numer=kernel@delta;denom=kernel.sum(1,keepdims=True)
            # A pseudocount of four priors stops single mistakes from giving
            # an unsupported service an unlimited change in its log odds.
            adjusted=np.clip(qprob+numer/(denom+4),.00025,1)
            components[name].append(np.clip(np.log(adjusted)-np.log(np.maximum(.00025,qprob)),-4,4))
    outputs.update({k:np.concatenate(v) for k,v in components.items()})
    return base,outputs

def run(name):
    collect(name)
    for regime in ['natural','predicted_quota']:
        lock={};report={};allpred={}
        for j in range(1,len(PERIODS)):
            mo=PERIODS[j];prev=PERIODS[j-1]
            with np.load(LOC/f'{name}_{prev}_pool.npz') as pp,np.load(LOC/f'{name}_{mo}_query.npz') as qq:
                pool,query=dict(pp),dict(qq)
            assert not np.intersect1d(pool['key'],query['key']).size
            y=query['y'];metrics={};byseed={}
            for seed in SEEDS:
                rows=select(pool,regime,seed+int(prev));base,methods=estimates(pool,query,rows)
                for method,delta in {'frozen':np.zeros((1,53),'f4'),**methods}.items():
                    variants=([.25,.5,1,1.5,2.] if j==1 else [lock[method]['w']]) if method!='frozen' else [0.]
                    for w in variants:
                        pred=(base+w*delta).argmax(1);m=measure(y,pred)
                        metrics.setdefault((method,w),[]).append([m['accuracy'],m['macro_f1']])
                        byseed.setdefault((method,w),[]).append(pred.astype('u1'))
            if j==1:
                for (method,w),vals in metrics.items():
                    f=float(np.mean(vals,axis=0)[1])
                    if method not in lock or f>lock[method]['f1']:lock[method]=dict(w=w,f1=f)
                dump(LOC/f'{name}_{regime}_lock.json',lock)
            report[mo]={}
            for method,cfg in lock.items():
                vals=metrics[method,cfg['w']];report[mo][method]=dict(accuracy=np.mean(vals,0)[0],f1=np.mean(vals,0)[1],seeds=vals)
                allpred[method]=np.stack(byseed[method,cfg['w']])
            np.savez(LOC/f'{name}_{regime}_{mo}_pred.npz',**allpred,day=query['day'],y=y)
        dump(LOC/f'{name}_{regime}.json',dict(budget=500,dev='202501',method_lock=lock,monthly=report))
        print(name,regime,{m:round(v['conditioned']['f1'],4) for m,v in report.items()},flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for entry in sys.argv[1:]:run(entry)

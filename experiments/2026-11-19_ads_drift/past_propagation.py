"""Move 500 verified corrections through the preceding month's unlabeled packet graph.

Every edge is built from frozen embeddings and predictions. Future test rows
participate only in inference after the previous-month update has finished.
"""
from active_time import choose_labels
from rolling500 import LOC,PERIODS,SEEDS
from chron_model import FUTURE
from shared import *
from scipy.sparse import csr_matrix
from scipy.special import softmax
from torch import nn
from torch.nn import functional as F

D=P/'past_propagation';D.mkdir(exist_ok=True)

def edges(h,z,constrained):
    try:import faiss
    except ImportError:
        sys.path.insert(0,'/private/tmp/quic53_neighbour_lib');import faiss
    faiss.omp_set_num_threads(2);h=np.ascontiguousarray(h,'f4')
    h/=np.maximum(1.e-6,np.linalg.norm(h,axis=1,keepdims=True));index=faiss.IndexFlatIP(h.shape[1]);index.add(h)
    dist,ids=index.search(h,26);same=ids==np.arange(len(h))[:,None]
    weight=np.exp(np.clip((dist-1)*23,-18,0));weight[same]=0
    if constrained:
        top=np.argsort(-z,kind='stable')[:,:3];primary=top[:,0]
        mutual=(top[:,None,:]==primary[ids][:,:,None]).any(2)&(top[ids]==primary[:,None,None]).any(2)
        weight*=np.where(mutual,1.,.08)
    rows=np.repeat(np.arange(len(h)),ids.shape[1]);W=csr_matrix((weight.ravel(),(rows,ids.ravel())),(len(h),len(h)))
    # Keep reciprocal links, and retain a small directed backoff for rare flows.
    W=.75*W.minimum(W.T)+.25*W;sums=np.maximum(1.e-12,np.asarray(W.sum(1)).ravel())
    return W.multiply((1/sums)[:,None]).tocsr()

def spread(W,z,ids,truth):
    n=len(z);prior=softmax(z/1.3,1).astype('f4');obs=np.zeros_like(prior);obs[ids]=np.eye(53,dtype='f4')[truth]-prior[ids]
    mass=np.zeros(n,'f4');mass[ids]=1;change=obs.copy();seen=mass.copy()
    for _ in range(13):
        change=.88*(W@change);seen=.88*(W@seen)
        change[ids]=obs[ids];seen[ids]=1.
    q=np.maximum(1.e-7,prior+change/(seen[:,None]+.14));q/=q.sum(1,keepdims=True)
    # A diffuse or weakly reached sample contributes less to the fit. Verified
    # samples have their own supervised term and never count as pseudo-labels.
    weight=(seen/(seen+.22))*np.sqrt(q.max(1));weight[ids]=0
    return q,weight

def adapt(x,z,ids,yy,q,w,mode,seed,X,Z):
    torch.manual_seed(7135);g=torch.Generator().manual_seed(seed)
    F0=torch.from_numpy(x.astype('f4'));B=torch.from_numpy(z.astype('f4'));Q=torch.from_numpy(q.astype('f4'));W=torch.from_numpy(w.astype('f4'))
    valid=torch.from_numpy(ids.astype('i8'));target=torch.from_numpy(yy.astype('i8'))
    # Residual coefficients start at exactly zero and the pretrained encoder
    # stays frozen. All arms use the same head, optimizer and labelled batches.
    head=nn.Linear(x.shape[1],53);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    optim=torch.optim.AdamW(head.parameters(),lr=.023,weight_decay=.08)
    gen_u=torch.Generator().manual_seed(seed+497);remain=np.flatnonzero(~np.isin(np.arange(len(x)),ids));remain=torch.from_numpy(remain)
    for _ in range(145):
        ii=torch.randint(len(ids),(160,),generator=g);at=valid[ii];d=head(F0[at]);raw=B[at]+d
        loss=F.cross_entropy(raw,target[ii])+.018*d.square().mean()
        if mode!='supervised':
            jj=remain[torch.randint(len(remain),(384,),generator=gen_u)];cor=head(F0[jj]);pp=B[jj]+cor
            err=-(Q[jj]*(pp/1.3).log_softmax(1)).sum(1)
            loss=loss+.85*1.3*1.3*(W[jj]*err).sum()/W[jj].sum().clamp_min(1)+.012*cor.square().mean()
        optim.zero_grad();loss.backward();optim.step()
    with torch.inference_mode():return np.concatenate([a.numpy() for a in head(torch.from_numpy(X.astype('f4'))).split(8192)])

def run(name):
    locks={};record={};methods=['supervised','pseudo','diffuse','conditional']
    for j in range(1,len(PERIODS)):
        mo=PERIODS[j];prev=PERIODS[j-1];pool=dict(np.load(LOC/f'{name}_{prev}_pool.npz'));query=dict(np.load(LOC/f'{name}_{mo}_query.npz'))
        x=pool['h'].astype('f4');z=pool['z'].astype('f4');X=query['h'].astype('f4');Z=query['z'].astype('f4');y=query['y']
        graphs={mode:edges(x.copy(),z,mode=='conditional') for mode in ('diffuse','conditional')}
        rows_out={};predout={}
        for acq in ('natural','predicted_quota','uncertain'):
            for seed in SEEDS:
                sel=choose_labels(pool,acq,seed+int(prev));assert len(sel)==len(np.unique(sel))==500
                labels=pool['y'][sel];v=softmax(z/1.3,1);w=v.max(1)**2
                for method in methods:
                    key=acq+'_'+method
                    q,wt=spread(graphs[method],z,sel,labels) if method in graphs else (v,w)
                    delta=adapt(x,z,sel,labels,q,wt,method,seed,X,Z)
                    for mix in ([.5,.9,1.3,1.8] if j==1 else [locks[key]]):
                        pred=(Z+mix*delta).argmax(1).astype('u1');m=measure(y,pred)
                        rows_out.setdefault((key,mix),[]).append([m['accuracy'],m['macro_f1']])
                        predout.setdefault((key,mix),[]).append(pred)
        if j==1:
            for key,_ in rows_out:
                locks[key]=max([w for k,w in rows_out if k==key],key=lambda w:np.mean(rows_out[key,w],0)[1])
            dump(D/(name+'_lock.json'),locks)
        entry={k:dict(acc=np.mean(rows_out[k,w],axis=0)[0],f1=np.mean(rows_out[k,w],axis=0)[1],seeds=rows_out[k,w]) for k,w in locks.items()}
        np.savez(D/f'{name}_{mo}.npz',y=y,day=query['day'],**{k:np.stack(predout[k,w]) for k,w in locks.items()})
        record[mo]=entry;dump(D/(name+'.json'),record)
        print('past propagation',name,mo,max(entry,key=lambda k:entry[k]['f1']),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for name in sys.argv[1:]:run(name)

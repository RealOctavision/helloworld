"""Sequential raw-feature access for multi-million-row comparisons and distillation."""
from shared import *
from exchange import design
from crossfit import EDGES,extra,solve
import lightgbm as lgb
import hashlib
import fcntl

def scan(part,name,raw_edges=False):
    mutex=P/'cache'/part/('graph_'+name+'.lock')
    with mutex.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        _scan(part,name,raw_edges)

def _scan(part,name,raw_edges=False):
    root=P/'cache'/part;dst=P/'runs'/('fold_'+name);lock=dst/'lock.json';cfg=json.loads(lock.read_text())
    marker=root/('graph_'+name+'_ready.json');sha=hashlib.sha256(lock.read_bytes()).hexdigest()
    edge_flag=root/('graph_'+name+'_edges.json')
    already=marker.exists() and json.loads(marker.read_text()).get('lock')==sha
    if already:
        if not raw_edges or (edge_flag.exists() and json.loads(edge_flag.read_text()).get('lock')==sha):return
    info={r['key']:r['minor']/(r['minor']+120) for r in cfg['models']};nets={}
    kinds=cfg.get('feature_kind',name);inp=[read(root,k) for k in ('score','z','v')];n=len(inp[0])
    opts={} if already else {t:cfg[t] for t in ['choice','balanced']};stores={}
    for lo in range(0,n,24576):
        stop=min(n,lo+24576);sl=slice(lo,stop);batch=[np.asarray(a[sl],'f4') for a in inp];bb=batch[0]
        ids=np.argsort(-bb,axis=1,kind='stable')[:,:4];zz=np.take_along_axis(bb,ids,1);zz-=zz[:,:1]
        rows=np.flatnonzero(zz[:,1]>-8);z=zz[rows];t=ids[rows];length=len(rows)
        if length:
            f=design(part,lo+rows,kinds);batches=[a[rows] for a in batch]
            meta=[(v,v.max(1),np.log(np.exp(v-v.max(1,keepdims=True)).sum(1))) for v in batches]
            arrays=[[] for _ in range(4)]
            for edge,(a,b) in enumerate(EDGES):
                ii=np.flatnonzero(z[:,b]>-11);left,right=t[ii,a],t[ii,b]
                for out,value in zip(arrays,[np.minimum(left,right)*53+np.maximum(left,right),ii,np.full(len(ii),edge),np.where(left<right,1,-1)]):out.append(value)
            keys,loc,col,orientation=[np.concatenate(a) for a in arrays];order=np.argsort(keys,kind='stable')
            uniq,at=np.unique(keys[order],return_index=True);fin=np.append(at[1:],len(order))
            delta=np.zeros((length,6),'f4');weight=np.zeros_like(delta)
            for k,start,end in zip(uniq,at,fin):
                if k not in info:continue
                if k not in nets:nets[k]=lgb.Booster(model_file=str(dst/f'{k}.txt'))
                a=order[start:end];idx=loc[a];e=col[a];d=orientation[a];i,j=divmod(int(k),53);cols=[]
                for v,m,h in meta:cols.extend([v[idx,i]-v[idx,j],v[idx,i]-m[idx],v[idx,j]-m[idx],h[idx]])
                ff=np.column_stack([*cols,f[idx],extra(z,idx,e,d)]).astype('f4')
                delta[idx,e]=d*nets[k].predict(ff,raw_score=True,num_threads=1);weight[idx,e]=info[k]
            pieces=(rows,t,z,delta,weight)
        if raw_edges:
            for suffix,values in [('delta',delta if length else None),('weight',weight if length else None)]:
                full=np.zeros((len(zz),6),'f4')
                if length:full[rows]=values
                save_block(stores,root,'edge_'+name+'_'+suffix,lo,full,n)
        for criterion,opt in opts.items():
            correction=np.zeros_like(zz)
            if length:correction[rows]=opt['w']*solve(pieces,opt['rule'],opt['reg'])
            save_block(stores,root,'graph_'+name+'_'+criterion,lo,correction,n)
        if lo%(24576*16)==0:print(part,name,lo,n,flush=True)
    for v in stores.values():v.flush()
    if not already:dump(marker,dict(rows=n,lock=sha,storage='float32 top-four corrections'))
    if raw_edges:dump(edge_flag,dict(rows=n,lock=sha))

def prediction(part,spec):
    name,_,mode=spec.partition('-');scan(part,name);root=P/'cache'/part;b=read(root,'score')
    correction=read(root,'graph_'+name+('_balanced' if mode=='balanced' else '_choice'))
    p=np.empty(len(b),'u1')
    for lo in range(0,len(b),8192):
        sl=slice(lo,lo+8192);q=b[sl];ids=np.argsort(-q,kind='stable')[:,:4]
        rel=np.take_along_axis(q,ids,1);rel-=rel[:,:1]
        p[sl]=ids[np.arange(len(q)),(rel+correction[sl]).argmax(1)]
    return p

if __name__=='__main__':
    with threadpool_limits(limits=2):
        for name in sys.argv[2:]:
            if name!='--edges':scan(sys.argv[1],name,'--edges' in sys.argv)

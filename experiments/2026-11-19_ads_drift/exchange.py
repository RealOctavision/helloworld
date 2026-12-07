"""Packet ordering relative to client and server exchanges, and a reusable feature cache."""
from shared import *
from sequence import source
from flights import geometry,ledger,headers

def aligned(x):
    size=x[:,2].astype('f4');d=x[:,1];clock=np.cumsum(x[:,0].astype('f4'),axis=1)
    columns=[]
    for threshold in [0,95,383]:
        for sign in (1,-1):
            keep=(d==sign)&(size>threshold)
            order=np.argsort(~keep,axis=1,kind='stable')
            size_order=np.take_along_axis(size,order,axis=1)
            time_order=np.take_along_axis(clock,order,axis=1)
            reverse_count=np.cumsum((d==-sign)&(size>threshold),axis=1)
            seen_other=np.take_along_axis(reverse_count,order,axis=1)
            n=keep.sum(1)
            k=np.arange(8);last=np.maximum(0,n[:,None]-np.arange(1,5))
            indices=np.column_stack([np.broadcast_to(k,(len(x),8)),last])
            valid=np.column_stack([k<n[:,None],np.arange(4)<n[:,None]])
            sz=np.take_along_axis(size_order,indices,axis=1)
            opp=np.take_along_axis(seen_other,indices,axis=1)
            tm=np.take_along_axis(time_order,indices,axis=1)
            step=tm-np.take_along_axis(time_order,np.maximum(0,indices-1),axis=1)
            cap=np.max(size*keep,axis=1,keepdims=True)
            columns.extend([np.where(valid,sz,-1),np.where(valid,cap-sz,-1),
                np.where(valid,opp,-1),np.where(valid,np.log1p(np.maximum(0,step)),-1)])
    return np.column_stack(columns).astype('f4')

def build(part):
    path=P/'cache'/part;dst=path/'exchange.npy'
    if (path/'exchange_ready.json').exists():return
    ix,x,s,e=source(part);stores={}
    for lo in range(0,len(ix),4096):
        i=ix[lo:lo+4096];xx=x[i];ss=s[i];ee=e[lo:lo+len(i)] if part=='confirm' else e[i]
        f=np.column_stack([geometry(xx,ss,ee),ledger(xx,ss),aligned(xx,)])
        # Raw byte counts up to 1500 are represented exactly by float16.
        # Store log-valued features and bounded ratios in the same compact cache.
        save_block(stores,path,'exchange',lo,np.clip(f,-65000,65000).astype('f2'),len(ix))
    for f in stores.values():f.flush()
    dump(path/'exchange_ready.json',dict(rows=len(ix),columns=f.shape[1]))

def design(part,rows,mode):
    path=P/'cache'/part
    f=read(path,'exchange')[rows].astype('f4')
    if mode=='basic':return f[:,:35]
    if mode=='geometry':return f[:,:-288]
    cols=[f]
    if mode in ('header','tls','masstls'):
        cols.append(headers(read(path,'header')[rows],read(path,'events')[rows]))
    if mode in ('tls','masstls'):cols.append(read(path,'tls_type')[rows].astype('f4'))
    if mode in ('mass','masstls'):cols.append(read(path,'byte_path')[rows].astype('f4'))
    return np.column_stack(cols) if len(cols)>1 else f

if __name__=='__main__':
    for part in sys.argv[1:]:build(part)

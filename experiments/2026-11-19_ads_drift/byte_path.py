"""Opposite-direction bytes observed at fixed points on a bidirectional byte path."""
from shared import *
from sequence import source
import fcntl

def path(x):
    d=x[:,1];size=x[:,2].astype('f4');u=np.cumsum(np.where(d==1,size,0),1)
    v=np.cumsum(np.where(d==-1,size,0),1);a=[];ix=np.arange(len(x))[:,None]
    for own,opp in ((u,v),(v,u)):
        own_total=own[:,-1:];opp_total=opp[:,-1:];a.extend([np.log1p(own_total),np.log1p(opp_total)])
        absolute=np.broadcast_to(np.array([64,128,256,384,512,768,1024,1280,1536,2048,3072,4096,6144,8192,12288,16384]),(len(x),16))
        relative=np.maximum(1,np.ceil(own_total*np.array([.05,.125,.25,.375,.5,.625,.75,.875,.95,1.])))
        for thresholds in (absolute,relative):
            # A crossing inside adjacent same-direction packets always observes
            # the same opposite volume, regardless of fragmentation among them.
            reached=own[:,:,None]>=thresholds[:,None,:];valid=reached.any(1)
            at=reached.argmax(1);other=opp[ix,at]
            a.extend([np.where(valid,np.log1p(other),-1),np.where(valid,other/np.maximum(1,opp_total),-1),
                np.where(valid,np.log((other+32)/(thresholds+32)),-12)])
    return np.column_stack(a).astype('f4')

def build(part):
    dst=P/'cache'/part;flag=dst/'byte_path_ready.json'
    with (dst/'byte_path.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if flag.exists():return
        if part.startswith('mine_'):
            ix=read(dst,'original_row_index');x=read(P/'cache/mined','X')
        elif (dst/'X.npy').exists() and part not in ['confirm']:x=read(dst,'X');ix=np.arange(len(x))
        else:ix,x,_,_=source(part)
        out={}
        for lo in range(0,len(ix),4096):
            a=path(x[ix[lo:lo+4096]]);save_block(out,dst,'byte_path',lo,a.astype('f2'),len(ix))
        out['byte_path'].flush();dump(flag,dict(rows=len(ix),columns=a.shape[1]))

def stress():
    # Preserve total visible bytes, direction, and packet order while choosing
    # an arbitrary split point. Start with at most fifteen packets to avoid
    # running past the deployment model's 30-packet observation window.
    rng=np.random.default_rng(74390);n=4096;a=np.zeros((n,3,30),'f4');b=a.copy()
    for i in range(n):
        length=rng.integers(3,16);di=rng.choice([-1,1],size=length);s=rng.integers(2,1501,size=length);cut=np.array([rng.integers(1,k) for k in s])
        a[i,1,:length]=di;a[i,2,:length]=s
        b[i,1,:2*length]=np.repeat(di,2);b[i,2,:2*length]=np.column_stack([cut,s-cut]).ravel()
    f=path(a);g=path(b);delta=float(abs(f-g).max());assert delta==0,delta
    from exchange import aligned
    before,after=aligned(a),aligned(b)
    dump(P/'runs/segmentation_stress.json',dict(generated_pairs=n,byte_path_max_difference=delta,ordinary_packet_order_changed=int((before!=after).any(1).sum()),max_packets_before=15,max_packets_after=30))

if __name__=='__main__':
    stress()
    for part in sys.argv[1:]:build(part)

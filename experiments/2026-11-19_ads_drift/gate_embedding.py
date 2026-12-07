"""Attach a separately pretrained 30-packet domain embedding to close service decisions."""
from domain_pair import encoder,embedding
from shared import P,read,dump,setup,threadpool_limits,np,sys
from sequence import source
import fcntl
def rows(part):
    z=read(P/'cache'/part,'score');rr=[]
    for lo in range(0,len(z),16384):
        b=z[lo:lo+16384];q=np.partition(b,-2,axis=1)[:,-2:]
        rr.append(lo+np.flatnonzero(q.max(1)-q.min(1)<8))
    return np.concatenate(rr)
def build(part,device='cpu'):
    root=P/'cache'/part
    with (root/'gate_embedding.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (root/'gate_embedding_ready.json').exists():return
        at=rows(part);ix,x,s,e=source(part);net=encoder(device)
        out=np.lib.format.open_memmap(root/'gate_embedding.npy',mode='w+',dtype='f2',shape=(len(at),256))
        for lo in range(0,len(at),2048):
            rr=at[lo:lo+2048];out[lo:lo+len(rr)]=embedding(net,x[ix[rr]],device)
        out.flush();np.save(root/'gate_embedding_rows.npy',at)
        dump(root/'gate_embedding_ready.json',dict(rows=len(at),base_rows=len(ix),features=256,device=device,labels_used=False))
        print('domain representation for gate',part,len(at),flush=True)
def take(part,rr):
    build(part);root=P/'cache'/part;assert np.array_equal(read(root,'gate_embedding_rows'),rr)
    return read(root,'gate_embedding').astype('f4')
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):
        for part in sys.argv[2:]:build(part,sys.argv[1])

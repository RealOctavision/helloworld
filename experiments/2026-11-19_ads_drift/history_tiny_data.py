from history_guard import inputs
from history_runtime import correction
from history_tiny_runtime import packet_inputs
from history_rows import D
from shared import *
from sequence import source
def build(part,key):
    out=D/(part+'_'+key+'_tiny.npz')
    if out.is_file():return
    h,q=inputs(part,key);c=json.loads((D/(key+'_guard_lock.json')).read_text())
    after=correction(h,q,c)
    if part.startswith('fresh'):x=read(D,part+'_X');s=read(D,part+'_s');ix=np.arange(len(x))
    else:ix,x,s,_=source(part)
    gfile=D/(part+'_tiny_geom.npy')
    with (D/(part+'_tiny_geom.lock')).open('a') as f:
        import fcntl
        fcntl.flock(f,fcntl.LOCK_EX)
        if not gfile.exists():
            g=np.concatenate([packet_inputs(x[rr],s[rr]) for rr in np.array_split(ix,max(1,(len(ix)+16383)//16384))])
            np.save(gfile,g.astype('f2'))
    np.savez(out,top=q['top'],raw=q['scores'],z=after)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):build(*sys.argv[1:])

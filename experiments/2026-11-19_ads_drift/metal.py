"""Local Apple GPU acceleration for training-row scores, checked against the CPU teacher."""
from shared import *
from classify import transform
import copy,time

class MetalTeacher:
    def __init__(self):
        assert torch.backends.mps.is_available()
        self.ref=ApplicationClassifier();self.cnn=copy.deepcopy(self.ref.team.cnn).to('mps').eval()
        self.public=copy.deepcopy(self.ref.public).to('mps').eval()

    @torch.inference_mode()
    def scores(self,x,s,e):
        m=self.ref;t=m.team;length=(x[:,1]!=0).sum(1)
        bias=t.bias[np.searchsorted(t.bounds,length)]
        inp=torch.from_numpy(x).to('mps');neural=forward_neural(self.cnn,inp,s).cpu().numpy()
        px,pf=transform(x,s,e)
        pub=self.public(torch.from_numpy(px).to('mps'),torch.from_numpy(pf).to('mps')).cpu().numpy()
        v=pub+m.bias[np.searchsorted(m.bounds,length)]
        tree=t.tree.inplace_predict(stats69(s,'with_ipt'),predict_type='margin')
        z=((1-t.weight)*neural+t.weight*tree+bias).astype('f4')
        _,b=target_scores(z,v,(neural+bias).astype('f4'),shape_features(x,s,e),m)
        return z,v,b

def pilot(m):
    p=P/'cache/mined';rng=np.random.default_rng(49215);ix=np.sort(rng.choice(len(read(p,'y')),8192,replace=False))
    inputs=[read(p,k)[ix].astype('f4') for k in ['X','s','extra']]
    out={}
    for backend in ['gpu','cpu']:
        started=time.monotonic();values=[]
        for lo in range(0,len(ix),512):
            x,s,e=[a[lo:lo+512] for a in inputs]
            if backend=='gpu':t=m.scores(x,s,e)
            else:
                z,v,n=m.ref.components(x,s,e);_,b=target_scores(z,v,n,shape_features(x,s,e),m.ref);t=(z,v,b)
            values.append(t)
        out[backend]=[np.concatenate(a) for a in zip(*values)]
        print(backend,'seconds',time.monotonic()-started,flush=True)
    dif=[int((a.argmax(1)!=b.argmax(1)).sum()) for a,b in zip(out['gpu'],out['cpu'])]
    maxdiff=[float(np.max(abs(a-b))) for a,b in zip(out['gpu'],out['cpu'])]
    assert dif[-1]<=8 and maxdiff[0]<.05 and maxdiff[1]<.05,(dif,maxdiff)
    dump(p/'metal_pilot.json',dict(rows=len(ix),prediction_differences=dif,max_logit_difference=maxdiff))
    print('parity',dif,maxdiff,flush=True)

def resume(m):
    p=P/'cache/mined';assert (p/'metal_pilot.json').exists()
    n=len(read(p,'y'));data=[read(p,k) for k in ['X','s','extra']]
    out=[np.load(p/(k+'.npy'),mmap_mode='r+') for k in ('z','v','score')]
    # Reuse only complete batches flushed by the stopped CPU scorer.
    blocks=np.arange(0,n,2048);todo=[]
    for lo in blocks:
        sl=slice(lo,min(n,lo+2048))
        if not all(np.all(np.max(np.abs(a[sl]),axis=1)>.001) for a in out):todo.append(lo)
    rng=np.random.default_rng(423951);rng.shuffle(todo);before=len(todo);start=time.monotonic()
    for j,lo in enumerate(todo):
        sl=slice(lo,min(n,lo+2048));x,s,e=[v[sl].astype('f4') for v in data]
        z,v,b=m.scores(x,s,e)
        for a,new in zip(out,(z,v,b)):a[sl]=new
        if j%128==0:print('GPU batches',j,'/',before,round(time.monotonic()-start),flush=True)
    for a in out:a.flush()
    for lo in blocks:
        sl=slice(lo,min(n,lo+2048));assert all(np.all(np.max(abs(a[sl]),axis=1)>.001) for a in out)
    dump(p/'ready.json',dict(rows=n,gpu_batches=before,cpu_batches=len(blocks)-before))

if __name__=='__main__':
    setup(3)
    with threadpool_limits(limits=3):
        model=MetalTeacher()
        if sys.argv[1]=='pilot':pilot(model)
        else:resume(model)

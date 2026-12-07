"""Single role per process isolates historical imports with same module names."""
import sys,time
import torch
from threadpoolctl import threadpool_limits
from w47_utils import *

def build(role,seed):
    if role=='champion':
        sys.path.insert(0,str(D/'errors'))
        from models import general
        import joblib
        bundle=joblib.load(D/f'pair_policy/deployed/champion_{seed}.joblib')
        sys.path.insert(0,str(D/'teacher'))
        from package_teacher import PackedTeacher
        obj=PackedTeacher(D/f'teacher/extended/deployment/champion_{seed}.zip')
        assert obj.meta['classes']==names('mixed20')
        def fn(x):
            q=obj.prob(x)
            return q,general(q,bundle,'macro/0.03')
        return fn
    if role=='expanded_KD':
        net=torch.jit.load(str(MIX/f'student_{seed}.pt'),map_location='cpu').eval()
        def fn(x):
            q,u=net(torch.from_numpy(x.astype('f4')))
            return q.numpy(),u.numpy()
        return fn
    sys.path.insert(0,str(D/'all53'))
    from readout import StudentFamily,p
    assert list(p.core.CLASSES)==names('all53')
    if role=='fusion':
        engine=p.fusion.make_pair_predictor(seed)
        return lambda x:(engine({'X':x})[1],)
    net=StudentFamily('student447',seed)
    return lambda x:(net.predict(x,['archived'])['archived'],)

@torch.inference_mode()
def main():
    role=sys.argv[1];s=int(sys.argv[2]);task='mixed20' if role in ('champion','expanded_KD') else 'all53'
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);threadpool_limits(limits=1)
    bound=sha(HERE/'lock.json')
    assert load(HERE/'lock.json')['protocol']==sha(HERE/'PROTOCOL.md')
    file=HERE/f'pred_{role}_{s}.npz'
    if file.with_suffix('.json').exists():
        r=load(file.with_suffix('.json'));assert r['freeze']==bound and sha(file)==r['sha256'];return
    with np.load(HERE/'design.npz') as d:
        eligible=d['deployable'] & ((d['y20']>=0) if task=='mixed20' else True)
        ix=np.flatnonzero(eligible);ids=d['id'][ix]
    with np.load(SOURCE) as d:
        np.testing.assert_equal(d['source_id'][ix],ids);x=canonical(d['X'][ix])
    fn=build(role,s)
    raw=np.empty(len(x),'u1');natural=np.empty(len(x),'u1')
    start=time.perf_counter()
    for lo in range(0,len(x),1024):
        sl=slice(lo,min(lo+1024,len(x)))
        result=fn(x[sl]);q=result[0]
        assert q.shape==(len(x[sl]),len(names(task))) and np.isfinite(q).all()
        np.testing.assert_allclose(q.sum(1),1,atol=2e-5)
        raw[sl]=q.argmax(1)
        if len(result)==2:
            assert np.isfinite(result[1]).all() and result[1].shape==q.shape
            natural[sl]=result[1].argmax(1)
        if lo and lo%32768==0:print(role,s,lo,len(x),round(time.perf_counter()-start,1),'s',flush=True)
    save(file,id=ids,rows=ix,raw=raw,**({'natural':natural} if task=='mixed20' else {}))
    dump(file.with_suffix('.json'),dict(freeze=bound,sha256=sha(file),role=role,seed=s,task=task,rows=len(x),seconds=time.perf_counter()-start))
    print('Done',role,s,len(x),round(time.perf_counter()-start,1),'s',flush=True)

if __name__=='__main__':main()

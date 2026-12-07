"""Compare raw-flow runtime and independent dataset evaluation, including single-flow inference."""
from shared import *
from classifier import FlowClassifier
from sequence import source
from crossfit import apply
import time

def run(part,name):
    root=P/'cache'/part;model=FlowClassifier(name);ix,x,s,e=source(part);rng=np.random.default_rng(39718)
    entire=root/(name+'_pred.npy')
    if not entire.exists():np.save(entire,local_evaluation().prediction(part,name).astype('u1'))
    expected=read(root,name+'_pred')
    base=read(root,'score').argmax(1);changed=np.flatnonzero(base!=expected)
    rows=np.unique(np.concatenate([rng.choice(len(ix),1536,replace=False),rng.choice(changed,min(len(changed),512),replace=False)]))
    jj=ix[rows];xx=x[jj];ss=s[jj];ee=e[rows if part=='confirm' else jj]
    extras={}
    kinds=[model.fields]+([m.fields for m in model.fusion[3]] if model.fusion else [])
    if any(v in ('header','tls','masstls') for v in kinds):extras.update(header=read(root,'header')[rows],events=read(root,'events')[rows])
    if any(v in ('tls','masstls') for v in kinds):extras.update(tls_type=read(root,'tls_type')[rows])
    got=model.predict(xx,ss,ee,**extras);mismatches=int((expected[rows]!=got).sum())
    assert mismatches<=1,(part,name,mismatches)
    result={'population':len(ix),'checked':len(rows),'baseline_changed_in_check':int((expected[rows]!=base[rows]).sum()),
        'mismatches':mismatches,'serialized_specialist_bytes':sum(f.stat().st_size for f in model.root.glob('*.txt'))}
    for n in [1,128]:
        times=[];pick=np.arange(n)
        for k in range(24 if n==1 else 12):
            sel=(pick+71*k)%len(rows);start=time.perf_counter()
            pred=model.predict(xx[sel],ss[sel],ee[sel],**{key:a[sel] for key,a in extras.items()})
            times.append(1000*(time.perf_counter()-start));assert np.array_equal(got[sel],pred)
        result[str(n)]=dict(median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)))
    dump(P/'runs'/('runtime_'+part+'_'+name+'.json'),result);print(name,result,flush=True)

if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1],sys.argv[2])

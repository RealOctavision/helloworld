"""One held-out readout of every fixed paired arm and every designated decision rule."""
import json
import sys
import numpy as np
import paired as p
from readout import StudentFamily
from decisions import D,decision,confirm

def samples(pop):
    if pop=='fresh_s_may':
        path=p.LEGACY/'unused_may/s_202505.npz'
        spec=p.core.read(path.parent/'sample.json')
        assert spec['cohort_sha256']==p.core.sha(path)
        with np.load(path) as z:d={k:z[k] for k in ['X','id','y','weight','day']}
        return d
    month=int(pop[-6:])
    raw,ix=confirm.dataset('xs_strict',month,p.core.read(confirm.REGISTRY),
                           p.core.read(confirm.E/'secondary_sample/sample_manifest.json'))
    return {k:raw[k][ix] for k in ['X','id','y','weight','day']}

def all_scores(x,seed):
    models=p.fusion.make_pair_predictor(seed)
    old,fused=models({'X':x})
    yield 'teacher_march',old
    yield 'teacher_fusion',fused
    del models,old,fused
    for name in p.NAMES:
        family=StudentFamily(name,seed)
        outputs=family.predict(x)
        family.close()
        for arm,q in outputs.items():yield f'{name}_{arm}',q

def run():
    p.core.setup(1)
    selected=p.core.read(D/'selection.json')
    for file,expected in selected['bindings'].items():assert p.core.sha(p.ROOT/file)==expected
    bias=np.array(selected['prior'])
    out=p.HERE/'predictions'
    out.mkdir(exist_ok=True)
    metrics,services=[],[]
    phashes={}
    for pop in ['xs_202504','xs_202505','fresh_s_may']:
        d=samples(pop)
        for seed in p.SEEDS:
            dest=out/f'{pop}_{seed}.npz'
            binding=p.core.sha(D/'selection.json')
            if not dest.exists():
                predictions={}
                for name,q in all_scores(d['X'],seed):
                    assert q.shape==(len(d['id']),53) and np.isfinite(q).all()
                    np.testing.assert_allclose(q.sum(1),1,rtol=1e-4,atol=2e-6)
                    predictions[name]=q.argmax(1).astype('i2')
                    specs=selected['selection'].get(name)
                    if specs is not None:
                        lq=np.log(q.astype('f8').clip(1e-30))
                        for role,z in {**specs,'fixed035':dict(t=.35,preserve=False)}.items():
                            predictions[name+'__'+role]=decision(lq,bias,z['t'],z['preserve']).astype('i2')
                    print(pop,seed,name,flush=True)
                temp=dest.with_suffix('.tmp')
                with temp.open('wb') as f:np.savez_compressed(f,id=d['id'],freeze=binding,**predictions)
                temp.replace(dest)
            with np.load(dest) as pred:
                assert str(pred['freeze'])==binding and np.array_equal(pred['id'],d['id'])
                for name in pred.files:
                    if name in ['freeze','id']:continue
                    score,svc=confirm.metrics(d['y'],pred[name],d['weight'])
                    key=dict(population=pop,seed=seed,model=name)
                    metrics.append({**key,**score})
                    services.extend([{**key,**r} for r in svc])
            phashes[dest.name]=p.core.sha(dest)
    confirm.write_csv(p.HERE/'confirmation.csv',metrics)
    confirm.write_csv(p.HERE/'services.csv',services)
    p.receipt('complete.json',dict(predictions=phashes,decision_lock=p.core.sha(D/'selection.json'),
                confirmation=p.core.sha(p.HERE/'confirmation.csv'),services=p.core.sha(p.HERE/'services.csv'),
                script=p.core.sha(__file__),rows=len(metrics),service_rows=len(services)))
    print('complete',len(metrics),'x 53',flush=True)

if __name__=='__main__':run()

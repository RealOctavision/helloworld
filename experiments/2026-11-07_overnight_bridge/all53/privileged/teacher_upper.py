"""Retrospective teacher-information diagnostic using full-flow features on earlier evaluated populations."""
from pathlib import Path
import numpy as np
from study import HERE,p,confirm
from confirm_readout import samples

def run():
    p.core.setup(1)
    source=p.original.PREVIOUS/'march_refresh/teacher/stats_march/selected.json'
    reg=p.core.read(source)
    runs={};scores=[];services=[]
    for seed in p.SEEDS:
        rec=reg['runs'][str(seed)]
        assert p.core.sha(rec['path'])==rec['sha256']
        runs[seed]=p.original.StatsJointPredictor(rec['path'])
        assert runs[seed].use_stats
    for pop in ('xs_202504','xs_202505','fresh_s_may'):
        d=samples(pop)
        if pop=='fresh_s_may':
            with np.load(p.LEGACY/'unused_may/s_202505.npz') as z:
                assert np.array_equal(z['id'],d['id'])
                d['stats']=z['stats']
        else:
            raw,ix=confirm.dataset('xs_strict',int(pop[-6:]),p.core.read(confirm.REGISTRY),
                                   p.core.read(confirm.E/'secondary_sample/sample_manifest.json'))
            assert np.array_equal(raw['id'][ix],d['id'])
            d['stats']=raw['stats'][ix]
        assert d['stats'].shape==(len(d['id']),43)
        for seed,model in runs.items():
            q=model.prob(d)
            np.testing.assert_allclose(q.sum(1),1.,atol=2e-5)
            yhat=q.argmax(1)
            with np.load(p.HERE/f'predictions/{pop}_{seed}.npz') as z:
                assert np.array_equal(z['id'],d['id'])
                base=z['teacher_march']
            for model_name,pred in [('teacher_march',base),('stats_march',yhat)]:
                r,ss=confirm.metrics(d['y'],pred,d['weight'])
                cols={'population':pop,'seed':seed,'teacher':model_name}
                scores.append({**cols,**r})
                services.extend({**cols,**v} for v in ss)
    confirm.write_csv(HERE/'teacher_scores.csv',scores)
    confirm.write_csv(HERE/'teacher_services.csv',services)
    print('Retrospective paired PPI/full-flow teacher scores',len(scores),flush=True)
if __name__=='__main__':run()

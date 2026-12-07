import json
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold
from core import HERE, ORIGINS, digest, variants, write_npz, write_json
from temporal_models import configure, strict


def run():
    configure()
    rep = strict.public_encoder()
    directory = HERE/'weights'
    directory.mkdir(exist_ok=True)
    manifest = json.loads((HERE/'data/manifest.json').read_text())
    for origin in ORIGINS:
        jobs = [v for v in variants() if v[0] == origin]
        designs = []
        for _, seed, arm, budget, name in jobs:
            path = HERE/'data'/f'{name}.npz'
            assert digest(path) == manifest['files'][path.name]
            with np.load(path) as z:
                designs.append((z['id'],z['X'],z['y']))
        ids, first = np.unique(np.concatenate([v[0] for v in designs]),return_index=True)
        x = np.concatenate([v[1] for v in designs])[first]
        t = time.perf_counter()
        emb = strict.features(rep,x)
        print('Embedding',origin,len(x),round(time.perf_counter()-t,2),'s',flush=True)
        assert emb.shape == (len(ids),448) and np.isfinite(emb.numpy()).all()
        for (_,seed,arm,budget,name),(fid,_,y) in zip(jobs,designs):
            t = time.perf_counter()
            path = directory/f'{name}_linear.npz'
            receipt = directory/f'{name}_linear.json'
            if receipt.exists():
                assert digest(path) == json.loads(receipt.read_text())['sha256']
                continue
            pos = np.searchsorted(ids,fid)
            np.testing.assert_array_equal(ids[pos],fid)
            v = emb[pos]
            folds = np.full(budget,-1,'i1')
            oof = np.full((budget,20), np.nan,'f4')
            for i,(training,test) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(fid,y)):
                assert not np.intersect1d(fid[training],fid[test]).size
                c,b = strict.fit_linear(v[training].numpy(),y[training])
                oof[test] = strict.linear_prediction(v[test],c,b)
                folds[test] = i
            np.testing.assert_allclose(oof.sum(1),1,atol=2e-6)
            assert np.all(folds>=0)
            c,b = strict.fit_linear(v.numpy(),y)
            write_npz(path,coef=c,bias=b,id=fid,oof=oof,fold=folds)
            write_json(receipt,dict(name=name,sha256=digest(path),source_sha256=manifest['files'][f'{name}.npz'],
                public=rep.metadata,fit_labels=budget,fold_support=np.bincount(folds).tolist(),
                n_linear_fits=6,n_selection_labels=0,fit_seconds=time.perf_counter()-t))
            print('Fit',name,'linear',round(time.perf_counter()-t,2),'s',flush=True)


if __name__=='__main__':
    run()

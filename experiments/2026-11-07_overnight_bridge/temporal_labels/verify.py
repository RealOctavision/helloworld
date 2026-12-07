"""Cross-check published metrics, exposure chronology and replayed checkpoint predictions."""
import csv
import json
from datetime import datetime,timezone

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from core import *
from temporal_models import cm,strict,prefix,configure


def main():
    configure()
    receipt=json.loads((HERE/'scoring_receipt.json').read_text())
    for f,sha in receipt['files'].items():assert digest(HERE/f)==sha
    data=json.loads((HERE/'data/manifest.json').read_text())
    with (HERE/'scores.csv').open() as f:scores=list(csv.DictReader(f))
    used={o:[] for o in ORIGINS}
    for o,s,a,b,n in variants():
        cutoff=MONTHS[MONTHS.index(o)+1]
        epoch=datetime(cutoff//100,cutoff%100,1,tzinfo=timezone.utc).timestamp()
        with np.load(HERE/'data'/f'{n}.npz') as d:
            assert len(np.unique(d['hash']))==b and d['last'].max()<epoch
            assert (np.bincount(d['y'],minlength=20)==b//20).all()
            used[o].append(d['hash'])
            with np.load(HERE/'weights'/f'{n}_linear.npz') as t:
                np.testing.assert_equal(t['id'],d['id'])
                assert np.unique(t['fold']).size==5
    checks=0
    for mode,month in [('query',202501),('query',202503),('query',202505),('common_strict',202504),('common_all',202505)]:
        panel = 'query' if mode=='query' else 'common'
        with np.load(HERE/'data'/(f'query_{month}.npz' if panel=='query' else f'common_{month}_mask.npz')) as d:
            y=d['y']
            keep=d['strict'] if mode=='common_strict' else np.ones(len(y),bool)
            y=y[keep]
            wt=(d['population']/d['support'])[y] if panel=='query' else None
            if panel=='query':
                hh=np.unique(np.concatenate([v for o,l in used.items() if o<month for v in l]))
                assert not np.any(np.isin(d['hash'],hh))
        with np.load(HERE/'predictions'/f'{panel}_{month}.npz') as p:
            for row in [r for r in scores if r['mode']==mode and int(r['target'])==month and r['seed']=='702' and r['arm']=='mix3' and r['budget']=='4000']:
                key='_'.join(row[k] for k in ['origin','seed','arm','budget','method'])
                yhat=p[key][keep]
                np.testing.assert_allclose([float(row['macro_f1']),float(row['accuracy'])],
                    [f1_score(y,yhat,average='macro',sample_weight=wt),accuracy_score(y,yhat,sample_weight=wt)],rtol=1e-10)
                bal=1/np.bincount(y,minlength=20)[y]
                np.testing.assert_allclose(float(row['uniform_macro_f1']),f1_score(y,yhat,average='macro',sample_weight=bal),rtol=1e-9)
                checks+=1
    xfile=HERE/'data/query_202505.npz'
    with np.load(xfile) as d:
        x=d['X'];y=d['y']
        # One randomly drawn observation in every service, plus a sample of the panel.
        rng=np.random.default_rng(20391)
        ids=np.asarray([rng.choice(np.flatnonzero(y==i)) for i in range(20)]+rng.choice(len(y),76,replace=False).tolist())
        x=x[ids]
    rr=strict.public_encoder()
    emb=strict.features(rr,x).numpy()
    source=cm.lib.Teacher(20,PUBLIC).state_dict()
    with np.load(HERE/'predictions/query_202505.npz') as predictions,torch.inference_mode():
        for o,s,a,b,n in variants():
            with np.load(HERE/'weights'/f'{n}_linear.npz') as t:
                pred=(emb@t['coef'].T+t['bias']).argmax(1)
                np.testing.assert_array_equal(pred,predictions[n+'_linear'][ids])
            for k in ('prefix3_ce','prefix3_kd'):
                model=prefix(s,source).eval()
                model.load_state_dict(torch.load(HERE/'weights'/f'{n}_{k}.pt',weights_only=True,map_location='cpu'))
                p=model(torch.from_numpy(x.astype('f4'))).argmax(1).numpy()
                np.testing.assert_array_equal(p,predictions[f'{n}_{k}'][ids])
    write_json(HERE/'verification.json',dict(models_replayed=72,examples_replayed=len(x),metric_cells_crosschecked=checks,
        metric_implementation='sklearn metrics from same predictions, including sample weights, independent of count-matrix implementation',
        n_training_manifests=24,checked_utc=datetime.now(timezone.utc).isoformat()))
    print('Verified 72 checkpoint replays and',checks,'score cells against sklearn.')


if __name__=='__main__':
    main()

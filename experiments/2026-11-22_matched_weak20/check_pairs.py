"""Check the identity, truth, calipers and randomization of every saved pair."""
import numpy as np
from common import Data, LABELS, ROOT, dump, table
from evaluate import load_json, model_records

def main():
    p=load_json('protocol.json')
    records=model_records()
    sources=[Data(name) for name in ('train','trainplus','spare','archive')]
    totals={d.part:d.totals() for d in sources}
    overall={}; by_service=[]
    for name,weak in p['cohorts'].items():
        ratios={arm:[] for arm in ('matched','random')}
        service_rows={c:set() for c in weak}
        rivals={c:[] for c in weak}
        error_counts={c:0 for c in weak}
        size=changed=errors=0
        for edge in p['edges'][name]:
            a,b=edge
            if (a,b) not in records:
                continue
            for c,other in ((a,b),(b,a)):
                if c in weak:
                    rivals[c].append(LABELS[other])
            edge_count=0
            with np.load(ROOT/'pairs'/f'{a:02}_{b:02}.npz') as f:
                for d in sources:
                    if d.part+'_matched' not in f:
                        continue
                    pair=f[d.part+'_matched']; rnd=f[d.part+'_random']
                    row_id=d.ids[d.ix[pair]]
                    assert len(np.unique(row_id))==row_id.size
                    assert np.array_equal(pair[:,0],rnd[:,0])
                    assert np.array_equal(np.sort(pair[:,1]),np.sort(rnd[:,1]))
                    assert np.array_equal(d.top[pair[:,1],0],d.top[rnd[:,1],0])
                    assert (d.y[pair[:,0]]==a).all() and (d.y[pair[:,1]]==b).all()
                    wrong=d.y[pair]!=d.top[pair,0]
                    errors+=int(wrong.sum()); changed+=int((pair[:,1]!=rnd[:,1]).sum())
                    for side,c in enumerate((a,b)):
                        if c in weak:
                            service_rows[c].update(row_id[:,side])
                            error_counts[c]+=int(wrong[:,side].sum())
                    for arm,v in (('matched',pair),('random',rnd)):
                        left,right=totals[d.part][v[:,0]],totals[d.part][v[:,1]]
                        ratio=np.maximum(left,right)/np.minimum(left,right)
                        if arm=='matched':
                            assert np.all(ratio<=[1.15000001,1.25000001])
                        ratios[arm].append(ratio)
                    edge_count+=len(pair)
            assert edge_count==int(records[(a,b)]['pairs'])
            size+=edge_count
        metrics=dict(pairs=size,changed_control_pairs=changed,cross_error_endpoints=errors,
                     target_services_with_pairs=sum(bool(v) for v in service_rows.values()),
                     target_count=len(weak))
        for arm,v in ratios.items():
            r=np.vstack(v)
            metrics[arm]=dict(median=np.median(r,axis=0).tolist(),p90=np.percentile(r,90,axis=0).tolist(),
                              maximum=r.max(0).tolist(),within_both=float((r<=[1.15000001,1.25000001]).all(1).mean()))
        overall[name]=metrics
        for c in weak:
            by_service.append(dict(cohort=name,service=LABELS[c],distinct_training_flows=len(service_rows[c]),
                                   cross_error_uses=error_counts[c],trained_rivals=', '.join(rivals[c])))
    dump('pair_audit.json',overall)
    table('target_training.csv',by_service)
    print(overall['prior20'],flush=True)

if __name__=='__main__':
    main()

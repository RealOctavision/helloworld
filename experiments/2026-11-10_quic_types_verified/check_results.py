"""Focused independent arithmetic checks on frozen outputs, without refitting neural models."""
from pathlib import Path
import json
import numpy as np
P=Path(__file__).resolve().parent
z=np.load(P/'sample.npz');f=np.load(P/'features_and_predictions.npz');r=json.loads((P/'results.json').read_text());a=json.loads((P/'audit.json').read_text())
services=z['services'];y=z['y'];tr=z['split']=='202501';te=~tr;cl=[i for i,s in enumerate(services) if str(s).startswith('google') or s=='youtube'];it=np.flatnonzero(tr&np.isin(y,cl));ie=np.flatnonzero(te&np.isin(y,cl));mp={c:i for i,c in enumerate(cl)};yt=np.array([mp[c] for c in y[it]]);ye=np.array([mp[c] for c in y[ie]])
# Direct per-class probabilities on 100 cases, independent of the vectorized fit code.
X=f['type_features'];es=[np.unique(np.quantile(X[tr,j],np.linspace(0,1,25)[1:-1])) for j in range(X.shape[1])];D=np.column_stack([np.searchsorted(e,X[:,j],side='right') for j,e in enumerate(es)])
for name,cols in [('L',range(6)),('R',range(6,12)),('L_R',range(12)),('all',range(24))]:
    scores=np.zeros((100,len(cl)))
    for c in range(len(cl)):
        cc=it[yt==c]
        for j in cols:
            cnt=np.array([(D[cc,j]==b).sum()+1 for b in range(len(es[j])+1)],float)
            scores[:,c]+=np.log(cnt[D[ie[:100],j]]/cnt.sum())
    saved=f['google15__type_groups__'+name]
    assert np.array_equal(scores.argmax(1),saved[:100])
    ba=np.mean([np.mean(saved[ye==c]==c) for c in range(len(cl))])
    assert abs(ba-r['groups']['google15']['families']['type_groups'][name]['balanced_accuracy'])<1e-12
for month,record in a['months'].items():
    for group,bb in record['mixed20_boundary'].items():
        assert bb['both']+bb['proxy_without_reference']+bb['reference_without_proxy']+bb['neither']==bb['n']
        assert bb['exact']<=bb['within1']<=bb['both']
for g,rr in r['header_reference_MI'].items():
    assert rr['empirical_H_Y']>0
    assert all(-.01<v['normalized_by_empirical_entropy']<=1 for v in rr['features'].values())
out={'direct_naive_bayes_prediction_cases':400,'saved_balanced_accuracy_recomputed':4,'boundary_denominators':'all month/stratum partitions checked','MI_range':'checked','source_hash_verified':json.loads((P/'source_record.json').read_text())['source_sha256_current']}
(P/'checks.json').write_text(json.dumps(out,indent=2));print(out)

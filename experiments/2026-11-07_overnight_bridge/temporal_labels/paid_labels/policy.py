"""Commit both label-blind orderings before any purchases are opened."""
import json
import numpy as np
from sklearn.cluster import MiniBatchKMeans

from settings import *
from temporal_models import strict, configure


def main():
    configure()
    r = strict.public_encoder()
    candidate_receipt = json.loads((PD/'candidates.json').read_text())
    if (PD/'ordering.json').exists():
        existing=json.loads((PD/'ordering.json').read_text())
        assert existing['candidate_manifest_sha256']==digest(PD/'candidates.json') and existing['protocol_sha256']==LOCK
        for f,h in existing['files'].items():assert digest(PD/f)==h
        print('Verified existing purchase orderings');return
    files = {}
    for seed in SEEDS:
        p = PD/f'candidates_{seed}.npz'
        assert candidate_receipt['support'][str(seed)]['sha256']==digest(p)
        with np.load(p) as d:
            assert set(d.files)==set(['X','hash','id','node','record','first','last'])
            z = strict.features(r,d['X']).numpy()
            model = MiniBatchKMeans(n_clusters=64,n_init=1,random_state=seed,batch_size=1024,
                max_iter=50,reassignment_ratio=.01)
            group = model.fit_predict(z)
            rng = np.random.default_rng([20261107,seed,583])
            clusters = [rng.permutation(np.flatnonzero(group==k)) for k in rng.permutation(64)]
            diverse = []
            for j in range(max(len(v) for v in clusters)):
                diverse.extend(v[j] for v in clusters if j<len(v))
                if len(diverse)>=max(BUDGETS): break
            ordering = {'diverse64':np.array(diverse[:max(BUDGETS)]),'uniform':np.arange(max(BUDGETS))}
            for policy,choice in ordering.items():
                q = PD/f'ordered_{seed}_{policy}.npz'
                assert len(np.unique(choice))==max(BUDGETS)
                write_npz(q,selected=choice,id=d['id'][choice],cluster=group[choice])
                files[q.name] = digest(q)
            print('Committed',seed,'two orderings of',max(BUDGETS),flush=True)
    write_json(PD/'ordering.json',dict(protocol_sha256=LOCK,files=files,
        candidate_manifest_sha256=digest(PD/'candidates.json'),accessed_task_labels=0,
        committed_utc=__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()))


if __name__=='__main__':
    main()

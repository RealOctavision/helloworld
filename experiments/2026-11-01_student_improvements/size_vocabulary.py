"""Reproduce the byte-category coverage diagnostic without inference or fitting."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
probe=json.loads((HERE/'size_sensitivity.json').read_text());rows=[]
for co,subset in probe['indices'].items():
    d=np.load(HERE/'evaluation_inputs'/f'{co}_202501.npz');lookup={int(v):i for i,v in enumerate(d['id'])}
    x=d['X'][[lookup[v]for v in subset['ids']]];valid=x[:,1]!=0;a=x[:,2];b=np.where(valid,np.clip(np.rint(a/32)*32,1,1500),0)
    for seed in range(201,206):
        tr=np.load(HERE/'inputs'/f'{co}_s{seed}.npz')['X'];vocab=np.unique(tr[:,2][tr[:,1]!=0]);ua=~np.isin(a,vocab)&valid;ub=~np.isin(b,vocab)&valid
        rows.append(dict(cohort=co,seed=seed,train_size_categories=len(vocab),packet_changed_fraction=float(((a!=b)&valid).sum()/valid.sum()),original_unseen_packet_fraction=float(ua.sum()/valid.sum()),rounded_unseen_packet_fraction=float(ub.sum()/valid.sum()),original_any_unseen_flow_fraction=float(ua.any(1).mean()),rounded_any_unseen_flow_fraction=float(ub.any(1).mean())))
(HERE/'size_vocabulary_diagnostic.json').write_text(json.dumps(dict(records=rows,definition='Seen means at least one valid January training packet of this exact clipped byte size; per seed vocabulary; no fitting.'),indent=2))

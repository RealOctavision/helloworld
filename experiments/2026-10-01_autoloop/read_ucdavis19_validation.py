"""Compare observed validation splits at their natural and uniform class priors."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score

root=Path(__file__).parent/'current_runtime_results';rows=[];sources={}
for stage,split,suffix in [('ucdavis19_head_policy','grouped','_cv_predictions.npz'),('ucdavis19_date_validation','date','_predictions.npz'),('ucdavis19_second_date_block','date2','_predictions.npz')]:
    folder=root/stage;summary=json.loads((folder/'summary.json').read_text());assert summary['status']=='stage_complete'
    sources[stage]=hashlib.file_digest((folder/'summary.json').open('rb'),'sha256').hexdigest()
    for r in summary.get('validation',summary.get('rows')):
        path=folder/(r['policy']+suffix)
        assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==summary['artifacts'][path.name]
        with np.load(path,allow_pickle=False) as a:y,pred=a['y'],a['pred']
        support=np.bincount(y,minlength=5);assert (support>0).all()
        natural=float(f1_score(y,pred,labels=range(5),average='macro',zero_division=0))
        assert abs(natural-r['metrics']['macro_f1'])<1e-12
        balanced=float(f1_score(y,pred,labels=range(5),average='macro',sample_weight=1/support[y],zero_division=0))
        rows.append(dict(split=split,policy=r['policy'],rows=len(y),macro_f1=natural,uniform_prior_macro_f1=balanced))
out=root/'ucdavis19_date_validation'
readout=dict(rows=rows,source_sha256=sources,driver_sha256=hashlib.file_digest(Path(__file__).open('rb'),'sha256').hexdigest(),
    interpretation='Class-balanced readout gives each true class equal total weight. Natural macroF1 still depends on class prevalence through precision. Date-blocked validation is lower even after equal weighting; split sizes, class support and capture conditions also differ, so the gap is not a causal estimate of date alone. No new fitting or model selection.',
    decision='Keep teacher reference. Do not promote a head policy from one small/imbalanced validation block; use matched-size/date controls before further neural changes.')
(out/'readout.json').write_text(json.dumps(readout,indent=2))
with (out/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for row in rows:print(json.dumps(row))

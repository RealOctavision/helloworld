"""Cohort provenance only: no labels, predictions, model selection or fitting."""
from pathlib import Path
import json,numpy as np
H=Path('/content/weak8');assert not (H/'frozen.json').exists()
def keys(split):return np.ascontiguousarray(np.load(H/'data'/split/'gh.npy',mmap_mode='r')).view('V16').ravel()
def overlap(q,known):
    k=np.unique(known);p=np.searchsorted(k,q)
    return int(((p<len(k))&(k[np.minimum(p,len(k)-1)]==q)).sum())
old=keys('reference_selection');train=keys('train_augmented');result={}
for split in ['confirmation','natural_confirmation']:
    q=keys(split);r=dict(rows=len(q),rows_with_historical_XS_selection_pattern=overlap(q,old),rows_with_training_pattern=overlap(q,train))
    assert r['rows_with_training_pattern']==0
    if split=='confirmation':assert r['rows_with_historical_XS_selection_pattern']==0
    r['historical_selection_pattern_pct']=100*r['rows_with_historical_XS_selection_pattern']/len(q);result[split]=r
result['note']='No labels or predictions inspected. Natural ORIG rows exclude all previous M/XS IDs but can share SIZE/DIR patterns with historical XS validation. Novel-pattern M confirmation excludes those groups. Neither shares training SIZE/DIR groups.'
(H/'confirmation_overlap_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

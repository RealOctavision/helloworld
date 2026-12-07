"""Describe observed train-only label ambiguity, not a generalization/F1 bound."""
from pathlib import Path
import numpy as np,json,csv
r=Path(__file__).resolve().parent;t=r/'large';g=np.load(t/'group_hash.npy');y=np.load(t/'y.npy');classes=json.loads((r/'data/manifest.json').read_text())['classes']
order=np.lexsort((y,g[:,1],g[:,0]));gg=g[order];yy=y[order]
start=np.r_[True,np.any(gg[1:]!=gg[:-1],axis=1)];group=np.cumsum(start)-1
pair_start=start|np.r_[False,yy[1:]!=yy[:-1]]
labels_per_group=np.bincount(group[pair_start],minlength=group[-1]+1)
ambiguous=labels_per_group[group]>1
rows=[]
for c,name in enumerate(classes):
 m=yy==c;rows.append(dict(service=name,train_rows=int(m.sum()),ambiguous_rows=int(ambiguous[m].sum()),ambiguous_pct=float(100*ambiguous[m].mean())))
# Empirical maximum majority-label accuracy on these repeated signatures only.
ps=np.flatnonzero(pair_start);counts=np.diff(np.r_[ps,len(yy)]);pg=group[ps]
best=np.zeros(group[-1]+1,dtype='i8');np.maximum.at(best,pg,counts)
result=dict(rows=len(y),unique_signatures=len(best),ambiguous_signatures=int((labels_per_group>1).sum()),
 ambiguous_rows=int(ambiguous.sum()),ambiguous_row_pct=float(100*ambiguous.mean()),
 empirical_signature_majority_accuracy_pct=float(100*best.sum()/len(y)),
 note='Train subset only. Identical first30 size/direction may carry multiple labels. This is not a test accuracy or Macro-F1 bound; timing/full-flow may resolve some signatures.',services=rows)
(r/'train_ambiguity.json').write_text(json.dumps(result,indent=2)+'\n')
with (r/'train_ambiguity.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps({k:v for k,v in result.items() if k!='services'}));print(sorted(rows,key=lambda z:-z['ambiguous_pct'])[:8])

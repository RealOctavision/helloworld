"""Paired day intervals and service changes for preregistered policies."""
from pathlib import Path
import json,csv
import numpy as np
H=Path(__file__).resolve().parent;D=H/'scores/confirmation';O=H/'decision_predictions'
y=np.load(D/'y.npy');day=np.load(D/'day.npy');days,di=np.unique(day,return_inverse=True)
with np.load(H/'raw_operational.npz') as z:weights=z['bytes'].astype('f8')
classes=json.loads((H.parent/'2026-11-15_weak8_colab/assets/classes_manifest.json').read_text())['classes']
files=sorted(O.glob('*.npy'));pred={p.stem:np.load(p,mmap_mode='r') for p in files};assert len(pred)==12
def f1(cm):
    den=cm.sum(-1)+cm.sum(-2);return np.divide(2*np.diagonal(cm,axis1=-2,axis2=-1),den,out=np.zeros_like(den,dtype='f8'),where=den>0)
dc={k:np.bincount(di*53*53+y*53+p,minlength=len(days)*53*53).reshape(len(days),53,53) for k,p in pred.items()}
rng=np.random.default_rng(20261118);sample=rng.multinomial(len(days),np.full(len(days),1/len(days)),size=2000)
boot={k:f1(np.tensordot(sample,v,axes=1)).mean(-1) for k,v in dc.items()}
contrasts=[('update_always','update_initial'),('update_selected','update_always'),('update_cautious','update_always'),('fusion_temperature','fusion_raw'),('fusion_probability','fusion_raw')]
ci={a+' minus '+b:dict(delta=float(f1(dc[a].sum(0)).mean()-f1(dc[b].sum(0)).mean()),ci95=np.quantile(boot[a]-boot[b],[.025,.975]).tolist()) for a,b in contrasts}
truth=np.bincount(y,weights=weights,minlength=53)/weights.sum();tf=np.bincount(y,minlength=53)/len(y)
ops={k:dict(flow_share_error=float(.5*np.abs(np.bincount(p,minlength=53)/len(y)-tf).sum()),byte_share_error=float(.5*np.abs(np.bincount(p,weights=weights,minlength=53)/weights.sum()-truth).sum()),byte_weighted_accuracy=float(weights[p==y].sum()/weights.sum())) for k,p in pred.items()}
e=pred['update_initial'];a=pred['update_always'];sel=pred['update_selected'];ca=pred['update_cautious']
trans={}
for name,p in [('selected',sel),('cautious',ca)]:
    trans[name]=dict(harmful_prevented=int(((e==y)&(a!=y)&(p==e)).sum()),beneficial_lost=int(((e!=y)&(a==y)&(p==e)).sum()),changes_avoided=int(((e!=a)&(p==e)).sum()))
results=dict(rows=len(y),days=len(days),bootstrap_samples=2000,unit='collection day',contrasts=ci,operations=ops,transitions=trans)
(H/'decision_analysis.json').write_text(json.dumps(results,indent=2)+'\n')
with (H/'decision_services.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['service','support',*pred])
    scores={k:f1(v.sum(0)) for k,v in dc.items()}
    for c,n in enumerate(classes):w.writerow([n,int((y==c).sum()),*[scores[k][c] for k in pred]])
np.savez_compressed(H/'decision_day_confusions.npz',days=days,**dc)
print(json.dumps(results,indent=2),flush=True)

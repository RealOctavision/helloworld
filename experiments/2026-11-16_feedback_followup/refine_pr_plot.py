"""Retain representative recall and high-score-tail points for the PR plots."""
import sys,json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve,average_precision_score
H=Path('/content/review53');O=H/'followup';r=json.loads((O/'e06.json').read_text())
spec=json.loads((H/'frozen/manifest.json').read_text());rec=spec['models']['whole_flow_with_ipt'];bias=json.loads((H/'frozen'/rec['bias_file']).read_text());classes=spec['classes']
x=np.load(H/'data/confirmation/X.npy',mmap_mode='r');y=np.load(H/'data/confirmation/y.npy',mmap_mode='r');g=np.searchsorted(bias['length_boundaries'],(x[:,1]!=0).sum(1))
score=.75*np.load(O/'confirmation_neural.npy',mmap_mode='r')+.25*np.load(O/'confirmation_tree.npy',mmap_mode='r');score=score+np.asarray(bias['bias'])[g]
largest=np.max(score,1);winner=score.argmax(1);second=np.partition(score,-2,axis=1)[:,-2]
for service in r['services']:
 k=classes.index(service['service']);margin=score[:,k]-np.where(winner==k,second,largest);truth=y==k
 assert abs(average_precision_score(truth,margin)-service['average_precision'])<1e-12
 pp,rr,tt=precision_recall_curve(truth,margin)
 a=np.minimum(np.searchsorted(-rr,-np.linspace(0,1,301)),len(rr)-1)
 b=np.maximum(0,len(pp)-1-np.geomspace(1,len(pp),200).astype(int));ix=np.unique(np.concatenate([a,b,[0,len(pp)-1]]))
 service['pr_curve']=dict(precision=pp[ix].tolist(),recall=rr[ix].tolist())
r['pr_curve_sampling']='Native PR points sampled on a uniform recall grid and logarithmically near the highest-score tail; AP and operating points unchanged.'
(O/'e06.json').write_text(json.dumps(r,indent=2));print('PR_PLOT_REFINED_AP_UNCHANGED',flush=True)

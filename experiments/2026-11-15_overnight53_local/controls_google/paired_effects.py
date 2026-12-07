"""Sampling uncertainty of matched30k comparisons; no retraining or selection."""
from pathlib import Path
import json
import numpy as np

HERE=Path(__file__).resolve().parents[1]
ix=np.load(HERE/'data/test_indices.npy')
y=np.asarray(np.load(HERE/'data/y.npy',mmap_mode='r')[ix],dtype='i8')
days=np.load(HERE/'data/day.npy',mmap_mode='r')[ix]
ud,di=np.unique(days,return_inverse=True)
rng=np.random.default_rng(20261115)
weights=rng.multinomial(len(ud),np.full(len(ud),1/len(ud)),1000).astype('f8')
score={}
def macro(cm):
    den=cm.sum(-1)+cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1)
    return np.divide(2*tp,den,out=np.zeros_like(tp,dtype='f8'),where=den>0).mean(-1)
for stem in ['scratchcnn_medium30k','public_trainbn_medium30k','public_trainbn_mlp_medium30k']:
    for arm in ['no_ipt','with_ipt']:
        name=f'{stem}_{arm}_s815';pred=np.asarray(np.load(HERE/'full_test'/name/'predictions.npy'),dtype='i8')
        cms=np.bincount(di*53*53+y*53+pred,minlength=len(ud)*53*53).reshape(len(ud),53*53)
        values=macro((weights@cms.astype('f8')).reshape(1000,53,53))*100
        point=float(macro(cms.sum(0).reshape(53,53))*100);score[name]=(point,values)
rows=[]
for tag,aa,bb in [('public_initialization','scratchcnn_medium30k','public_trainbn_medium30k'),
                  ('mlp_readout','public_trainbn_medium30k','public_trainbn_mlp_medium30k')]:
    for arm in ['no_ipt','with_ipt']:
        a,b=f'{aa}_{arm}_s815',f'{bb}_{arm}_s815';delta=score[b][1]-score[a][1]
        rows.append(dict(effect=tag,arm=arm,before=a,after=b,delta_pp=score[b][0]-score[a][0],
                         paired_day_ci95_pp=np.quantile(delta,[.025,.975]).tolist()))
out=dict(rows=rows,days=len(ud),replicates=1000,seed=20261115,
         interpretation='Paired day sampling uncertainty for one trained seed; not variability across training seeds or external environments.')
(HERE/'controls_google/paired_effects.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))

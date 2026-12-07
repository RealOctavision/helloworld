from pathlib import Path
import json,numpy as np
O=Path(__file__).resolve().parent;p=np.load(O.parent/'pool.npz');X=p['X'];y=p['y'];mo=p['month'];ss=X[:,30:60];ipt=X[:,:30];q=X[:,60:90].astype(np.int16);valid=ss!=0;keep=valid&((q&31)==0);order=np.argsort(~keep,axis=1,kind='stable');drop=np.concatenate([np.take_along_axis(np.where(keep,ipt,0),order,1),np.take_along_axis(np.where(keep,ss,0),order,1)],1);tr=mo==202501;te=mo==202504
pred={k:dict(np.load(O/(k+'_pred.npz'))) for k in ['raw','drop_long']}
for k,v in pred.items():assert np.array_equal(v['id'],p['id'][te]);assert np.array_equal(v['y'],y[te])
def overlap(M):
 keys=np.ascontiguousarray(M,dtype='<f4').view('V240').ravel();u=np.unique(keys[tr]);v=keys[te];pos=np.searchsorted(u,v);return (pos<len(u))&(u[np.minimum(pos,len(u)-1)]==v)
overraw=overlap(X[:,:60]);overdrop=overlap(drop);empty=~keep[te].any(1);R=((q[te]&2)!=0).any(1)
def metrics(yy,pp,weight=None):
 cm=np.bincount(yy*20+pp,weights=weight,minlength=400).reshape(20,20);f=np.divide(2*np.diag(cm),cm.sum(0)+cm.sum(1),out=np.zeros(20),where=(cm.sum(0)+cm.sum(1))>0);return {'f1':float(f.mean()*100),'accuracy':float(np.trace(cm)/cm.sum()*100),'per_class_f1':f.tolist()}
out={};masks={'all':np.ones(te.sum(),bool),'common_no_overlap':~(overraw|overdrop),'nonempty':~empty,'empty':empty,'R':R,'N':~R}
for name,m in masks.items():
 out[name]={'n':int(m.sum()),'models':{k:metrics(y[te][m],v['pred'][m]) for k,v in pred.items()}}
out['empty_support']=np.bincount(y[te][empty],minlength=20).tolist();out['empty_predicted_classes']=np.unique(pred['drop_long']['pred'][empty]).tolist()
# Paired day resampling; frozen models. Does not account for model selection or new providers.
_,days=np.unique(p['day'][te],return_inverse=True);D=days.max()+1;cms={}
for k,v in pred.items():cms[k]=np.bincount(days*400+y[te]*20+v['pred'],minlength=D*400).reshape(D,20,20)
rng=np.random.default_rng(1642);deltas=[]
for j in range(2000):
 ix=rng.integers(0,D,D);val=[]
 for k in pred:
  cm=cms[k][ix].sum(0);val.append(np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1)))*100)
 deltas.append(val[1]-val[0])
out['paired_day_bootstrap_delta_pp_95']=np.quantile(deltas,[.025,.975]).tolist();out['days']=int(D)
(O/'paired.json').write_text(json.dumps(out,indent=2)+'\n');print({k:({a:b for a,b in v.items() if a!='models'}|{'scores':{a:b['f1'] for a,b in v['models'].items()}} if isinstance(v,dict) and 'models' in v else v) for k,v in out.items()})

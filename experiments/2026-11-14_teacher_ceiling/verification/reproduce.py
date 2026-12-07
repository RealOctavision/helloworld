"""Bounded verification: exact key fits and an alignment/protocol control.
Does not select a new method. Original artifacts are read-only.
"""
from pathlib import Path
import numpy as np,json,time,sys,sklearn
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent;BASE=OUT.parent;z=np.load(BASE/'pool.npz');X=z['X'];y=z['y'];mo=z['month'];ids=z['id'];classes=z['classes'].tolist();te=mo==202504;jan=mo==202501
ipt=X[:,:30];ss=X[:,30:60];q=X[:,60:90].astype(np.int16);valid=ss!=0;lh=valid&((q&31)!=0)
def compact(keep,recompute=False):
 order=np.argsort(~keep,axis=1,kind='stable');n=keep.sum(1);b=np.take_along_axis(np.where(keep,ss,0),order,1)
 if not recompute:a=np.take_along_axis(np.where(keep,ipt,0),order,1)
 else:
  ts=np.cumsum(ipt,1,dtype=np.float64);sel=np.take_along_axis(ts,order,1);a=np.diff(sel,axis=1,prepend=np.zeros((len(sel),1)));a[np.arange(30)[None,:]>=n[:,None]]=0
 return np.concatenate([a,b],1)
def mat(name):
 if name=='raw':return X[:,:60].copy()
 if name=='drop_long':return compact(valid&~lh)
 if name=='drop_first8':return compact(valid&(np.arange(30)[None,:]>=8))
 if name=='drop_initial_handshake_keep_0rtt':return compact(valid&((q&5)==0))
 if name=='drop_long_recompute_ipt':return compact(valid&~lh,True)
 raise ValueError(name)
def metrics(yy,yp,weight=None):
 cm=np.bincount(yy*20+yp,weights=weight,minlength=400).reshape(20,20);f=np.divide(2*np.diag(cm),cm.sum(0)+cm.sum(1),out=np.zeros(20),where=(cm.sum(0)+cm.sum(1))>0);return {'macro_f1':float(f.mean()*100),'accuracy':float(np.trace(cm)/cm.sum()*100),'f1':f.tolist(),'confusion':cm.astype(int).tolist()}
out={'sklearn':sklearn.__version__,'numpy':np.__version__,'train_n':int(jan.sum()),'eval_n':int(te.sum()),'models':{}}
# Test overlap after each transformation matters: masking can make previously
# distinct raw sequences identical. Compute both row overlap and same-label rate.
def keys(a):return np.ascontiguousarray(a,dtype='<f4').view('V240').ravel()
for name in ['raw','drop_long','drop_first8','drop_initial_handshake_keep_0rtt','drop_long_recompute_ipt']:
 start=time.time();M=mat(name)
 with threadpool_limits(limits=2):
  clf=HGB(max_iter=150,learning_rate=.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,random_state=0).fit(M[jan],y[jan]);yp=clf.predict(M[te]);pt=clf.predict(M[jan])
 mm=metrics(y[te],yp);mm['train_macro_f1']=metrics(y[jan],pt)['macro_f1'];mm['seconds']=time.time()-start
 ka=keys(M[jan]);kb=keys(M[te]);u=np.unique(ka);pos=np.searchsorted(u,kb);over=(pos<len(u))&(u[np.minimum(pos,len(u)-1)]==kb);mm['transformed_train_eval_overlap_rows']=int(over.sum());mm['no_transformed_overlap']=metrics(y[te][~over],yp[~over]);mm['empty_eval_rows']=int((M[te,30:]==0).all(1).sum())
 out['models'][name]=mm;np.savez_compressed(OUT/(name+'_pred.npz'),id=ids[te],y=y[te],pred=yp)
 (OUT/'reproduction.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(name,{k:v for k,v in mm.items() if k not in ('f1','confusion','no_transformed_overlap')},flush=True)
print('DONE',flush=True)

from pathlib import Path
import json,time,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from threadpoolctl import threadpool_limits
O=Path(__file__).resolve().parent;p=np.load(O.parent/'pool.npz');M=p['X'][:,:60];y=p['y'];tr=p['month']==202503;te=p['month']==202504;t=time.time()
with threadpool_limits(limits=2):
 c=HGB(max_iter=150,learning_rate=.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,random_state=0).fit(M[tr],y[tr]);pred=c.predict(M[te])
cm=np.bincount(y[te]*20+pred,minlength=400).reshape(20,20);f1=2*np.diag(cm)/(cm.sum(0)+cm.sum(1));d={'macro_f1':float(f1.mean()*100),'train_n':int(tr.sum()),'eval_n':int(te.sum()),'seconds':time.time()-t,'f1':f1.tolist(),'confusion':cm.tolist()};(O/'march_reproduction.json').write_text(json.dumps(d,indent=2)+'\n');np.savez_compressed(O/'march_pred.npz',id=p['id'][te],y=y[te],pred=pred);print(d['macro_f1'],flush=True)

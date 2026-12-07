"""Secondary diagnostic only: same Jan 4k IDs, raw/drop, 5 seeds.
Uses original small-budget HGB recipe (100 iterations), no tuning or selection.
"""
from pathlib import Path
import json,time,hashlib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from threadpoolctl import threadpool_limits
O=Path(__file__).resolve().parent
p=json.load(open(O/'protocol.json'));dest=O/'matched_tree';dest.mkdir(exist_ok=True)
assert not (dest/'protocol.json').exists()
manifest={'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'role':'secondary diagnostic of model/data-budget confounding; does not affect frozen CNN go criteria','source_month':202501,'target_month':202504,'seeds':p['seeds'],'arms':['raw','drop_long'],'training_ids':'Exactly the CNN prepared train_202501_s*.npz files, 200/class','recipe':'Original small-budget HGB:100iterations,lr.05,63leaves,minleaf20,noearlystopping,random_state=seed','CNN_protocol_sha256':hashlib.sha256((O/'protocol.json').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()};(dest/'protocol.json').write_text(json.dumps(manifest,indent=2)+'\n')
def matrix(z,arm):
 x=z['X'];a=x[:,0].astype(np.float32);b=(x[:,1]*x[:,2]).astype(np.float32)
 if arm=='drop_long':
  keep=(x[:,1]!=0)&((z['qp'].astype(int)&31)==0);order=np.argsort(~keep,axis=1,kind='stable');a=np.take_along_axis(np.where(keep,a,0),order,1);b=np.take_along_axis(np.where(keep,b,0),order,1)
 return np.concatenate([a,b],1)
ev=dict(np.load(O/'prepared/eval_202504.npz'));yt=ev['y'];mats={a:matrix(ev,a) for a in manifest['arms']};out=[]
for seed in p['seeds']:
 z=dict(np.load(O/f'prepared/train_202501_s{seed}.npz'))
 for arm in manifest['arms']:
  start=time.perf_counter()
  with threadpool_limits(limits=2):
   clf=HGB(max_iter=100,learning_rate=.05,max_leaf_nodes=63,min_samples_leaf=20,early_stopping=False,random_state=seed).fit(matrix(z,arm),z['y']);pred=clf.predict(mats[arm])
  cm=np.bincount(yt*20+pred,minlength=400).reshape(20,20);f=2*np.diag(cm)/(cm.sum(0)+cm.sum(1));row={'seed':seed,'arm':arm,'macro_f1':float(f.mean()*100),'f1':(f*100).tolist(),'confusion':cm.tolist(),'seconds':time.perf_counter()-start,'train_ids_sha256':hashlib.sha256(np.ascontiguousarray(z['id']).tobytes()).hexdigest()};np.savez_compressed(dest/f'{arm}_{seed}_pred.npz',id=ev['id'],y=yt,pred=pred);out.append(row);(dest/'results.json').write_text(json.dumps(out,indent=2)+'\n');print(seed,arm,row['macro_f1'],flush=True)
print('DONE',flush=True)

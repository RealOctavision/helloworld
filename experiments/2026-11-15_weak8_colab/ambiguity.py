"""Training-only exact-input label ambiguity, not a performance ceiling."""
from pathlib import Path
import numpy as np,json,hashlib,time
HERE=Path(__file__).resolve().parent;P=HERE.parent/'2026-11-15_target90_colab'
x=np.load(P/'large/X.npy',mmap_mode='r');s=np.load(P/'large/flowstats37.npy',mmap_mode='r');y=np.load(P/'large/y.npy',mmap_mode='r')
names=json.loads((HERE/'assets/classes_manifest.json').read_text())['classes'];result={}
for scope in ['first30','whole_flow']:
 for arm in ['no_ipt','with_ipt']:
  start=time.monotonic();h=np.empty(len(y),'V16')
  for lo in range(0,len(y),65536):
   xx=np.array(x[lo:lo+65536]);ss=np.array(s[lo:lo+65536]);n=len(xx)
   a=np.ascontiguousarray(xx[:,1]*xx[:,2],dtype='<i2') if arm=='no_ipt' else np.ascontiguousarray(xx,dtype='<i4')
   a=a.view('u1').reshape(n,-1)
   if scope=='whole_flow':a=np.concatenate([a,np.ascontiguousarray(ss[:,:20] if arm=='no_ipt' else ss,dtype='<f4').view('u1').reshape(n,-1)],1)
   h[lo:lo+n]=np.frombuffer(b''.join(hashlib.blake2b(row.tobytes(),digest_size=16).digest() for row in a),dtype='V16')
  unique,inv=np.unique(h,return_inverse=True);mini=np.full(len(unique),53,'i2');maxi=np.full(len(unique),-1,'i2');np.minimum.at(mini,inv,y);np.maximum.at(maxi,inv,y)
  conflict=(mini!=maxi)[inv];counts=np.bincount(y,minlength=53);amb=np.bincount(y[conflict],minlength=53)
  result[scope+'_'+arm]=dict(rows=len(y),unique=len(unique),ambiguous_rows=int(conflict.sum()),ambiguous_pct=100*float(conflict.mean()),services={name:dict(train_rows=int(counts[c]),ambiguous_rows=int(amb[c]),ambiguous_pct=100*float(amb[c]/counts[c])) for c,name in enumerate(names)},seconds=time.monotonic()-start)
  print(scope,arm,result[scope+'_'+arm]['ambiguous_pct'],round(time.monotonic()-start,1),flush=True)
(HERE/'ambiguity.json').write_text(json.dumps(result,indent=2)+'\n')

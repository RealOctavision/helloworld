"""Align original integer byte counts and exporter flags with the fixed cohort."""
from pathlib import Path
import json,time
import numpy as np,tables
from operational import H,OLD,metric
out=H/'raw_operational.npz'
ids=np.load(OLD/'data/confirmation/id.npy');order=np.argsort(ids);sortedids=ids[order];seen=np.zeros(len(ids),bool)
arrays={k:np.empty(len(ids),dtype=d) for k,d in [('bytes','u8'),('duration','f8'),('idle','?'),('active','?'),('other','?')]}
source=H.parents[1]/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5';start=time.monotonic()
with tables.open_file(source) as h:
 for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
  r=node.read();p=np.searchsorted(sortedids,r['ID']);keep=(p<len(ids))&(sortedids[np.minimum(p,len(ids)-1)]==r['ID'])
  if keep.any():
   i=order[p[keep]];rr=r[keep];assert not seen[i].any();seen[i]=True
   arrays['bytes'][i]=rr['BYTES'].astype('u8')+rr['BYTES_REV'].astype('u8');arrays['duration'][i]=rr['DURATION']
   for key,field in [('idle','FLOW_ENDREASON_IDLE'),('active','FLOW_ENDREASON_ACTIVE'),('other','FLOW_ENDREASON_OTHER')]:arrays[key][i]=rr[field]
  if j%60==0:print('SOURCE',j,int(seen.sum()),round(time.monotonic()-start,1),flush=True)
assert seen.all();np.savez_compressed(out,**arrays)
p=json.loads((H/'operational.json').read_text());s=np.load(OLD/'data/confirmation/s.npy',mmap_mode='r');old=np.asarray(s[:,0],dtype='f8')+np.asarray(s[:,1],dtype='f8');error=np.abs(old-arrays['bytes'])
y=np.load(OLD/'data/confirmation/y.npy');names=json.loads((OLD/'assets/classes_manifest.json').read_text())['classes']
r=dict(rows=len(y),source=str(source.relative_to(H.parents[1])),integer_bytes_total=int(arrays['bytes'].sum()),float32_byte_difference_rows=int((error>0).sum()),max_float32_byte_error=float(error.max()),absolute_error_fraction=float(error.sum()/arrays['bytes'].sum()),end_flags={k:int(arrays[k].sum()) for k in ['idle','active','other']},models={})
for name,path in [('initial','evaluation/confirmation/first30_no_ipt'),('final','evaluation/confirmation/whole_flow_with_ipt'),('previous_final','legacy/confirmation/whole_flow_with_ipt')]:
 pred=np.load(OLD/path/'predictions.npy');r['models'][name]=metric(y,pred,arrays['bytes'].astype('f8'))
r['youtube_end_flags']={k:int(arrays[k][y==names.index('youtube')].sum()) for k in ['idle','active','other']}
(H/'raw_operational.json').write_text(json.dumps(r,indent=2)+'\n');print('RAW_COMPLETE',r['end_flags'],r['max_float32_byte_error'],flush=True)

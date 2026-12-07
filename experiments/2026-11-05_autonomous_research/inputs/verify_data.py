"""Independent prepared artifact integrity, label provenance and disjointness checks."""
from pathlib import Path
import json,hashlib
import numpy as np
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1]
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
def load(p):
 with np.load(p,allow_pickle=False)as d:return dict(d)
m=json.loads((OUT/'manifest.json').read_text());data={};records=[]
audit=ROOT/'experiments/2026-10-28_data_audit';am=json.loads((audit/'manifest.json').read_text());meta=np.load(audit/'meta.npy',mmap_mode='r')[:am['selected_valid_rows']]
order=np.argsort(meta['id']);ids=meta['id'][order];codes=np.asarray(m['codes'])
for k,r in m['artifacts'].items():
 p=HERE/r['path'];assert sha(p)==r['sha256'];d=load(p);data[k]=d
 assert d['X'].dtype==np.float32 and d['y'].dtype==np.int64 and d['id'].dtype==np.int64
 assert len(np.unique(d['id']))==len(d['id'])
 pos=np.searchsorted(ids,d['id']);assert np.array_equal(ids[pos],d['id']);mm=meta[order[pos]]
 assert np.array_equal(mm['app'],codes[d['y']]) and np.array_equal(mm['day'],d['day'])
 assert np.bincount(d['y'],minlength=20).tolist()==r['class_counts']
 active=d['X'][:,1]!=0;assert np.all(d['X'].transpose(0,2,1)[~active]==0)
 records.append(dict(dataset=k,rows=len(d['id']),sha256=r['sha256'],source_id_label_day_match=True))
pairs=[]
for k,d in data.items():
 if not k.startswith('e2_')or k=='e2_validation':continue
 v=data['e2_validation'];assert len(np.intersect1d(d['id'],v['id']))==0 and len(np.intersect1d(keys(d['X']),keys(v['X'])))==0
 assert d['time_last'].max()<v['time_first'].min()
 assert len(np.unique(keys(d['X'])))==len(d['id'])
 pairs.append(dict(train=k,validation='e2_validation',id_overlap=0,ppi_overlap=0,strict_absolute_time_order=True))
blocks=['e1_fit_pre0325','e1_tune_0325_0328','e1_holdout_0329_0331']
for i,a in enumerate(blocks):
 for b in blocks[i+1:]:
  x,y=data[a],data[b];assert len(np.intersect1d(x['id'],y['id']))==0 and len(np.intersect1d(keys(x['X']),keys(y['X'])))==0
  assert x['time_last'].max()<y['time_first'].min()
  pairs.append(dict(earlier=a,later=b,id_overlap=0,ppi_overlap=0,strict_absolute_time_order=True))
old=ROOT/'experiments/2026-11-02_q1_teacher_kd/inputs';pool=load(old/'google_only20_pool.npz');selections=load(old/'selections.npz');v=load(old/'google_only20_validation.npz')
for s in [301,302]:
 ix=selections[f'google_q1matched5000_s{s}'];oldids=pool['id'][ix];oldkeys=keys(pool['X'][ix])
 for b in blocks:
  d=data[b];assert not len(np.intersect1d(d['id'],oldids))and not len(np.intersect1d(keys(d['X']),oldkeys))
  assert not len(np.intersect1d(d['id'],v['id']))and not len(np.intersect1d(keys(d['X']),keys(v['X'])))
  pairs.append(dict(calibration=b,old_training_seed=s,old_training_id_overlap=0,old_training_ppi_overlap=0,old_validation_id_overlap=0,old_validation_ppi_overlap=0))
r=dict(passed=True,prepared_manifest_sha256=sha(OUT/'manifest.json'),verification_code_sha256=sha(Path(__file__)),records=records,pairs=pairs,checks='SHA, dtype, source-ID->APP label/day joins, padding, source/label counts, exact ID/PPI group disjointness, actual timestamp order, existing Q1 seed-specific training/validation exclusion')
(OUT/'verification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=True,artifacts=len(records),disjoint_checks=len(pairs))))

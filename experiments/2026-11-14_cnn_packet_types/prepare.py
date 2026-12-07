"""Use source-month-only curation and validation; never curate on target labels."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np,tables
O=Path(__file__).resolve().parent;R=O.parents[1];sys.path.insert(0,str(R/'experiments/2026-10-30_midterm_restart'))
from data import canonical,curate,save_npz,digest,write_json
cfg=json.loads((R/'experiments/2026-10-30_midterm_restart/config.json').read_text());co=cfg['cohorts']['google_included20'];codes=np.array(co['codes']);source=R/cfg['source'];dest=O/'prepared';dest.mkdir(exist_ok=True)
source_months=[];target_months=[202411,202412];seeds=[801,802,803,804,805]
manifest={'classes':co['classes'],'source':str(source.relative_to(R)),'source_sha256_previously_verified':cfg['source_sha256'],'source_stat':{'size':source.stat().st_size,'mtime_ns':source.stat().st_mtime_ns},'train_per_class':200,'validation_per_class':100,'seeds':seeds,'months':{},'artifacts':{}}
previous=R/'experiments/2026-11-14_cnn_temporal_confirmation/prepared'
old=json.loads((previous/'manifest.json').read_text())
for name in ['eval_202504.npz']+[f'val_{m}.npz' for m in [202407,202501]]+[f'train_{m}_s{s}.npz' for m in [202407,202501] for s in seeds]:
 assert digest(previous/name)==old['artifacts'][name]
 if not (dest/name).exists():(dest/name).symlink_to(previous/name)
 manifest['artifacts'][name]=old['artifacts'][name]
for month in [202407,202501,202504]:manifest['months'][str(month)]=old['months'][str(month)]
with tables.open_file(source,'r') as f:
 for month in source_months+target_months:
  acc={k:[] for k in ['X','qp','y','id','day']}
  for nd in sorted(f.root.flows._f_iter_nodes(),key=lambda n:n.name):
   if int(nd.name[1:7])!=month:continue
   a=nd.col('APP');ix=np.flatnonzero(np.isin(a,codes));r=nd.read_coordinates(ix)
   if not len(r):continue
   acc['X'].append(canonical(r['PPI']));acc['qp'].append(r['QUIC_PACKETS'].astype(np.uint8));acc['id'].append(r['ID']);acc['day'].append((r['TIME_FIRST']//86400).astype(np.int32));acc['y'].append(np.array([np.flatnonzero(codes==a)[0] for a in r['APP']],dtype=np.int64))
  z={k:np.concatenate(v) for k,v in acc.items()};assert len(np.unique(z['id']))==len(z['id']);record={'raw_n':len(z['y']),'raw_support':np.bincount(z['y'],minlength=20).tolist()}
  valid=z['X'][:,1]!=0
  assert np.array_equal(valid,np.arange(30)[None,:]<valid.sum(1)[:,None])
  assert not np.any(z['qp'][valid].astype(np.int16)&~159)
  if month in source_months:
   keep,_,audit=curate(z['X'],z['y'],z['id']);record['curation']=audit;z={k:v[keep] for k,v in z.items()};record['curated_support']=np.bincount(z['y'],minlength=20).tolist();rng=np.random.default_rng(month+161114);vi=np.concatenate([rng.permutation(np.flatnonzero(z['y']==c))[:100] for c in range(20)]);available=np.ones(len(z['y']),bool);available[vi]=False;val={k:v[vi] for k,v in z.items()};assert np.all(np.bincount(val['y'],minlength=20)==100);name=f'val_{month}.npz';save_npz(dest/name,**val);manifest['artifacts'][name]=digest(dest/name)
   for seed in seeds:
    rng=np.random.default_rng(seed);ix=np.concatenate([rng.choice(np.flatnonzero((z['y']==c)&available),200,replace=False) for c in range(20)]);train={k:v[ix] for k,v in z.items()};assert not np.intersect1d(train['id'],val['id']).size;name=f'train_{month}_s{seed}.npz';save_npz(dest/name,**train);manifest['artifacts'][name]=digest(dest/name)
  else:
   name=f'eval_{month}.npz';save_npz(dest/name,**z);manifest['artifacts'][name]=digest(dest/name)
  manifest['months'][str(month)]=record;write_json(dest/'manifest.json',manifest);print(month,record,flush=True)
write_json(dest/'manifest.json',manifest);print('DONE',flush=True)

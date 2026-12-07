"""Independent E7 source mapping, split integrity, policy pairing and metrics."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):
 with np.load(p,allow_pickle=False)as d:return dict(d)
def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
p=read(OUT/'protocol.json');m=read(OUT/'manifest.json');s=read(OUT/'summary.json');e=read(OUT/'execution_protocol.json')
assert m['protocol_sha256']==sha(OUT/'protocol.json')and e['prepared_manifest_sha256']==sha(OUT/'manifest.json')and e['run_code_sha256']==sha(OUT/'run.py')
for path,digest in m['preparation_code_sha256'].items():assert sha(ROOT/path)==digest
for a in m['artifacts']:assert sha(HERE/a['path'])==a['sha256']
assert [r['id']for r in m['origin_records']if r['status']=='eligible_frozen']==m['eligible_origins']and len(m['eligible_origins'])<=2
am=read(ROOT/'experiments/2026-10-28_data_audit/manifest.json');meta=np.load(ROOT/'experiments/2026-10-28_data_audit/meta.npy',mmap_mode='r')[:am['selected_valid_rows']];ppi=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r')[:len(meta)];order=np.argsort(meta['id']);sorted_ids=meta['id'][order];codes=np.asarray(p['codes']);sourcechecks=[];bankchecks=[];populations={};banks={}
def source_check(label,d):
 pos=np.searchsorted(sorted_ids,d['id']);assert np.array_equal(sorted_ids[pos],d['id']);ix=order[pos];mm=meta[ix];assert np.array_equal(mm['app'],codes[d['y']])and np.array_equal(mm['day'],d['day'])
 expected=np.array(ppi[ix].transpose(0,2,1),dtype='i4');active=expected[:,1]!=0;expected[:,0]=np.clip(expected[:,0],0,65000);expected[:,2]=np.clip(expected[:,2],1,1500);expected*=active[:,None,:];assert np.array_equal(d['X'],expected)
 sourcechecks.append(dict(artifact=label,n=len(d['y']),source_id_app_day_ppi_exact=True))
for origin in m['origin_records']:
 if origin['status']!='eligible_frozen':continue
 oid=origin['id'];bb={}
 for spec in origin['banks']:
  d=load(HERE/spec['path']);source_check(spec['path'],d);assert len(np.unique(d['id']))==len(d['id'])and len(np.unique(keys(d['X'])))==len(d['id']);bb[spec['arm'],spec['seed']]=d;banks[oid,spec['arm']+'_s'+str(spec['seed'])]=d
 for seed in p['seeds']:
  full=bb['R100',seed];short=bb['R75-only',seed];replay=bb['R75+old',seed];assert len(full['y'])==len(replay['y'])==3847 and len(short['y'])==2885
  assert np.bincount(full['y'],minlength=20).tolist()==p['quota']and np.bincount(replay['y'],minlength=20).tolist()==p['quota']
  replay_recent=replay['id'][(replay['day']>=origin['recent'][0])&(replay['day']<=origin['recent'][1])];assert np.array_equal(np.sort(short['id']),np.sort(replay_recent))and set(short['id'])<=set(full['id'])
  assert np.all((full['day']>=origin['recent'][0])&(full['day']<=origin['recent'][1]));assert np.all(((replay['day']>=origin['recent'][0])&(replay['day']<=origin['recent'][1]))|((replay['day']>=origin['old'][0])&(replay['day']<=origin['old'][1])))
  bankchecks.append(dict(origin=oid,seed=seed,fixed_counts=True,recent_ids_identical_between_R75_arms=True,R75_recent_subset_of_R100=True,asof_source_periods=True))
 union_ids=np.unique(np.concatenate([d['id']for d in bb.values()]));union_keys=np.unique(np.concatenate([keys(d['X'])for d in bb.values()]))
 for qname,spec in origin['queries'].items():
  q=load(HERE/spec['path']);source_check(spec['path'],q);assert not len(np.intersect1d(union_ids,q['id']))and not len(np.intersect1d(union_keys,keys(q['X'])))
  selected=load(OUT/'queries'/oid/f'{qname}_selection_ids.npz');assert len(selected['sampled_id'])==min(20000,origin['query_sampling_before_support']['old'if qname=='old_retention'else'future']['raw_rows']);assert np.array_equal(selected['retained_id'],q['id'])and set(q['id'])<=set(selected['sampled_id'])
  populations[oid,qname]=q
metricchecks=[];maximum=0.
with threadpool_limits(limits=1):
 for r in s['records']:
  file=OUT/'predictions'/r['origin']/r['query']/r['bank']/'predictions.npz';assert sha(file)==r['predictions_sha256'];d=load(file);q=populations[r['origin'],r['query']];b=banks[r['origin'],r['bank']]
  assert np.array_equal(d['id'],q['id'])and np.array_equal(d['y'],q['y'])and np.array_equal(d['day'],q['day']);j=np.searchsorted(b['id'],d['nearest_support_id']);assert np.array_equal(b['id'][j],d['nearest_support_id'])and np.array_equal(b['y'][j],d['predicted_label'])
  count=np.bincount(q['y'],minlength=20);w=1/count[q['y']]
  for metric,weight in [('macro_f1',None),('uniform_macro_f1',w)]:
   value=f1_score(q['y'],d['predicted_label'],labels=np.arange(20),average='macro',sample_weight=weight,zero_division=0);maximum=max(maximum,abs(value-r[metric]));assert abs(value-r[metric])<1e-10
  metricchecks.append(dict(origin=r['origin'],query=r['query'],bank=r['bank'],n=r['n'],source_and_neighbor_labels_exact=True,independent_metrics=True))
# No query embedding or whole-month feature archive was written.
assert not list(OUT.rglob('*.npy'))
support_feature_checks=[]
for file in (OUT/'support_features').glob('*.npz'):
 d=load(file);assert d['features'].shape==(len(d['id']),448)and len(d['id'])<=9618 and np.allclose(np.linalg.norm(d['features'],axis=1),1,atol=1e-5);support_feature_checks.append(dict(path=str(file.relative_to(OUT)),rows=len(d['id']),sha256=sha(file)))
assert (OUT/'manifest.json').stat().st_mtime_ns<=(OUT/'execution_protocol.json').stat().st_mtime_ns
result=dict(passed=True,protocol_sha256=sha(OUT/'protocol.json'),manifest_sha256=sha(OUT/'manifest.json'),summary_sha256=sha(OUT/'summary.json'),readout_records_verified=len(metricchecks),max_metric_absolute_error=float(maximum),source_checks=sourcechecks,bank_checks=bankchecks,metric_checks=metricchecks,support_feature_checks=support_feature_checks,no_query_or_whole_month_feature_files=True,manifest_frozen_before_execution=True)
(OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');status=read(OUT/'status.json');status.update(verification_passed=True,verification_sha256=sha(OUT/'verification.json'));(OUT/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(dict(passed=True,readouts=len(metricchecks),max_metric_error=float(maximum),source_artifacts=len(sourcechecks),support_feature_rows=[r['rows']for r in support_feature_checks])))

"""Independent bank membership, heldout exclusion, stored metrics and gate audit."""
from pathlib import Path
import json,hashlib
import numpy as np
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
BASE=Path(__file__).resolve().parent;HERE=BASE.parent;ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p,fields=None):
 with np.load(p,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
def keys(x):return np.ascontiguousarray(x,dtype='<i4').reshape(len(x),90).view('V360').ravel()
p=read(BASE/'protocol.json');s=read(BASE/'summary.json');a=read(BASE/'support_audit.json');selection=read(BASE/'selection.json');assert p['code_sha256']==sha(HERE/'frozen_replay.py')
sources={}
for name,spec in p['populations'].items():
 path=(HERE if spec['source_root']=='HERE'else ROOT)/spec['source'];assert sha(path)==spec.get('source_sha256',spec.get('sha256'));sources[name]=load(path,['id','y'])
banks={};bankchecks=[]
for name,b in a['banks'].items():
 file=BASE/b['support_file'];assert sha(file)==b['support_sha256'];d=load(file);assert len(d['id'])==3847 and len(np.unique(d['id']))==3847 and np.bincount(d['y'],minlength=20).tolist()==p['support_policy']['class_counts']
 src={period:load(HERE/p['support_sources'][f'e2_{period}_s{b["seed"]}']['source'],['id','y','X'])for period in ['january','march']}
 ids=np.concatenate([src['january']['id'][d['january_source_rows']],src['march']['id'][d['march_source_rows']]])
 y=np.concatenate([src['january']['y'][d['january_source_rows']],src['march']['y'][d['march_source_rows']]])
 xx=np.concatenate([src['january']['X'][d['january_source_rows']],src['march']['X'][d['march_source_rows']]])
 order=np.argsort(ids);assert np.array_equal(ids[order],d['id'])and np.array_equal(y[order],d['y'])and len(np.unique(keys(xx)))==3847
 for dev in ['february_validation','march_late_validation']:
  spec=p['populations'][dev];path=(HERE if spec['source_root']=='HERE'else ROOT)/spec['source']
  with np.load(path,allow_pickle=False)as v:assert not len(np.intersect1d(ids,v['id']))and not len(np.intersect1d(keys(xx),keys(v['X'])))
 banks[name]=d;bankchecks.append(dict(bank=name,counts_correct=True,original_pool_id_label_match=True,unique_ppi=True,both_dev_id_ppi_overlap=0))
metricchecks=[];maxerr=0.
with threadpool_limits(limits=1):
 for r in s['records']:
  f=BASE/'predictions'/r['bank']/r['population']/'predictions.npz';assert sha(f)==r['predictions_sha256'];d=load(f);src=sources[r['population']];b=banks[r['bank']]
  assert np.array_equal(src['id'],d['id'])and np.array_equal(src['y'],d['y'])
  j=np.searchsorted(b['id'],d['nearest_support_id']);assert np.array_equal(b['id'][j],d['nearest_support_id'])and np.array_equal(b['y'][j],d['predicted_label'])
  weights=1/np.bincount(d['y'],minlength=20)[d['y']]
  for metric,w in [('macro_f1',None),('uniform_macro_f1',weights)]:
   value=f1_score(d['y'],d['predicted_label'],labels=np.arange(20),average='macro',sample_weight=w);maxerr=max(maxerr,abs(value-r[metric]));assert abs(value-r[metric])<1e-10
  metricchecks.append(dict(bank=r['bank'],population=r['population'],n=len(d['y']),source_order_match=True,neighbor_bank_label_match=True,independent_f1_match=True))
choices=[]
for seed in p['seeds']:
 march={r['ratio']:r['uniform_macro_f1']for r in s['records']if r['seed']==seed and r['population']=='march_late_validation'};feb={r['ratio']:r['uniform_macro_f1']for r in s['records']if r['seed']==seed and r['population']=='february_validation'}
 eligible=[ratio for ratio in p['ratios']if march[ratio]>=march[1.]-.02-1e-12];winner=max(eligible,key=lambda x:(feb[x],x));old=next(r for r in selection['records']if r['seed']==seed);assert winner==old['selected_ratio']and eligible==old['eligible_ratios'];choices.append(dict(seed=seed,eligible=eligible,selected=winner))
future_files=[BASE/'predictions'/r['bank']/r['population']/'metrics.json'for r in s['records']if r['population']in['202501','202504','202505']]
assert (BASE/'selection.json').stat().st_mtime_ns<=min(f.stat().st_mtime_ns for f in future_files)
result=dict(passed=True,protocol_sha256=sha(BASE/'protocol.json'),summary_sha256=sha(BASE/'summary.json'),records_verified=len(metricchecks),max_metric_error=float(maxerr),bank_checks=bankchecks,metric_checks=metricchecks,gate_checks=choices,current_selection_file_precedes_all_current_future_metrics=True,scope='Old E4 future results were already known and generated this hypothesis; timestamp check establishes only this run used dev gate before its fixed future readout.')
(BASE/'verification.json').write_text(json.dumps(result,indent=2)+'\n');status=read(BASE/'status.json');status.update(verification_passed=True,verification_sha256=sha(BASE/'verification.json'));(BASE/'status.json').write_text(json.dumps(status,indent=2)+'\n');print(json.dumps(dict(passed=True,records=len(metricchecks),max_metric_error=float(maxerr),gate=choices)))

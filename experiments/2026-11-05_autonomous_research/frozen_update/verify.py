"""Independent saved prediction metrics and small float64 distance reference."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
from sklearn.metrics import f1_score,accuracy_score
R=Path(__file__).resolve().parents[3];BASE=Path(__file__).resolve().parent;HERE=BASE.parent
p=json.loads((BASE/'protocol.json').read_text());summary=json.loads((BASE/'summary.json').read_text())
def sha(path):
 with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(path,fields=None):
 with np.load(path,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
assert summary['protocol_sha256']==sha(BASE/'protocol.json')
for name,expected in p['code_sha256'].items():assert sha(R/name)==expected,name
sources={};checks=[];maximum=0.
for name,spec in p['populations'].items():
 path=(HERE if spec['source_root']=='HERE'else R)/spec['source'];assert sha(path)==spec['sha256'];sources[name]=load(path,['id','y'])
for r in summary['records']:
 path=BASE/'predictions'/r['support']/r['population']/r['method']/'predictions.npz';assert sha(path)==r['predictions_sha256'];d=load(path);s=sources[r['population']]
 assert np.array_equal(d['id'],s['id'])and np.array_equal(d['y'],s['y'])
 y,pred=d['y'],d['predicted_label'];weights=1/np.bincount(y,minlength=20)[y]
 values=dict(macro_f1=f1_score(y,pred,labels=np.arange(20),average='macro'),uniform_macro_f1=f1_score(y,pred,labels=np.arange(20),average='macro',sample_weight=weights),accuracy=accuracy_score(y,pred))
 for k,v in values.items():maximum=max(maximum,abs(float(v)-r[k]));assert abs(float(v)-r[k])<1e-10,(r['support'],r['population'],k,v,r[k])
 if r['method']=='1nn':
  tr=load(HERE/p['support'][r['support']]['source'],['id','y']);order=np.argsort(tr['id']);ix=np.searchsorted(tr['id'][order],d['nearest_support_id']);assert np.array_equal(tr['id'][order][ix],d['nearest_support_id']);assert np.array_equal(tr['y'][order][ix],pred)
 checks.append(dict(support=r['support'],population=r['population'],method=r['method'],rows=len(y),saved_metric_recalculation=True))
# Fixed32 March validation queries: independently recompute cosine in float64.
q=np.asarray(np.load(BASE/'features/query_march_late_validation.npy',mmap_mode='r')[:32],dtype='f8');distance=[]
for name,spec in p['support'].items():
 tr=load(HERE/spec['source'],['id','y']);order=np.argsort(tr['id'],kind='stable');s=np.asarray(np.load(BASE/f'features/{name}.npy',mmap_mode='r')[order],dtype='f8')
 scores=q@s.T;ix=scores.argmax(1);old=load(BASE/f'predictions/{name}/march_late_validation/1nn/predictions.npz')
 pred=tr['y'][order][ix];agreement=float(np.mean(pred==old['predicted_label'][:32]));near_agreement=float(np.mean(tr['id'][order][ix]==old['nearest_support_id'][:32]))
 margin=np.sort(scores,axis=1)[:,-1]-np.sort(scores,axis=1)[:,-2]
 distance.append(dict(support=name,queries=32,float64_label_agreement=agreement,float64_neighbor_agreement=near_agreement,minimum_float64_top2_margin=float(margin.min())))
 assert agreement==1.,distance[-1]
r=dict(passed=True,protocol_sha256=sha(BASE/'protocol.json'),summary_sha256=sha(BASE/'summary.json'),verification_code_sha256=sha(Path(__file__)),recomputed_records=len(checks),max_metric_absolute_error=maximum,metric_engine='Independent sklearn f1_score, inverse-true-class sample weights for uniform-prior F1; full source-ID/y order checks',records=checks,distance_reference=distance)
(BASE/'verification.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r[k]for k in ['passed','recomputed_records','max_metric_absolute_error']}));print(json.dumps(distance))

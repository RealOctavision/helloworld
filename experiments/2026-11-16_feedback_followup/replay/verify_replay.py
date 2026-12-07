from pathlib import Path
import json,time,platform,hashlib
import numpy as np,torch
from server import Replay,OLD,BUNDLE
r=Replay();src=r.source();lat={'early':[],'final':[]};expected={
 'early':r.early.predict(r.x),'final':r.final.predict(r.x,r.s)}
assert all(len(f['packets'][0])==3 for f in src['flows'])
for f in src['flows']:
 k=f['id'];n=len(f['packets'])
 for j,p in enumerate(f['packets']):
  out=r.process(dict(id=k,kind='packet',seq=j,packet=p))
  assert 'truth' not in out and 'final' not in out
  if j<29:assert 'early' not in out
  if 'early_compute_ms' in out:lat['early'].append(out['early_compute_ms'])
 try:r.process(dict(id=k,kind='packet',seq=0,packet=f['packets'][0]));raise AssertionError('Duplicate accepted')
 except ValueError:pass
 out=r.process(dict(id=k,kind='end',stats=f['stats']))
 if 'early_compute_ms' in out:lat['early'].append(out['early_compute_ms'])
 lat['final'].append(out['final_compute_ms'])
 assert r.states[k]['early']==int(expected['early'][k]) and r.states[k]['final']==int(expected['final'][k])
 try:r.process(dict(id=k,kind='end',stats=f['stats']));raise AssertionError('Duplicate end accepted')
 except ValueError:pass
# Warmup and 100 interleaved calls, independent of the event-loop smoke timings.
for _ in range(10):r.early.predict(r.x[:1]);r.final.predict(r.x[:1],r.s[:1])
steady={'early':[],'final':[]}
for rep in range(100):
 i=rep%64
 for kind in (['early','final'] if rep%2==0 else ['final','early']):
  t=time.perf_counter_ns();model=r.early if kind=='early' else r.final
  model.predict(r.x[i:i+1],r.s[i:i+1] if kind=='final' else None)
  steady[kind].append((time.perf_counter_ns()-t)/1e6)
result=dict(flows=64,packet_events=sum(len(f['packets']) for f in src['flows']),
 source='first64 of the previously verified 4096-row M confirmation sample; not a performance estimate',
 incremental_batch_prediction_parity=True,full_stats_passed_to_classifier_only_at_end=True,truth_only_returned_at_end=True,
 duplicate_and_out_of_order_rejected=True,torch_version=torch.__version__,xgboost_version=__import__('xgboost').__version__,
 platform=platform.platform(),threads=torch.get_num_threads(),warmup=10,repeats=100,batch=1,
 timing_scope='input validation/conversion, features, model, bias; excludes collection, wait, HTTP, queue and file loading',
 steady_ms={k:dict(p50=float(np.median(v)),p95=float(np.quantile(v,.95)),p99=float(np.quantile(v,.99))) for k,v in steady.items()},
 manifest_sha256=hashlib.file_digest((BUNDLE/'manifest.json').open('rb'),'sha256').hexdigest())
p=Path(__file__).resolve().parent/'verification.json';p.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))

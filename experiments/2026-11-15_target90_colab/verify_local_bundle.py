"""Fresh-process bundle parity, CPU portability and timing invariance."""
from pathlib import Path
import sys,time,json
import numpy as np,torch
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'model_bundle'))
from inference_api import Predictor
assert (r/'final_complete.json').exists();torch.set_num_threads(2)
x=np.array(np.load(r/'confirmation/X.npy',mmap_mode='r')[:8192],dtype='f4');s=np.array(np.load(r/'confirmation/flowstats37.npy',mmap_mode='r')[:8192],dtype='f4');results={}
for tag in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']:
    m=Predictor(tag,device='mps',bundle=r/'model_bundle');expected=np.load(r/'final_test/confirmation'/tag/'predictions.npy',mmap_mode='r')[:len(x)]
    pred=m.predict(x,s);assert np.array_equal(pred,expected),(tag,int((pred!=expected).sum()))
    invariant=None
    if tag.endswith('no_ipt'):
        xx=x[:1024].copy();ss=s[:1024].copy();rng=np.random.default_rng(7515);xx[:,0]=rng.uniform(0,65000,xx[:,0].shape);ss[:,20:]=ss[:,20:]*71+rng.uniform(0,100,ss[:,20:].shape)
        assert np.array_equal(m.predict(xx,ss),m.predict(x[:1024],s[:1024]));invariant=True
    for _ in range(5):m.predict(x[:1],s[:1])
    times=[]
    for _ in range(30):
        torch.mps.synchronize();t=time.perf_counter();m.predict(x[:1],s[:1]);torch.mps.synchronize();times.append((time.perf_counter()-t)*1000)
    torch.mps.synchronize();t=time.perf_counter();m.predict(x,s);torch.mps.synchronize();elapsed=time.perf_counter()-t
    rec=m.record;results[tag]=dict(exact_prediction_parity_rows=len(x),no_timing_invariance=invariant,batch1_median_ms=float(np.median(times)),batch1_p95_ms=float(np.quantile(times,.95)),batch8192_rows_per_second=len(x)/elapsed,checkpoint_bytes=(r/'model_bundle'/rec['checkpoint']).stat().st_size,device='Apple MPS neural inference; XGBoost CPU',note='inference only; observation delay excluded; isolated after all evaluation workers finish')
    cpu=Predictor(tag,device='cpu',bundle=r/'model_bundle');cp=cpu.predict(x[:1024],s[:1024]);agreement=float((cp==expected[:1024]).mean());assert agreement>=.999,(tag,'CPU mismatch',agreement)
    results[tag]['cpu_smoke_rows']=1024;results[tag]['cpu_mps_prediction_agreement']=agreement
    print('BUNDLE_VERIFIED',tag,json.dumps(results[tag]),flush=True);del m,cpu;torch.mps.empty_cache()
(r/'bundle_verification.json').write_text(json.dumps(results,indent=2)+'\n')

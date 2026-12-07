"""Before test scoring, check frozen inference across CUDA and local devices."""
from pathlib import Path
import sys,json,time
import numpy as np,torch
r=Path(__file__).resolve().parent;sys.path.insert(0,str(r/'model_bundle'))
from inference_api import Predictor
torch.set_num_threads(4)
ix=np.load(r/'data/selection_indices.npy');x=np.load(r/'data/X.npy',mmap_mode='r');s=np.load(r/'data/flowstats37.npy',mmap_mode='r')
f=json.loads((r/'frozen_final.json').read_text());result={}
for rec in f['candidates'][:4]:
    tag=rec['tag'];device='mps';m=Predictor(tag,device=device,bundle=r/'model_bundle')
    n=8192;rows=ix[:n];t=time.monotonic();pred=m.predict(np.array(x[rows]),np.array(s[rows]));elapsed=time.monotonic()-t
    expected=np.load(r/Path(rec['bias_file']).parent/'length_results/predictions.npy',mmap_mode='r')[:n]
    agreement=float((pred==expected).mean());v=dict(device=device,rows=n,cuda_validation_prediction_agreement=agreement,seconds=elapsed,rows_per_second=n/elapsed)
    assert agreement>=.999,(tag,v);result[tag]=v;print('LOCAL_VALIDATION_PARITY',tag,json.dumps(v),flush=True)
    del m
    if torch.backends.mps.is_available():torch.mps.empty_cache()
(r/'local_validation_parity.json').write_text(json.dumps(result,indent=2)+'\n')

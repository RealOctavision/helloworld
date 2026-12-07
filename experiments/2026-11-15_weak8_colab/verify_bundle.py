"""Read-only local inference parity and no-IPT counterfactual checks."""
from pathlib import Path
import sys,json,time,platform
import numpy as np,torch
H=Path(__file__).resolve().parent;B=H/'model_bundle';P=H.parent/'2026-11-15_target90_colab'
sys.path.insert(0,str(B))
from inference_api import Predictor
torch.set_num_threads(4);torch.backends.nnpack.set_flags(False)
def main():
    spec=json.loads((B/'manifest.json').read_text());sample=np.load(H/'confirmation_input_sample.npz');x=sample['X'];s=sample['s'];q=sample['q'];ids=sample['id'];n=len(x);e=sample['e']
    assert np.array_equal(ids,np.load(H/'data/confirmation/id.npy',mmap_mode='r')[:n])
    rng=np.random.default_rng(1016);changed_x=x[:1024].copy();changed_x[:,0]=rng.integers(0,65001,size=changed_x[:,0].shape)*(changed_x[:,1]!=0)
    changed_s=s[:1024].copy();changed_s[:,20:]=rng.uniform(0,100000,size=changed_s[:,20:].shape)
    rows=[]
    for track in spec['models']:
        for version in ['new','legacy']:
            m=Predictor(track,device='cpu',version=version);m.predict(x[:8],s[:8],quic_metadata=q[:8],quic_packets=e[:8]);start=time.monotonic();p=m.predict(x,s,quic_metadata=q,quic_packets=e);elapsed=time.monotonic()-start
            folder=H/'evaluation/confirmation'/track if version=='new' else H/'legacy/confirmation'/track
            expected=np.load(folder/'predictions.npy',mmap_mode='r')[:n];mismatch=np.flatnonzero(p!=expected)
            row=dict(track=track,version=version,rows=n,reference_agreement=float((p==expected).mean()),mismatches=len(mismatch),mismatch_offsets=mismatch.tolist(),cpu_seconds=elapsed,flows_per_second=n/elapsed)
            m.predict(x[:1],s[:1],quic_metadata=q[:1],quic_packets=e[:1]);latencies=[]
            for i in range(32):
                start=time.perf_counter();m.predict(x[i:i+1],s[i:i+1],quic_metadata=q[i:i+1],quic_packets=e[i:i+1]);latencies.append(1000*(time.perf_counter()-start))
            row.update(single_flow_cpu_median_ms=float(np.median(latencies)),single_flow_cpu_p95_ms=float(np.quantile(latencies,.95)),single_flow_repetitions=32)
            if track.endswith('no_ipt'):
                alt=m.predict(changed_x,changed_s,quic_metadata=q[:1024],quic_packets=e[:1024]);row['no_ipt_counterfactual_exact']=bool(np.array_equal(alt,p[:1024]));assert row['no_ipt_counterfactual_exact']
            rows.append(row);print('BUNDLE_CHECK',json.dumps(row),flush=True);del m
    result=dict(rows=rows,device='cpu',platform=platform.platform(),torch=torch.__version__,data='first4096 fixed M novel-pattern confirmation rows, exact IDs/PPI/flowstats matched to local public source; no fitting',note='CPU versus recovered Colab GPU predictions; investigate any prediction mismatch before release. Timing is a local batch measurement, not end-to-end network latency.')
    (H/'bundle_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    assert all(r['mismatches']==0 for r in rows),'Inspect CPU/GPU parity differences; do not silently claim exact parity'
    print('BUNDLE_VERIFICATION_COMPLETE',flush=True)
if __name__=='__main__':main()

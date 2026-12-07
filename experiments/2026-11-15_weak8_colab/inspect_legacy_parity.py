"""Diagnose one baseline CPU/GPU boundary difference without altering models."""
from pathlib import Path
import sys,json,numpy as np,torch
H=Path(__file__).resolve().parent
original='--original' in sys.argv
B=H.parent/'2026-11-15_target90_colab/model_bundle' if original else H/'model_bundle'
sys.path.insert(0,str(B))
from inference_api import Predictor
torch.set_num_threads(4);torch.backends.nnpack.set_flags(False)
data=np.load(H/'confirmation_input_sample.npz');x=data['X'];s=data['s'];offset=3560
m=Predictor('whole_flow_with_ipt',device='cpu') if original else Predictor('whole_flow_with_ipt',device='cpu',version='legacy')
pred=m.predict(x,s);expected=np.load(H/'legacy/confirmation/whole_flow_with_ipt/predictions.npy',mmap_mode='r')[:len(x)]
base=m if original else m.legacy
b=np.array(base.bias['bias']);group=np.searchsorted(base.bias['length_boundaries'],(x[offset,1]!=0).sum())
with torch.inference_mode():
    z=base.model(torch.as_tensor(x.astype('f4')),torch.as_tensor(s.astype('f4'))).numpy()[offset]+b[group]
    single=base.model(torch.as_tensor(x[offset:offset+1].astype('f4')),torch.as_tensor(s[offset:offset+1].astype('f4'))).numpy()[0]+b[group]
rank=np.argsort(-z)[:5]
out=dict(original_bundle=original,rows=len(x),mismatch_offsets=np.flatnonzero(pred!=expected).tolist(),offset=offset,cpu_class=base.classes[int(pred[offset])],saved_gpu_class=base.classes[int(expected[offset])],cpu_top5=[dict(service=base.classes[int(i)],score=float(z[i])) for i in rank],cpu_top2_margin=float(z[rank[0]]-z[rank[1]]),single_row_class=base.classes[int(single.argmax())],single_top2_margin=float(np.sort(single)[-1]-np.sort(single)[-2]),note='Fixed baseline CPU logits; no GPU logits preserved after session termination. No fitting or prediction changes.')
(H/('legacy_parity_original.json' if original else 'legacy_parity_current.json')).write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

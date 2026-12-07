"""Replay fixed rows through the deployed model and check its saved full-test labels."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
B=H.parent/"2026-11-15_weak8_colab/model_bundle"
sys.path.insert(0,str(B))
from inference_api import Predictor
from core import setup
setup(3)
p=H.parent/"2026-11-18_report_followup/remote"
x,s,y=[np.load(p/"fresh"/(k+".npy"),mmap_mode="r") for k in ["X","s","y"]]
saved=p/"fresh_results/always.npy"
ref=np.load(saved);rng=np.random.default_rng(181126)
ix=np.unique(np.r_[rng.choice(len(y),4096,replace=False),
                  np.concatenate([rng.choice(np.flatnonzero(y==c),32,replace=False) for c in range(53)])])
model=Predictor("whole_flow_with_ipt",device="cpu")
q=model.predict(x[ix],s[ix]);agree=int((q==ref[ix]).sum())
assert agree==len(ix),(agree,len(ix))
cm=np.bincount(y.astype("i8")*53+ref,minlength=53**2).reshape(53,53)
score=(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))).mean()
with saved.open("rb") as f:sha=hashlib.file_digest(f,"sha256").hexdigest()
official=json.loads((p/"fresh_results/complete.json").read_text())
assert sha==official["prediction_sha256"]["always"] and abs(score-official["models"]["always"]["macro_f1"])<1e-12
record=dict(rows=len(y),recomputed_macro_f1=score,track="whole_flow_with_ipt",version=model.version,
            compared=len(ix),agreement=agree,seed=181126,included_classes=int(len(np.unique(y[ix]))),
            selection="4096 uniform rows plus 32 per class; duplicate indices collapsed",predictions_sha256=sha)
(H/"team_parity.json").write_text(json.dumps(record,indent=2))
print(record,flush=True)

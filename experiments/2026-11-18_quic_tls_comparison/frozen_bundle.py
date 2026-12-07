"""Evaluate the exact original deployable QUIC weights on TLS without retraining."""
import json,sys
from pathlib import Path
import numpy as np
import torch
here=Path(__file__).resolve().parent
bundle=here.parent/"2026-11-15_weak8_colab/model_bundle"
sys.path.insert(0,str(bundle))
from inference_api import Predictor
torch.set_num_threads(2)
with np.load(here/"tls/test.npz") as z:x,s,y=z["x"],z["s"],z["y"]
tnames=json.loads((here/"tls/classes.json").read_text())
for kind in ("first30_no_ipt","whole_flow_with_ipt"):
    m=Predictor(kind)
    p=m.predict(x,s);np.save(here/"tls"/f"deployed_{kind}.npy",p)
    common=sorted(set(m.classes)&set(tnames))
    k=np.isin(y,[tnames.index(n) for n in common])
    print(kind,len(common),int(k.sum()),np.mean(np.array(m.classes)[p[k]]==np.array(tnames)[y[k]]),flush=True)

"""Record process peak RSS from imports through first 128-flow batch in fresh processes."""
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent

def peak_mb():
    # Darwin reports bytes and Linux reports KiB.
    unit=1 if platform.system()=="Darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*unit/1e6

def measure(name):
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.backends.nnpack.set_flags(False)
    src=HERE.parent/"2026-11-18_final_headtohead/test"
    x,s,e=[np.load(src/(k+".npy"),mmap_mode="r")[:128].copy() for k in ("X","s","extra")]
    start=peak_mb()
    if name=="original":
        sys.path.insert(0,str(HERE.parent/"2026-11-15_weak8_colab/model_bundle"))
        from inference_api import Predictor
        model=Predictor("whole_flow_with_ipt",version="new")
    elif name=="rerank":
        from classify import ApplicationClassifier
        model=ApplicationClassifier()
    else:
        from predict import AppClassifier
        model=AppClassifier(HERE/"deploy"/(name+".quicmodel"))
    loaded=peak_mb()
    pred=model.predict(x,s,e) if name=="rerank" else model.predict(x,s)
    assert len(pred)==128
    print(json.dumps({"peak_after_torch_inputs_mb":start,"peak_after_load_mb":loaded,"peak_through_first_batch_mb":peak_mb()}))

if __name__=="__main__":
    if len(sys.argv)>1:
        measure(sys.argv[1])
    else:
        result={}
        for name in ("original","rerank","accurate","distilled","compact"):
            cp=subprocess.run([sys.executable,"-B",__file__,name],capture_output=True,text=True)
            if cp.returncode:
                raise RuntimeError(cp.stderr)
            result[name]=json.loads(cp.stdout.strip().splitlines()[-1])
        (HERE/"memory.json").write_text(json.dumps(result,indent=2))

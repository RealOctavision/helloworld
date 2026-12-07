"""Restore raw LightGBM margins from the saved model without float16 overflow."""
import time,sys
import numpy as np
import lightgbm as lgb
from benchmark import HERE,load
from features import stats69,packet_features
for protocol in ("quic","tls"):
    for scope in ("stats","packet","all"):
        root=HERE/protocol/("lgb_"+scope)
        while not (root/"metrics.json").exists():time.sleep(4)
        m=lgb.Booster(model_file=str(root/"weights.txt"))
        for key in ("val","test"):
            path=root/f"{key}_logits.npy"
            z=np.load(path,mmap_mode="r")
            if np.isfinite(z).all():continue
            d=load(protocol,key); s=stats69(d["s"],"with_ipt")
            if scope!="stats":
                px=packet_features(d["x"],"with_ipt");s=px if scope=="packet" else np.column_stack([px,s])
            x=m.predict(s,num_threads=3,raw_score=True).astype("f4")
            assert np.isfinite(x).all()
            import os
            tmp=path.with_name("restored.npy");np.save(tmp,x);os.replace(tmp,path)
            print(protocol,scope,key,np.abs(x).max(),flush=True)

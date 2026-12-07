"""Matched test of three teacher choices on one compressed CNN architecture."""
import json
import numpy as np
import torch
from models import DATA, HERE, setup
from export import stats
from rank_student import StudentHead, student_features
from predict import AppClassifier
from full_eval import summarize


@torch.inference_mode()
def run():
    setup(2)
    sample = HERE / "cache/test"
    ids = np.load(sample / "ix.npy")
    y, day = (np.load(sample / (k+".npy")) for k in ("y","day"))
    xx, ss = (np.load(DATA / "test" / (k+".npy"), mmap_mode="r") for k in ("X","s"))
    base = AppClassifier(HERE/"deploy/accurate.quicmodel")
    records = {k:torch.load(HERE/"runs"/f"rank_student_{k}.pt",weights_only=True,map_location="cpu") for k in ("original","mixed","rerank")}
    nets = {}
    for k, ck in records.items():
        net = StudentHead()
        state = ck["state"]
        # Same per-output-channel storage/dequantization as the standalone package.
        for name,w in state.items():
            if name.endswith(".weight") and w.ndim>=2:
                scale=w.abs().amax(1,keepdim=True).clamp_min(1.27e-10)/127
                state[name]=(w/scale).round().clamp(-127,127)*scale
        net.load_state_dict(state)
        nets[k]=net.eval()
    p = {k:[] for k in (*nets,"baseline")}
    deployed=AppClassifier(HERE/"deploy/distilled.quicmodel")
    for start in range(0,len(ids),512):
        use=ids[start:start+512]
        x=torch.from_numpy(xx[use].astype("f4"))
        s=torch.from_numpy(ss[use].astype("f4"))
        b=base.net(x,s)
        f=student_features(x,stats(s),b)
        p["baseline"].append(b.argmax(1).numpy())
        for k,net in nets.items():
            opt=records[k]["arms"]["accuracy"]
            out=b+opt["mix"]*net(f)-opt["alpha"]*records[k]["lp"]
            p[k].append(out.argmax(1).numpy())
        if start%16384==0:
            assert np.array_equal(p["rerank"][-1],deployed.predict(x.numpy(),s.numpy()))
    p={k:np.concatenate(v) for k,v in p.items()}
    result={k:summarize(y,day,v,p["baseline"]) for k,v in p.items()}
    result["rerank_vs_original_teacher"]=summarize(y,day,p["rerank"],p["original"])
    for rec in result.values():rec.pop("per_class_f1")
    (HERE/"rank_student_test.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    run()

"""Run the frozen two-model classifier on raw canonical CESNET flows in this project."""
import argparse
import json
import sys
import joblib
import numpy as np
import torch
from models import DATA, HERE, Predictor, forward_neural, setup, stats69
from branch import tail_features
from full_eval import route
from rerank import candidates, predict as rank, shape_features

sys.path.append(str(DATA))
from v2 import W, mm_cesnet_v2, transform


class ApplicationClassifier:
    def __init__(self, metric="accuracy", method="rerank"):
        if metric not in ("accuracy","macro_f1") or method not in ("rerank","disagreement"):
            raise ValueError("Unknown metric or classification method")
        self.method=method
        self.metric=metric
        self.team = Predictor("whole_flow_with_ipt", version="new")
        self.public = mm_cesnet_v2(num_classes=53, flowstats_input_size=W.value.meta["flowstats_input_size"], ppi_input_channels=3)
        self.public.load_state_dict(torch.load(DATA / "v2/train.pt", weights_only=True, map_location="cpu"))
        self.public.eval()
        config = json.loads((DATA / "v2/frozen.json").read_text())
        self.bounds = config["bounds"]
        self.bias = np.asarray(config["best"]["bias"], dtype="f4")
        if method=="disagreement":
            self.gate = joblib.load(HERE / "runs/disagreement_gate.joblib")
            self.cutoff = json.loads((HERE / "runs/disagreement_lock.json").read_text())["disagreement_gate"][metric]["mix"]
        else:
            grid=json.loads((HERE / "runs/rerank_lock.json").read_text())
            self.variant=max(grid,key=lambda k:grid[k][metric][metric])
            self.ranker,self.refs,self.lp,options=joblib.load(HERE / "runs" / f"rerank_{self.variant}.joblib")
            self.option=options[metric]
        self.classes = self.team.classes

    @torch.inference_mode()
    def components(self,x,s,e):
        neural = forward_neural(self.team.cnn, torch.from_numpy(x.copy()), s).numpy()
        tree = self.team.tree.inplace_predict(stats69(s, "with_ipt"), predict_type="margin")
        length = (x[:, 1] != 0).sum(1)
        bias = self.team.bias[np.searchsorted(self.team.bounds, length)]
        z = ((1 - self.team.weight) * neural + self.team.weight * tree + bias).astype("f4")
        px, pf = transform(x, s, e)
        v = self.public(torch.from_numpy(px), torch.from_numpy(pf)).numpy() + self.bias[np.searchsorted(self.bounds, length)]
        return z,v,(neural + bias).astype("f4")

    @torch.inference_mode()
    def predict(self, ppi, stats, extra):
        ppi, stats, extra = map(np.asarray, (ppi, stats, extra))
        if ppi.shape != (len(ppi), 3, 30) or stats.shape != (len(ppi), 37) or extra.shape != (len(ppi), 6):
            raise ValueError("Expected raw PPI [N,3,30], whole-flow counters [N,37], public-model features [N,6]")
        result = []
        for start in range(0, len(ppi), 512):
            sl = slice(start, start + 512)
            x, s, e = (a[sl].astype("f4", copy=False) for a in (ppi, stats, extra))
            if (not all(np.isfinite(a).all() for a in (x,s,e)) or (s<0).any() or (e<0).any()
                    or not np.isin(x[:,1],[-1,0,1]).all() or (x[:,2]<0).any() or (x[:,2]>1500).any()
                    or (x[:,2]!=np.floor(x[:,2])).any() or (x[:,0]<0).any() or (x[:,0]>65000).any()):
                raise ValueError("Invalid packet metadata or counters")
            z,v,n=self.components(x,s,e)
            if self.method=="disagreement":
                prediction=route(z, v, n, tail_features(x, s), self.gate, self.cutoff)
            else:
                prep=candidates(z,v,n,shape_features(x,s,e),self.refs,self.variant)
                prediction=rank(prep,self.ranker,self.option["mix"],self.option["tilt"],self.lp)
            result.append(prediction)
        return np.concatenate(result) if result else np.empty(0, dtype="i8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="NPZ with X, s and extra")
    parser.add_argument("output", help="Output NPY of class indices")
    parser.add_argument("--metric", choices=["accuracy", "macro_f1"], default="accuracy")
    parser.add_argument("--method", choices=["rerank","disagreement"], default="rerank")
    args = parser.parse_args()
    setup(2)
    model = ApplicationClassifier(args.metric,args.method)
    with np.load(args.input, allow_pickle=False) as batch:
        np.save(args.output, model.predict(batch["X"], batch["s"], batch["extra"]))

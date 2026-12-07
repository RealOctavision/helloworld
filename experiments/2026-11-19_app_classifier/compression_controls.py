"""Separate surrogate architecture and training-target effects on the fixed 170k test sample."""
import json
import torch
import numpy as np
from models import HERE, setup
from forest import ForestStudent, combine
from learn import measure
from full_eval import summarize


def run():
    setup(2)
    results = {}
    preds = {}
    for kind in ("plain", "wide", "bins"):
        ck = torch.load(HERE / "runs" / f"forest_{kind}.pt", weights_only=True, map_location="cpu")
        net = ForestStudent(kind == "bins", wide=kind == "wide").eval()
        net.load_state_dict(ck["state"])
        z, base, y = combine(net, ck["knots"].numpy(), "test")
        p = ck["arms"]["macro_f1"]
        preds[kind] = (base + p["mix"] * (z - base) - p["alpha"] * ck["lp"].numpy()).argmax(1)
        metrics = measure(y, preds[kind])
        results[kind] = {k: metrics[k] for k in ("accuracy", "macro_f1")}
        results[kind]["parameters"] = sum(p.numel() for p in net.parameters())
    days = np.load(HERE / "cache/test/day.npy")
    results["bins_minus_wide"] = summarize(y, days, preds["bins"], preds["wide"])
    results["bins_minus_wide"].pop("per_class_f1")
    (HERE / "compression_controls.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()

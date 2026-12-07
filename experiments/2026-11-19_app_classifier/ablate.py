"""Compare development-locked model variants on the same 170,000 held-out flows."""
import json
import numpy as np
import torch
import finetune
import forest
import learn
import replace
from models import HERE, setup


def scores(y, prediction):
    return {k: v for k, v in learn.measure(y, prediction).items() if k != "class_f1"}


@torch.inference_mode()
def run():
    setup(2)
    runs = HERE / "runs"
    metrics = ("accuracy", "macro_f1")
    d = learn.load("test")
    y = d["y"]
    out = {"original": scores(y, d["z"].argmax(1)), "old_student": scores(y, d["old"].argmax(1))}
    for path in sorted([*runs.glob("teacher_*_811.pt"), *runs.glob("student_*_811.pt")]):
        ck = torch.load(path, weights_only=True, map_location="cpu")
        net = learn.Residual(ck["width"], ck["mode"]).eval()
        net.load_state_dict(ck["weights"])
        z = learn.predict_model(net, d) * ck["scale"] + ck["bias"]
        out[ck["mode"]] = {m: scores(y, (z - ck["arms"][m]["alpha"] * ck["lp"]).argmax(1)) for m in metrics}
    del d
    d = replace.inputs("test")
    out["cnn_no_tree"] = scores(y, d["n"].argmax(1))
    for path in sorted([*runs.glob("neural_*_811.pt"), *runs.glob("full_*_811.pt")]):
        ck = torch.load(path, weights_only=True, map_location="cpu")
        mode = ck["mode"]
        net = replace.MarginHead(ck["width"]).eval()
        net.load_state_dict(ck["state"])
        z = replace.logits(net, d, mode)
        base = d["z" if mode.startswith("full") else "n"]
        out[mode] = {}
        for m, p in ck["arms"].items():
            out[mode][m] = scores(y, (base + p["mix"] * (z - base) - p["alpha"] * ck["lp"]).argmax(1))
    del d
    for kind in ("plain", "bins"):
        ck = torch.load(runs / f"forest_{kind}.pt", weights_only=True, map_location="cpu")
        net = forest.ForestStudent(kind == "bins").eval()
        net.load_state_dict(ck["state"])
        z, base, y = forest.combine(net, ck["knots"].numpy(), "test")
        out["forest_" + kind] = {
            m: scores(y, (base + p["mix"] * (z - base) - p["alpha"] * ck["lp"].numpy()).argmax(1))
            for m, p in ck["arms"].items()
        }
    for size in ("large", "small"):
        x, f, y, _, _ = finetune.arrays("test", size == "small")
        for objective in ("kd", "pair"):
            mode = size + "_" + objective
            out[mode] = {}
            for m in metrics:
                ck = torch.load(runs / f"{mode}_{m}.pt", weights_only=True, map_location="cpu")
                net = finetune.Compact() if size == "small" else finetune.original()
                net.load_state_dict(ck["state"])
                net.eval()
                pred = torch.cat([(net(a, b) - ck["record"]["alpha"] * ck["lp"]).argmax(1)
                                  for a, b in zip(x.split(512), f.split(512))])
                out[mode][m] = scores(y, pred)
        del x, f
    (HERE / "ablation_test.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()

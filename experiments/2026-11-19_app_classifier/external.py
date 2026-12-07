"""Transfer the two packaged packet encoders with the existing UC Davis linear-probe protocol."""
import json
import sys
import numpy as np
import torch
from models import DATA, HERE, old_student, setup
from finetune import original
from predict import AppClassifier

sys.path.append(str(DATA))
import ucd


def run():
    setup(2)
    ucd.OUT = HERE / "external"
    ucd.OUT.mkdir(exist_ok=True)
    x, y, splits, labels = ucd.dataset()
    with np.load(DATA / "ucd/splits.npz") as ref, np.load(ucd.OUT / "splits.npz") as new:
        assert all(np.array_equal(ref[k], new[k]) for k in ref.files)
    out = {}
    for name in ("accurate", "compact"):
        package = AppClassifier(HERE / "deploy" / (name + ".quicmodel"))
        model = original() if name == "accurate" else old_student()
        model.load_state_dict(package.net.cnn.state_dict(), strict=True)
        encoder = model.base if name == "accurate" else model
        encoder.eval()
        with torch.no_grad():
            f = torch.cat([encoder.features(xx) for xx in x.split(128)])
        out[name] = [ucd.probe(f, y, splits, name, seed) for seed in range(3)]
        print(name, [round(row["human"]["f1"], 4) for row in out[name]], flush=True)
    (ucd.OUT / "results.json").write_text(json.dumps(dict(classes=labels, runs=out), indent=2))


if __name__ == "__main__":
    run()

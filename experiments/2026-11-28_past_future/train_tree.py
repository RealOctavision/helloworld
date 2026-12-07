"""Fit the whole-flow statistics tree on the past-only train split (same params/rounds as the runner's train_tree, CPU,
own process so xgboost's OpenMP never shares a process with torch). Output: code/tree_past.ubj
    <venv python> train_tree.py
"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import xgboost as xgb

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H / "code"))
from features import features  # noqa: E402

CODE = Path(sys.argv[2]) if len(sys.argv) > 2 else H / "code"
P = json.loads((CODE / "protocol.json").read_text())
PACKS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("<project>/tmp/past_future/packs")
t0 = time.time()
ys, ss = [], []
for part in P["parts"]:
    if part["split"] != "train":
        continue
    with np.load(PACKS / part["name"]) as z:
        ys.append(z["y"].astype("i8"))
        ss.append(z["s"])
y = np.concatenate(ys)
s = np.concatenate(ss)
f = np.empty((len(y), 69), "f4")
for lo in range(0, len(y), 32768):
    f[lo:lo + 32768] = features(None, s[lo:lo + 32768], "with_ipt", "stats")
del s
w = (len(y) / (53 * np.bincount(y, minlength=53)))[y].astype("f4")
params = dict(P["tree"]["params"], num_class=53, device="cpu", nthread=8)
tr = xgb.QuantileDMatrix(f, label=y, weight=w, max_bin=128, nthread=8)
del f
print("matrix", len(y), round(time.time() - t0), flush=True)
model = xgb.Booster(params, [tr])
for i in range(P["tree"]["rounds"]):
    model.update(tr, i)
    if (i + 1) % 20 == 0:
        print("TREE", i + 1, round(time.time() - t0), flush=True)
model.save_model(CODE / "tree_past.ubj")
(CODE / "tree_past.json").write_text(json.dumps(dict(params=params, rounds=P["tree"]["rounds"], rows=len(y), seconds=round(time.time() - t0)), indent=1))
print("TREE_DONE", round(time.time() - t0), flush=True)

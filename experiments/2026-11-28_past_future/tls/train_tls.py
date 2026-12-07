"""Domain supervision on a second dataset (CESNET-TLS-Year22): CNN base model (same backbone, public init and wide position
head as the QUIC runner's base stage), trained on Jan-Jun 2022; scored on Sep-Dec 2022 (time shift) and on held-out Jan-Jun
days (in period). Arms: wide (service head), domain (TLS SNI groups -> logsumexp per service), random (groups permuted
within each service, seed 2711). Groups: per service, top 25 SNIs with >=20 training rows, rest -> '*other*'.
    <venv python> train_tls.py <data_dir> --arms wide domain random --seeds 811 812 813 --steps 6000"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "code"))
import core  # noqa: E402
BATCH, TOP, MIN = 128, 25, 20
def groups(y, sni, c):
    owner, names, sub = [], [], np.full(len(y), -1)
    for k in range(c):
        rows = np.flatnonzero(y == k); u, inv, n = np.unique(sni[rows], return_inverse=True, return_counts=True)
        gid = np.full(len(u), -1)
        for j in [j for j in np.argsort(-n)[:TOP] if n[j] >= MIN]:
            gid[j] = len(owner); owner.append(k); names.append(u[j].decode(errors="replace"))
        gid[gid == -1] = len(owner); owner.append(k); names.append("*other*")
        sub[rows] = gid[inv]
    return np.array(owner), names, sub
def randomize(sub, owner):
    rng = np.random.default_rng(2711); out = sub.copy()
    for k in np.unique(owner):
        rows = np.flatnonzero(owner[sub] == k); out[rows] = sub[rows][rng.permutation(len(rows))]
    return out
def macro(y, p, c):
    cm = np.bincount(y.astype("i8") * c + p, minlength=c * c).reshape(c, c)
    return float((2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1))).mean())
@torch.inference_mode()
def infer(m, x, dev):
    m.eval(); return np.concatenate([m(x[i:i + 1024].to(dev)).float().cpu().numpy() for i in range(0, len(x), 1024)])
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("data"); ap.add_argument("--arms", nargs="+", default=["wide", "domain", "random"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[811, 812, 813]); ap.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args(); D = Path(a.data); dev = "mps" if torch.backends.mps.is_available() else "cpu"; core.setup(2)
    S = {s: dict(np.load(D / f"{s}.npz")) for s in ("train", "val", "test", "in_period")}
    c = len(json.loads((D / "classes.json").read_text())); core.C = c
    owner, names, sub = groups(S["train"]["y"].astype("i8"), S["train"]["sni"], c)
    (H / "groups_tls.json").write_text(json.dumps(dict(owner=owner.tolist(), names=names, top=TOP, min_rows=MIN), ensure_ascii=False))
    X = {s: torch.from_numpy(S[s]["x"].astype("f4")) for s in S}
    y = S["train"]["y"].astype("i8"); by = [np.flatnonzero(y == k) for k in range(c)]
    prior = np.log((np.bincount(y, minlength=c) + 1) / (len(y) + c))
    for seed in a.seeds:
        for arm in a.arms:
            out = H / "runs" / f"{arm}_{seed}"; out.mkdir(parents=True, exist_ok=True)
            if (out / "metrics.json").exists(): continue
            t0 = time.monotonic()
            core.GROUPS = arm != "wide"; core.OWNER = owner.tolist() if core.GROUPS else None
            g = torch.from_numpy(randomize(sub, owner) if arm == "random" else sub)
            m = core.Classifier(seed, "with_ipt", "position", "public", "train").to(dev)
            opt = torch.optim.AdamW(m.parameters(), lr=4e-4, weight_decay=.01)
            rng = np.random.default_rng(seed); torch.manual_seed(seed); best, hist = -1, []
            for step in range(1, a.steps + 1):
                lab = rng.integers(0, c, BATCH); u = rng.random(BATCH)
                ix = np.array([by[k][int(v * len(by[k]))] for k, v in zip(lab, u)])
                m.train(); opt.param_groups[0]["lr"] = 4e-4 * min(step / 100, 1) * (.01 + .99 * (1 + math.cos(math.pi * step / a.steps)) / 2)
                z = m(X["train"][ix].to(dev)); loss = F.cross_entropy(z, torch.from_numpy(y[ix]).to(dev))
                if core.GROUPS: loss = loss + F.cross_entropy(m.head[-1].groups, g[ix].to(dev))
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 5); opt.step()
                if step % (a.steps // 4) == 0:
                    v = infer(m, X["val"], dev); sc, al = max((macro(S["val"]["y"], (v + q * prior).argmax(1), c), q) for q in (0, .25, .5, .75, 1))
                    hist.append([step, sc, al])
                    if sc > best: best, alpha, sel = sc, al, step; torch.save({k: t.cpu() for k, t in m.state_dict().items()}, out / "weights.pt")
            m.load_state_dict(torch.load(out / "weights.pt", weights_only=True, map_location="cpu"))
            rec = dict(arm=arm, seed=seed, steps=a.steps, selected=sel, alpha=alpha, history=hist, val=best, seconds=round(time.monotonic() - t0))
            for s in ("test", "in_period"):
                p = (infer(m, X[s], dev) + alpha * prior).argmax(1); np.save(out / f"{s}_pred.npy", p.astype("i2"))
                rec[s] = macro(S[s]["y"], p, c)
            (out / "metrics.json").write_text(json.dumps(rec, indent=1)); (out / "weights.pt").unlink()
            print(arm, seed, rec["seconds"], round(rec["val"], 4), round(rec["test"], 4), round(rec["in_period"], 4), flush=True)
if __name__ == "__main__":
    main()

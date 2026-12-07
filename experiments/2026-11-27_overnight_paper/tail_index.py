"""Tail heaviness of per-flow bytes (Hill estimator on the top 1% / 0.1%) and how much of the share error the
misattributed-bytes bound explains. Descriptive only."""
import json
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
EXP = HERE.parent
R = EXP / "2026-11-18_report_followup/remote"

def hill(b, frac):
    x = np.sort(b)[::-1]
    k = max(10, int(len(x) * frac))
    return float(1.0 / np.mean(np.log(x[:k] / x[k])))

out = {}
b = np.load(R / "fresh/bytes.npy").astype("f8"); y = np.load(R / "fresh/y.npy"); mon = np.load(R / "fresh/month.npy")
p = np.load(EXP / "2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy").astype(np.int64)
rows = []
for m in np.unique(mon):
    t = mon == m; bb, yy, pp = b[t], y[t], p[t]; T = bb.sum()
    tv = 50 * np.abs(np.bincount(pp, bb, 53) - np.bincount(yy, bb, 53)).sum() / T
    mis = 100 * bb[pp != yy].sum() / T
    rows.append(dict(month=int(m), hill_1pct=hill(bb, .01), hill_01pct=hill(bb, .001), top1pct_share=float(np.sort(bb)[::-1][:len(bb)//100].sum() / T),
                     tv_pp=float(tv), misattributed_pp=float(mis)))
out["fresh"] = rows
E = HERE / "ext"
with np.load(E / "tls_test.npz") as z: tb = z["b"].astype("f8")
with np.load(E / "ucd.npz") as z: ub = z["b"].astype("f8")
out["tls_hill_1pct"] = hill(tb, .01); out["ucd_hill_1pct"] = hill(ub, .01)
(HERE / "tail_index.json").write_text(json.dumps(out, indent=1) + "\n")
a = np.array([[r["hill_1pct"], r["hill_01pct"], r["top1pct_share"], r["tv_pp"], r["misattributed_pp"]] for r in rows])
print("fresh months: Hill(top1%%) median %.2f [%.2f-%.2f], Hill(top0.1%%) median %.2f, top1%% share %.2f" % (np.median(a[:,0]), a[:,0].min(), a[:,0].max(), np.median(a[:,1]), np.median(a[:,2])))
print("TV/misattributed ratio median %.2f (TV %.2f, misattributed %.2f)" % (np.median(a[:,3]/a[:,4]), a[:,3].mean(), a[:,4].mean()))
print("TLS Hill %.2f, UCD Hill %.2f" % (out["tls_hill_1pct"], out["ucd_hill_1pct"]))

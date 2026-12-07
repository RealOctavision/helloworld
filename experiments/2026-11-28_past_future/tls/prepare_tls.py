"""Second dataset (CESNET-TLS-Year22-XS): chronological splits in the 11/18 design plus SNI and an in-period test.
- train: Jan-Jun 2022, 6 evenly spaced days per month, <=150 flows/class/day, classes with >=20 rows, <=1250 rows/class
- in_period: Jan-Jun 2022, 3 other days per month (never a training day), 3500 random flows/day
- val: Jul-Aug, test: Sep-Dec (6 days per month, 3500 flows/day)
Every non-train split drops flows whose first-30-packet pattern already appeared in an earlier split, and labels not trained.
    <venv python> prepare_tls.py <TLS-Year22-XS.h5> <out_dir>"""
import json
import sys
from pathlib import Path
from runpy import run_path
import numpy as np
import tables
E = Path(__file__).resolve().parents[2]
orig = run_path(str(E / "2026-11-18_report_followup/remote/prepare.py"))
canonical, FIELDS = orig["canonical"], orig["FIELDS"]
def key(x): return np.ascontiguousarray(x[:, 1] * x[:, 2], dtype="<i2").view("V60").ravel()
def main(path, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(48001); seen = np.empty(0, "V60"); man = {}
    with tables.open_file(path) as h:
        nodes = sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name)
        months = sorted({n.name[1:7] for n in nodes}); assert len(months) == 12
        mapping = {int(i): n for n, i in nodes[0].get_enum("APP")}
        bym = {m: [n for n in nodes if n.name[1:7] == m] for m in months}
        train_days = {m: set(np.linspace(0, len(bym[m]) - 1, 6, dtype=int).tolist()) for m in months[:6]}
        def inper(m):
            rest = [i for i in range(len(bym[m])) if i not in train_days[m]]
            return [rest[i] for i in np.linspace(0, len(rest) - 1, 3, dtype=int)]
        plan = [("train", [(m, sorted(train_days[m])) for m in months[:6]]),
                ("in_period", [(m, inper(m)) for m in months[:6]]),
                ("val", [(m, np.linspace(0, len(bym[m]) - 1, 6, dtype=int).tolist()) for m in months[6:8]]),
                ("test", [(m, np.linspace(0, len(bym[m]) - 1, 6, dtype=int).tolist()) for m in months[8:]])]
        classes = None
        for split, days in plan:
            rec = []; before = removed = 0
            for m, idx in days:
                for i in idx:
                    node = bym[m][i]; r = node.read(); ids = np.arange(len(r))
                    if split == "train":
                        ids = np.concatenate([rng.choice(ids[r["APP"] == c], min(int((r["APP"] == c).sum()), 150), replace=False) for c in np.unique(r["APP"])])
                    else:
                        ids = rng.choice(ids, min(3500, len(ids)), replace=False)
                    r = r[np.sort(ids)]; x = canonical(r["PPI"][:, :3, :])
                    ok = ~np.isin(key(x), seen)
                    if split != "train": ok &= np.isin(r["APP"], classes)
                    before += len(r); removed += int((~ok).sum()); r, x = r[ok], x[ok]
                    rec.append(dict(x=x.astype("i4"), s=np.column_stack([r[k] for k in FIELDS]).astype("f4"), y=r["APP"].astype("i8"),
                                    day=np.full(len(r), int(node.name[1:])), sni=r["TLS_SNI"].astype("S"),
                                    b=r["BYTES"].astype("f8") + r["BYTES_REV"].astype("f8")))
            d = {k: np.concatenate([q[k] for q in rec]) for k in rec[0]}
            if split == "train":
                u, n = np.unique(d["y"], return_counts=True); classes = u[n >= 20]
                keep = np.concatenate([rng.choice(np.flatnonzero(d["y"] == c), min(int((d["y"] == c).sum()), 1250), replace=False) for c in classes])
                d = {k: v[np.sort(keep)] for k, v in d.items()}
                (out / "classes.json").write_text(json.dumps([mapping[int(c)] for c in classes], indent=1))
            k = key(d["x"]); seen = np.union1d(seen, k)
            d["y"] = np.searchsorted(classes, d["y"]).astype("i4")
            assert np.isfinite(d["s"]).all()
            np.savez_compressed(out / f"{split}.npz", **d)
            man[split] = dict(rows=len(k), days=sorted({int(v) for v in d["day"]}), sampled=before, removed=removed,
                              support=np.bincount(d["y"], minlength=len(classes)).tolist())
            print(split, len(k), len(classes), flush=True)
    (out / "split.json").write_text(json.dumps(man, indent=1))
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

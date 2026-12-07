"""Build past-only (Jun-Dec 2024 M) training packs and XS Jan/Feb/Mar-May evaluation packs in the runner's pack format,
plus past-only domain groups (see PROTOCOL.md).
    OMP_NUM_THREADS=1 <venv python> build_past.py <M.h5> <XS.h5> <out_dir>
"""
import hashlib
import os
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import tables

H = Path(__file__).resolve().parent
E = H.parent
sys.path.insert(0, str(E / "2026-11-18_report_followup/remote"))
from prepare import FIELDS, canonical, group_hash, priority  # noqa: E402

DOM = json.loads((E / "2026-11-22_domain_cnn/protocol.json").read_text())
CAPS = np.array(DOM["splits"]["train"]["support"])
BASE_CAP = 100000
TOP, MIN = 25, 300
C = 53
T0 = time.time()
TRAIN_MONTHS = [int(m) for m in os.environ.get('TRAIN_MONTHS', '202406,202407,202408,202409,202410,202411,202412').split(',')]  # time-split windows


def log(*a):
    print(*a, round(time.time() - T0), flush=True)


def nodes(h, months):
    return [n for n in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name) if int(n.name[1:7]) in months]


def rows_of(node, idx=None, sni=False):
    r = node.read() if idx is None else node.read_coordinates(idx)
    x = canonical(r["PPI"])
    cols = [r[f].astype("f4") for f in FIELDS]
    out = dict(X=x, s=np.concatenate([v[:, None] if v.ndim == 1 else v for v in cols], 1), y=r["APP"].astype("i2"),
               id=r["ID"].astype("i8"), month=np.full(len(r), int(node.name[1:7]), "i4"))
    if sni:
        out["sni"] = r["QUIC_SNI"]
    return out


def main(mpath, xpath, out):
    out.mkdir(parents=True, exist_ok=True)
    xs_months = [202501, 202502, 202503, 202504, 202505]
    known, xs = [], {}
    with tables.open_file(xpath) as h:
        for n in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
            r = n.read()
            x = canonical(r["PPI"])
            known.append(group_hash(x))
            m = int(n.name[1:7])
            if m in xs_months:
                d = rows_of(n)
                xs.setdefault(m, []).append(d)
        log("XS hashed")
    known = np.unique(np.ascontiguousarray(np.concatenate(known)).view("V16").ravel())
    xs = {m: {k: np.concatenate([d[k] for d in v]) for k in v[0]} for m, v in xs.items()}
    # pass 1 over M Jun-Dec 2024: label, priority, pattern-exclusion flag
    meta = []
    pop = np.zeros(C, "i8")
    with tables.open_file(mpath) as h:
        ms = nodes(h, TRAIN_MONTHS)
        for j, n in enumerate(ms):
            r = n.read(field="APP").astype("i2")
            ppi = n.read(field="PPI")
            ids = n.read(field="ID").astype("i8")
            q = np.ascontiguousarray(group_hash(canonical(ppi))).view("V16").ravel()
            pos = np.searchsorted(known, q)
            keep = (pos == len(known)) | (known[np.minimum(pos, len(known) - 1)] != q)
            pop += np.bincount(r, minlength=C)
            meta.append((np.full(len(r), j, "i2"), np.arange(len(r), dtype="i4"), r, priority(ids), keep))
            if j % 30 == 0:
                log("M pass1", n.name)
        node_i, row_i, y, pr, keep = (np.concatenate([m[k] for m in meta]) for k in range(5))
        del meta
        log("M pass1 done", len(y), "kept", int(keep.sum()))
        base_sel, rest_sel = [], []
        for c in range(C):
            cand = np.flatnonzero(keep & (y == c))
            cand = cand[np.argsort(pr[cand], kind="stable")][:CAPS[c]]
            base_sel.append(cand[:BASE_CAP])
            rest_sel.append(cand[BASE_CAP:])
        order = np.concatenate(base_sel + rest_sel)
        base_n = int(sum(len(b) for b in base_sel))
        log("selected", len(order), "base", base_n)
        # pass 2: read selected rows node by node, place them in `order` positions
        n_tr = len(order)
        tr = dict(X=np.empty((n_tr, 3, 30), "i4"), s=np.empty((n_tr, 37), "f4"), y=np.empty(n_tr, "i2"), id=np.empty(n_tr, "i8"),
                  month=np.empty(n_tr, "i4"))
        sni = np.empty(n_tr, dtype=object)
        sel_node, sel_row = node_i[order], row_i[order]
        for j, n in enumerate(ms):
            at = np.flatnonzero(sel_node == j)
            if not len(at):
                continue
            rr = sel_row[at]
            srt = np.argsort(rr)
            d = rows_of(n, rr[srt], sni=True)
            for k in tr:
                tr[k][at[srt]] = d[k]
            sni[at[srt]] = d["sni"]
            if j % 30 == 0:
                log("M pass2", n.name)
    assert np.array_equal(tr["y"], y[order])
    # past-only domain groups (groups.py rule on base rows)
    sub = np.full(n_tr, -1, "i2")
    owner, gname, gcount = [], [], []
    for c in range(C):
        rows = np.flatnonzero((np.arange(n_tr) < base_n) & (tr["y"] == c))
        u, inv, cnt = np.unique(sni[rows].astype("S"), return_inverse=True, return_counts=True)
        top = [k for k in np.argsort(-cnt)[:TOP] if cnt[k] >= MIN]
        gid = np.full(len(u), -1)
        for k in top:
            gid[k] = len(owner)
            owner.append(c)
            gname.append(u[k].decode(errors="replace"))
            gcount.append(int(cnt[k]))
        other = len(owner)
        owner.append(c)
        gname.append("*other*")
        gcount.append(int(cnt[gid == -1].sum()))
        gid[gid == -1] = other
        sub[rows] = gid[inv]
    assert (sub[:base_n] >= 0).all()
    (out / "groups.json").write_text(json.dumps(dict(owner=owner, names=gname, counts=gcount, top=TOP, min_rows=MIN, base_n=base_n), ensure_ascii=False))
    np.save(out / "sub_train.npy", sub)
    log("groups", len(owner))
    # splits
    jan, feb = xs[202501], xs[202502]
    test = {k: np.concatenate([xs[m][k] for m in (202503, 202504, 202505)]) for k in jan}
    want = np.load(E / "2026-11-18_report_followup/remote/matched/test/id.npy")
    assert np.array_equal(test["id"], want), "test rows differ from E14"
    bv = priority(feb["id"]) < .06
    splits = {"train": tr, "calibration": jan, "base_valid": {k: v[bv] for k, v in feb.items()}, "selection": feb, "test": test}
    months = [202503, 202504, 202505]
    manifest = dict(cohorts=DOM["cohorts"], months=months, base=DOM["base"], tree=DOM["tree"], base_n=base_n,
                    train_population=pop.tolist(), splits={}, parts=[], design=f"M train months {TRAIN_MONTHS}; see PROTOCOL.md", train_months=TRAIN_MONTHS)
    for name, d in splits.items():
        n = len(d["y"])
        manifest["splits"][name] = dict(rows=n, id_sha256=hashlib.sha256(np.asarray(d["id"], "<i8")).hexdigest(),
                                        support=np.bincount(d["y"], minlength=C).tolist())
        probe = priority(d["id"]) < .25 if name in ("calibration", "selection") else None
        for lo in range(0, n, 120000):
            hi = min(lo + 120000, n)
            xx = d["X"][lo:hi]
            f = dict(size=(xx[:, 2] * xx[:, 1]).astype("i2"), ipt=xx[:, 0].astype("u2"), y=d["y"][lo:hi].astype("u1"),
                     s=d["s"][lo:hi].astype("f4"))
            if name == "test":
                f["month"] = np.searchsorted(months, d["month"][lo:hi]).astype("u1")
            if probe is not None:
                f["probe"] = probe[lo:hi]
            if name == "calibration":
                f["basecal"] = probe[lo:hi]
            dest = out / f"pack_{name}_{lo:08d}.npz"
            with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for key, val in f.items():
                    with z.open(key + ".npy", "w") as handle:
                        np.lib.format.write_array(handle, np.ascontiguousarray(val), allow_pickle=False)
            manifest["parts"].append(dict(name=dest.name, split=name, lo=lo, hi=hi, sha256=hashlib.file_digest(dest.open("rb"), "sha256").hexdigest()))
        log("packed", name, n)
    (out / "protocol.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    np.savez(out / "tree_input_index.npz", base_n=base_n)
    log("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))

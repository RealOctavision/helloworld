"""One pass over all 360 days of CESNET-QUICEXT-25 M (Jun 2024 - May 2025) for the drift-measurement study (PLAN.md).
Per day it stores a sample = natural sample (~1500 rows, hash-uniform) U class-capped sample (<=40 rows per class, hash-uniform),
with model inputs (canonical PPI, 37 flow fields), labels, SNI, TLS extension types/lengths, QUIC version, user agent,
the XS-pattern flag and exact per-day class counts (for reweighting to the full population).
It also records (class, month, priority, kept) for every row so that the exact training selection of any past-only window
(build_past.py: kept rows of class c ranked by priority, first CAPS[c]) can be reproduced -> per-window 'in_train' flags.
    OMP_NUM_THREADS=1 <venv python> extract_months.py <M.h5> <XS.h5> <out_dir>
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tables

H = Path(__file__).resolve().parent
E = H.parent.parent
sys.path.insert(0, str(E / "2026-11-18_report_followup/remote"))
from prepare import FIELDS, canonical, group_hash, priority  # noqa: E402

CAPS = np.array(json.loads((E / "2026-11-22_domain_cnn/protocol.json").read_text())["splits"]["train"]["support"])
C = 53
NAT, CAP = 1500, 40
WINDOWS = {"past": [202406, 202407, 202408, 202409, 202410, 202411, 202412], "w0": [202503, 202504, 202505],
           "w3": [202412, 202501, 202502], "w6": [202409, 202410, 202411], "w9": [202406, 202407, 202408]}
T0 = time.time()
KNOWN = None


def log(*a):
    print(*a, round(time.time() - T0), flush=True)


def sample_hash(ids):
    return priority(ids.astype("i8") + 7_777_777_777)  # independent of the training priority


def init(path):
    global KNOWN
    KNOWN = np.load(path)


def day(args):
    mpath, name = args
    with tables.open_file(mpath) as h:
        r = getattr(h.root.flows, name).read()
    n = len(r)
    y = r["APP"].astype("i2")
    ids = r["ID"].astype("i8")
    x = canonical(r["PPI"])
    q = np.ascontiguousarray(group_hash(x)).view("V16").ravel()
    pos = np.searchsorted(KNOWN, q)
    kept = (pos == len(KNOWN)) | (KNOWN[np.minimum(pos, len(KNOWN) - 1)] != q)
    pr = priority(ids)
    u = sample_hash(ids)
    pick = u < NAT / n
    for c in np.unique(y):
        w = np.flatnonzero(y == c)
        pick[w[np.argsort(u[w])[:CAP]]] = True
    ix = np.flatnonzero(pick)
    cols = [r[f][ix].astype("f4") for f in FIELDS]
    month = int(name[1:7])
    s = dict(X=x[ix].astype("i4"), s=np.concatenate([v[:, None] if v.ndim == 1 else v for v in cols], 1), y=y[ix], id=ids[ix],
             month=np.full(len(ix), month, "i4"), day=np.full(len(ix), int(name[1:]), "i4"), sni=r["QUIC_SNI"][ix],
             ext_type=r["QUIC_TLS_EXT_TYPE"][ix].astype("i4"), ext_len=r["QUIC_TLS_EXT_LEN"][ix].astype("i4"),
             qver=r["QUIC_VERSION"][ix].astype("u4"), ua=r["QUIC_USER_AGENT"][ix], kept=kept[ix], prio=pr[ix],
             natural=(u[ix] < NAT / n), asn=r["DST_ASN"][ix].astype("u4"), qpk=r["QUIC_PACKETS"][ix].astype("i2"),
             zrtt=r["QUIC_ZERO_RTT"][ix].astype("u2"), tok=r["QUIC_TOKEN_LENGTH"][ix].astype("u2"))
    g = dict(y=y.astype("i1"), month=np.full(n, month, "i4"), prio=pr.astype("f8"), kept=kept)
    counts = np.bincount(y, minlength=C)
    return name, s, g, counts, n


def main(mpath, xpath, out):
    out.mkdir(parents=True, exist_ok=True)
    kp = out / "xs_known.npy"
    if not kp.exists():
        known = []
        with tables.open_file(xpath) as h:
            for nd in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
                known.append(group_hash(canonical(nd.read(field="PPI"))))
        np.save(kp, np.unique(np.ascontiguousarray(np.concatenate(known)).view("V16").ravel()))
        log("XS hashed")
    with tables.open_file(mpath) as h:
        names = sorted(n.name for n in h.root.flows._f_iter_nodes())
    S, G, counts = [], [], {}
    with ProcessPoolExecutor(6, initializer=init, initargs=(str(kp),)) as ex:
        for j, (name, s, g, cnt, n) in enumerate(ex.map(day, [(mpath, nm) for nm in names])):
            S.append(s)
            G.append(g)
            counts[name] = cnt.tolist()
            if j % 20 == 0:
                log("day", name, n, len(s["y"]))
    S = {k: np.concatenate([d[k] for d in S]) for k in S[0]}
    G = {k: np.concatenate([d[k] for d in G]) for k in G[0]}
    # exact per-window training selection (build_past.py): kept rows of class c in the window, smallest priority first, CAPS[c]
    flags = {}
    for w, months in WINDOWS.items():
        cut = np.full(C, -1.0)
        inw = np.isin(G["month"], months) & G["kept"]
        for c in range(C):
            p = np.sort(G["prio"][inw & (G["y"] == c)])
            if len(p):
                cut[c] = p[min(CAPS[c], len(p)) - 1]
        flags[w] = np.isin(S["month"], months) & S["kept"] & (S["prio"] <= cut[S["y"]])
        sup = [int((inw & (G["y"] == c) & (G["prio"] <= cut[c])).sum()) for c in range(C)]
        ref = {"past": E / "2026-11-28_past_future/code/protocol.json"}.get(w) or E / f"2026-11-28_past_future/code_{w}/protocol.json"
        if ref.exists():
            log("support check", w, sup == json.loads(ref.read_text())["splits"]["train"]["support"])
        log("window", w, int(flags[w].sum()))
    for k, v in S.items():
        np.save(out / f"{k}.npy", v)
    for w, f in flags.items():
        np.save(out / f"intrain_{w}.npy", f)
    (out / "day_counts.json").write_text(json.dumps(counts))
    log("done", len(S["y"]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]))

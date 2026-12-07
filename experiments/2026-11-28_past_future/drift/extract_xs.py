"""Evaluation sample from CESNET-QUICEXT-25 XS (all 360 days). XS patterns were excluded from every M training window, so
no XS row is a training row of any saved model (XS Jan/Feb are calibration/selection rows; XS Mar-May is the test split).
Per day: natural sample (~1500 rows) U class-capped sample (<=30 rows per class); exact day x class counts for reweighting.
    <venv python> extract_xs.py <XS.h5> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np, tables
sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_months as em
NAT, CAP, C = 1500, 30, 53

def main(xpath, out):
    out.mkdir(parents=True, exist_ok=True); S = []; counts = {}
    with tables.open_file(xpath) as h:
        for nd in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
            r = nd.read(); n = len(r); y = r['APP'].astype('i2'); ids = r['ID'].astype('i8'); u = em.sample_hash(ids)
            pick = u < NAT / n
            for c in np.unique(y):
                w = np.flatnonzero(y == c); pick[w[np.argsort(u[w])[:CAP]]] = True
            ix = np.flatnonzero(pick); x = em.canonical(r['PPI'][ix])
            cols = [r[f][ix].astype('f4') for f in em.FIELDS]
            S.append(dict(X=x.astype('i4'), s=np.concatenate([v[:, None] if v.ndim == 1 else v for v in cols], 1), y=y[ix], id=ids[ix],
                          month=np.full(len(ix), int(nd.name[1:7]), 'i4'), day=np.full(len(ix), int(nd.name[1:]), 'i4'), sni=r['QUIC_SNI'][ix],
                          ext_type=r['QUIC_TLS_EXT_TYPE'][ix].astype('i4'), ext_len=r['QUIC_TLS_EXT_LEN'][ix].astype('i4'),
                          qver=r['QUIC_VERSION'][ix].astype('u4'), ua=r['QUIC_USER_AGENT'][ix], natural=(u[ix] < NAT / n)))
            counts[nd.name] = np.bincount(y, minlength=C).tolist()
    S = {k: np.concatenate([d[k] for d in S]) for k in S[0]}
    for k, v in S.items(): np.save(out / f'{k}.npy', v)
    (out / 'day_counts.json').write_text(json.dumps(counts)); print('done', len(S['y']), flush=True)

if __name__ == '__main__':
    main(sys.argv[1], Path(sys.argv[2]))

"""Rare-service flows never used anywhere (not CNN train, not selection; test is not in the M file), for reranker training.
For every service with < TARGET eligible expert positives in the current reranker data (ens3 training.json), sample fresh
M-file flows up to TARGET, and featurize them exactly like the caches: X (3,30), s (37), header (9), events (30), tls_type (42).
The featurization is checked bit-exactly on selection rows (which are also in the M file) before anything is written.
-> cache/fresh/{X,s,y,id,header,events,tls_type}.npy"""
import json, os, sys, time, numpy as np, tables
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
sys.path.insert(0, str(E / '2026-11-19_ads_drift'))
from metadata import header  # noqa: E402  same header/event extraction as the cached rows
from restore_fields import tls_profile  # noqa: E402
M = E.parent / 'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'
SRC = E / '2026-11-18_final_headtohead'; OLD = E / '2026-11-19_ads_drift/cache'
TARGET = int(os.environ.get('TARGET', '5000')); OUTDIR = os.environ.get('OUTDIR', 'fresh'); rng = np.random.default_rng(20261122)
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
elig = np.array([s['eligible_positive'] for s in json.loads((E / '2026-11-22_widehead_macro95/seeds/ens3/training.json').read_text())['services']])
need = np.maximum(TARGET - elig, 0)

def featurize(r):
    p = r['PPI'].astype('i4'); xx = np.zeros((len(r), 3, 30), 'i4'); xx[:] = p[:, :, :30]
    xx[:, 0] = xx[:, 0].clip(0, 65000); xx[:, 2] = xx[:, 2].clip(1, 1500); xx *= xx[:, 1:2] != 0
    s = np.column_stack([r[k] for k in ['BYTES', 'BYTES_REV', 'PACKETS', 'PACKETS_REV']] + [r['PHIST_SRC_SIZES'], r['PHIST_DST_SIZES'], r['DURATION'][:, None],
                         r['PHIST_SRC_IPT'], r['PHIST_DST_IPT']]).astype('f4')
    q, ev = header(r)
    return dict(X=xx, s=s, header=q, events=ev, tls_type=tls_profile(r['QUIC_TLS_EXT_TYPE']))

def scan(wanted_ids=None):
    """Without ids: return (ID, APP) of every M row. With ids: return the full records of those rows."""
    out = []; t = time.time()
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(), key=lambda q: q.name):
            for lo in range(0, node.nrows, 1000000):
                if wanted_ids is None:
                    r = node.read(lo, min(lo + 1000000, node.nrows), field=None); out.append(np.column_stack([r['ID'].astype('i8'), r['APP'].astype('i8')]))
                else:
                    ids = node.read(lo, min(lo + 1000000, node.nrows), field='ID').astype('i8')
                    keep = np.flatnonzero(np.isin(ids, wanted_ids))
                    if len(keep): out.append(node.read_coordinates(lo + keep))
    print('scan', round(time.time() - t), 's', flush=True)
    return np.concatenate(out)

# APP code -> class index, from selection rows (all of them are M rows)
sel_y = np.load(SRC / 'selection/y.npy'); sel_id = np.load(SRC / 'selection/id.npy').astype('i8')
idapp = scan(); order = np.argsort(idapp[:, 0]); sid = idapp[order, 0]
pos = np.searchsorted(sid, sel_id); assert np.array_equal(sid[pos], sel_id)
app_of_sel = idapp[order[pos], 1]; amap = {}
for a in np.unique(app_of_sel):
    v = np.unique(sel_y[app_of_sel == a]); assert len(v) == 1; amap[int(a)] = int(v[0])
cls = np.array([amap[int(a)] for a in idapp[:, 1]])
used = np.unique(np.concatenate([np.load(SRC / s / 'id.npy').astype('i8') for s in ('train', 'selection')]))
fresh = ~np.isin(idapp[:, 0], used)
pick = []
for c in np.flatnonzero(need):
    pool = idapp[fresh & (cls == c), 0]; k = min(need[c], len(pool))
    if k: pick.append(rng.choice(pool, k, replace=False))
    print(f'{names[c]:24s} eligible {elig[c]:6d}  fresh pool {len(pool):7d}  take {k}', flush=True)
pick = np.sort(np.concatenate(pick))
# check the featurization against cached selection rows first (bit-exact)
chk = np.sort(rng.choice(sel_id, 3000, replace=False)); rec = scan(chk); f = featurize(rec)
at = np.searchsorted(sel_id[np.argsort(sel_id)], rec['ID'].astype('i8')); row = np.argsort(sel_id)[at]
assert np.array_equal(f['X'], np.load(SRC / 'selection/X.npy', mmap_mode='r')[np.sort(row)][np.argsort(np.argsort(row))]), 'X mismatch'
assert np.array_equal(f['s'], np.load(SRC / 'selection/s.npy', mmap_mode='r')[np.sort(row)][np.argsort(np.argsort(row))]), 's mismatch'
print('featurization matches cached selection X and s on', len(row), 'rows', flush=True)
rec = scan(pick); f = featurize(rec); y = np.array([amap[int(a)] for a in rec['APP']], 'u1')
dst = H / 'cache' / OUTDIR; dst.mkdir(parents=True, exist_ok=True)
for k, v in dict(f, y=y, id=rec['ID'].astype('i8')).items(): np.save(dst / (k + '.npy'), v)
print('fresh rows', len(y), 'classes', len(np.unique(y)), flush=True)

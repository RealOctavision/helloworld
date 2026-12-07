"""Shared helpers for the drift study: 360-day sample, population weights, fused predictions, weighted macro-F1."""
import json
import re
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent; E = H.parent
M = Path('<project>/tmp/drift/months'); L = Path('<project>/tmp/drift/logits')
C = 53
MONTHS = [202406, 202407, 202408, 202409, 202410, 202411, 202412, 202501, 202502, 202503, 202504, 202505]
CODE = {'past': 'code', 'w0': 'code_w0', 'w3': 'code_w3', 'w6': 'code_w6', 'w9': 'code_w9'}


XS = Path('<project>/tmp/drift/xs')


def load(*keys, base=M):
    return [np.load(base / f'{k}.npy', mmap_mode='r') for k in keys]


def weights(base=M):
    """w = N(day, class) / n_sampled(day, class): sample rows reweighted to the full population of that day."""
    y, day = (np.asarray(a) for a in load('y', 'day', base=base))
    counts = json.loads((base / 'day_counts.json').read_text())
    days = np.unique(day); di = np.searchsorted(days, day)
    N = np.array([counts[f'D{d}'] for d in days], 'f8')
    n = np.zeros_like(N); np.add.at(n, (di, y), 1)
    return N[di, y] / n[di, y]


def norm_sni(s):
    s = s.decode(errors='replace').lower().strip() if isinstance(s, bytes) else str(s)
    return re.sub(r'\d+', '#', s)


def pred(run, window='past', split='months'):
    """argmax of the fused score for a saved run on the 360-day sample (or the test split)."""
    import sys
    sys.path.insert(0, str(H)); from predict import fuse
    code = E / CODE[window]
    if split in ('months', 'xs'):
        X, = load('X', base=M if split == 'months' else XS)
        tree = np.load(L / f'{split}_{CODE[window]}_tree.npy', mmap_mode='r'); cnn = np.load(L / f'{split}_{run}.npy', mmap_mode='r')
    else:
        X = np.load('<project>/tmp/past_future/data/test/X.npy', mmap_mode='r')
        tree = np.load(L / 'test_code_tree.npy', mmap_mode='r'); cnn = np.load(L / f'test_{run}.npy', mmap_mode='r')
    out = np.empty(len(X), 'i2')
    for lo in range(0, len(X), 200000):
        out[lo:lo + 200000] = fuse(np.asarray(cnn[lo:lo + 200000]), np.asarray(tree[lo:lo + 200000]), X[lo:lo + 200000], code / run / 'frozen.json').argmax(1)
    return out


def cm(y, p, w=None):
    return np.bincount(np.asarray(y, 'i8') * C + np.asarray(p, 'i8'), weights=w, minlength=C * C).reshape(C, C)


def macro_f1(m, classes=None):
    tp = np.diag(m); sup = m.sum(1); pr = m.sum(0)
    f = np.divide(2 * tp, sup + pr, out=np.zeros(C), where=(sup + pr) > 0)
    keep = sup > 0 if classes is None else classes
    return 100 * f[keep].mean()


GREASE = {0x0a0a + 0x1010 * i for i in range(16)}


def fingerprint(ext_type):
    """Order-free TLS extension set (GREASE values collapsed) as a fixed-width void scalar (comparable across datasets)."""
    et = np.asarray(ext_type).copy()
    et[np.isin(et, list(GREASE))] = 0x7fff
    return np.ascontiguousarray(np.sort(et, 1).astype('<i4')).view('V80').ravel()

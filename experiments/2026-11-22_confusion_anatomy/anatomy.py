"""Packet-level anatomy of the main confusions on test (current best: 3-seed ensemble + reranker)."""
import json, sys, numpy as np
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
D = E / '2026-11-18_final_headtohead/test'
X = np.load(D / 'X.npy', mmap_mode='r'); S = np.load(D / 's.npy', mmap_mode='r')
y = np.load(D / 'y.npy').astype('i8'); p = np.load(E / '2026-11-22_widehead_macro95/seeds/ens3/test_pred.npy').astype('i8')
PAIRS = [('usercentrics', 'default-background'), ('connectad', 'default-background'), ('joinhoney', 'default-background'),
         ('facebook-messenger', 'facebook-web'), ('google-fonts', 'google-gstatic'), ('google-imasdk', 'google-fonts'),
         ('google-imasdk', 'google-background'), ('google-translate', 'google-background'), ('google-drive', 'google-background'),
         ('google-ads', 'default-background')]
rng = np.random.default_rng(0)

def sig(x, k=10):  # signed sizes of first k packets: + client, - server
    return tuple(int(v) for v in (x[1, :k] * x[2, :k]))

def describe(tag, rows, cap=20000):
    if len(rows) == 0: print(f'  {tag:34s} n=0'); return
    r = np.sort(rng.choice(rows, min(cap, len(rows)), replace=False)); x = np.asarray(X[r]); s = np.asarray(S[r])
    vis = (x[:, 1] != 0).sum(1); up, dn = s[:, 0], s[:, 1]; pk = s[:, 2] + s[:, 3]
    srv = np.where(x[:, 1] == -1, x[:, 2], 0)
    first_srv = np.array([row[row > 0][:3].tolist() + [0] * (3 - min(3, (row > 0).sum())) for row in srv])
    q = lambda v: '/'.join(f'{a:.3g}' for a in np.percentile(v, [25, 50, 75]))
    print(f'  {tag:34s} n={len(rows):6d} pkts {q(pk)}  up {q(up)}  down {q(dn)}  dur {q(s[:,20])}s  vis30 {100*(vis==30).mean():.0f}%  first_cli {Counter(x[:,2,0].tolist()).most_common(2)}')
    print(f'  {"":34s} srv1-3 mode {Counter(map(tuple, first_srv.tolist())).most_common(3)}')
    print(f'  {"":34s} top prefixes(8) {[(k, v) for k, v in Counter(sig(xx, 8) for xx in x).most_common(3)]}')

for A, B in PAIRS:
    a, b = names.index(A), names.index(B)
    print(f'\n=== {A} vs {B}')
    describe(f'{A} correct', np.flatnonzero((y == a) & (p == a)))
    describe(f'{A} -> {B} (miss)', np.flatnonzero((y == a) & (p == b)))
    describe(f'{B} -> {A} (false alarm)', np.flatnonzero((y == b) & (p == a)))
    describe(f'{B} correct', np.flatnonzero((y == b) & (p == b)))

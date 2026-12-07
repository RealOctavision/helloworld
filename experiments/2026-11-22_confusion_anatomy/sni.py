"""Which domains and connection properties sit behind the main confusions.
Rows: selection rows used by the reranker caches (train + trainplus + valid, 2.42M), prediction = argmax of the 3-seed ensemble whole-flow score
(before reranker; out-of-sample for the CNN). Raw fields from CESNET-QUICEXT-25-M by flow ID (test rows are not in the M file)."""
import json, numpy as np
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
R = np.load(H / 'raw_selection.npz'); S = np.load(E / '2026-11-18_final_headtohead/selection/s.npy', mmap_mode='r')
ysel = np.load(E / '2026-11-18_final_headtohead/selection/y.npy').astype('i8')
C = E / '2026-11-22_widehead_macro95/seeds/ens3/cache'
ix = np.concatenate([np.load(C / n / 'ix.npy') for n in ('train', 'trainplus', 'valid')])
p = np.concatenate([np.load(C / n / 'z.npy').argmax(1) for n in ('train', 'trainplus', 'valid')]); y = ysel[ix]
assert R['matched'][ix].all()
ok = (np.abs(R['BYTES'][ix[:20000]] - S[ix[:20000], 0]) < 1).mean(); print('raw BYTES == model BYTES on 20k rows:', ok)
print('rows', len(ix), 'macro acc', (p == y).mean())
F = {k: R[k][ix] for k in ('QUIC_SNI', 'DST_ASN', 'QUIC_ZERO_RTT', 'QUIC_USER_AGENT', 'DST_IP_SUBNET', 'QUIC_VERSION')}
dur = np.asarray(S[np.sort(ix)])[np.argsort(np.argsort(ix)), 20]
PAIRS = [('usercentrics', 'default-background'), ('connectad', 'default-background'), ('joinhoney', 'default-background'), ('dm-de', 'default-background'),
         ('facebook-messenger', 'facebook-web'), ('google-fonts', 'google-gstatic'), ('google-imasdk', 'google-fonts'), ('google-imasdk', 'google-background'),
         ('google-translate', 'google-background'), ('google-drive', 'google-background'), ('google-docs', 'google-background'), ('google-ads', 'default-background')]
def show(tag, r):
    if not len(r): print(f'  {tag}: n=0'); return
    print(f'  {tag:30s} n={len(r):6d} 0rtt {100*(F["QUIC_ZERO_RTT"][r]>0).mean():3.0f}% dur>1s {100*(dur[r]>1).mean():3.0f}% asn {Counter(F["DST_ASN"][r].tolist()).most_common(3)}')
    print(f'  {"":30s} sni {Counter(s.decode(errors="replace") for s in F["QUIC_SNI"][r]).most_common(5)}')
    print(f'  {"":30s} ua  {Counter(u.decode(errors="replace")[:45] for u in F["QUIC_USER_AGENT"][r]).most_common(3)}')
for A, B in PAIRS:
    a, b = names.index(A), names.index(B); print(f'\n=== {A} vs {B}')
    show(f'{A} correct', np.flatnonzero((y == a) & (p == a))); show(f'{A} -> {B}', np.flatnonzero((y == a) & (p == b)))
    show(f'{B} -> {A}', np.flatnonzero((y == b) & (p == a))); show(f'{B} correct', np.flatnonzero((y == b) & (p == b)))

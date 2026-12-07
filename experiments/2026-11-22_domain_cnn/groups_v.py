"""Domain sub-labels for the CNN base stage (training-time only; never a model input).
For each service, its most frequent SNI domains in the base-stage training rows (first base_n rows of the train split)
become their own groups (at most TOP per service, each with >= MIN rows); every other domain of that service -> one '*other*' group.
-> groups.json (owner service of each group, group names, counts) and sub_train.npy (group id per train row, -1 = unknown/not base)."""
import json, os, numpy as np
from collections import Counter
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent
TOP, MIN = int(os.environ.get('TOP', '25')), int(os.environ.get('MIN', '300'))
P = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text()); names = P['cohorts']['all53']['classes']
y = np.load(E / '2026-11-18_final_headtohead/train/y.npy').astype('i8')
R = np.load(E / '2026-11-22_confusion_anatomy/raw_train.npz'); sni, matched = R['QUIC_SNI'], R['matched']
base = np.arange(len(y)) < P['base_n']; assert matched[base].all()
sub = np.full(len(y), -1, 'i2'); owner, gname, gcount = [], [], []
for c in range(53):
    rows = np.flatnonzero(base & (y == c)); dom = sni[rows]
    u, inv, cnt = np.unique(dom, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt); top = [k for k in order[:TOP] if cnt[k] >= MIN]
    gid = np.full(len(u), -1)
    for k in top: gid[k] = len(owner); owner.append(c); gname.append(u[k].decode(errors='replace')); gcount.append(int(cnt[k]))
    other = len(owner); owner.append(c); gname.append('*other*'); gcount.append(int(cnt[gid == -1].sum()))
    gid[gid == -1] = other; sub[rows] = gid[inv]
assert (sub[base] >= 0).all()
# groups that ended up empty (service fully covered by its top domains) are kept; they never receive targets
json.dump(dict(owner=owner, names=gname, counts=gcount, top=TOP, min_rows=MIN, base_n=P['base_n']), open(H / os.environ.get('OUT', '.') / 'groups.json', 'w'), ensure_ascii=False, indent=0)
np.save(H / os.environ.get('OUT', '.') / 'sub_train.npy', sub)
per = np.bincount(owner, minlength=53)
print('groups', len(owner), 'per service min/median/max', per.min(), int(np.median(per)), per.max())
for c in np.argsort(-per)[:8]: print(f'  {names[c]:24s} {per[c]}')
for n in ['usercentrics', 'facebook-messenger', 'google-imasdk', 'google-translate', 'connectad', 'default-background']:
    c = names.index(n); print(f'  {n:24s} groups {per[c]}')

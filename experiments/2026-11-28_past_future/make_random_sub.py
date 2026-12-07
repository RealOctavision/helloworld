"""Past-only random sub-label control: permute the past-only domain-group labels among each service's base rows (seed 2711),
same rule as ../2026-11-27_overnight_paper/trackA/make_random_sub.py. Output: code/sub_train_random.npy"""
import hashlib
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent / 'code'
sub = np.load(H / 'sub_train.npy')
owner = np.array(json.loads((H / 'groups.json').read_text())['owner'])
rng = np.random.default_rng(2711)
out = sub.copy()
for c in np.unique(owner):
    rows = np.flatnonzero((sub >= 0) & (owner[np.maximum(sub, 0)] == c))
    out[rows] = sub[rows][rng.permutation(len(rows))]
assert np.array_equal(np.bincount(out[out >= 0], minlength=len(owner)), np.bincount(sub[sub >= 0], minlength=len(owner)))
assert np.array_equal(owner[np.maximum(out, 0)][out >= 0], owner[np.maximum(sub, 0)][sub >= 0])
print('changed rows', float((out != sub).mean()))
np.save(H / 'sub_train_random.npy', out)
print(hashlib.sha256(out.tobytes()).hexdigest())

"""Restore the previously frozen 7-month blend and compute its scores exactly once."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
ROOT = STUDY.parents[1]
LEGACY = ROOT / 'side_experiments/2026-11-06_specificity53'
OLD = LEGACY.parent / '2026-11-06_drift_followup'
def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()
def read(path):
    return json.loads(path.read_text())
def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
def run():
    sys.path.insert(0,str(LEGACY/'hangouts'))
    from specialist import base_model, blend
    b = OLD/'frozen.json'
    assert sha(b) == '4636dd9d63ee88cd2436ea40d5d3cfa5d44945633b3543914d2cc24f8822ca8c'
    for file, digest in read(b)['files'].items():
        assert sha(ROOT / file) == digest, file
    gate = OLD/'main_gate_selected.json'
    assert sha(gate) == 'eec7348d48ab4ef72648ebfda98d25db6d0e6e5a41fb0c5172bce9ce3e19de29'
    assert read(gate)['margin_ratio'] == 1.5 and read(gate)['prior_exponent'] == 0
    src = STUDY/'unseen_april/s_202504.npz'
    assert sha(src) == 'e9a7f1d436c9789c2e96bcc0d0ce61b542f8bd5afa3cebf4cd6e7f9708c0be6e'
    with np.load(src) as z:
        ids = z['id']; X = z['X']
    blend.core.setup(1)
    with np.load(LEGACY/'unused_may/s_202505.npz') as z:
        anchors = np.linspace(0,len(z['id'])-1,128,dtype=int)
        anchors_x = z['X'][anchors]
    for seed in (501,502):
        model = base_model(seed)
        anchor_gold = np.load(LEGACY/f'new_records/outputs/fresh_s_may/ppi_s{seed}.npy', mmap_mode='r')[anchors]
        anchor_now = model({'X':anchors_x})
        np.testing.assert_allclose(anchor_gold, anchor_now, rtol=1e-4, atol=1e-6)
        assert np.array_equal(anchor_gold.argmax(1),anchor_now.argmax(1))
        outputs=[]
        for start in range(0,len(ids),8192):
            probs = np.asarray(model({'X':X[start:start+8192]}))
            assert probs.shape == (min(8192,len(ids)-start),53) and np.isfinite(probs).all()
            np.testing.assert_allclose(probs.sum(axis=1),np.ones(len(probs)),rtol=0,atol=1e-5)
            outputs.append(probs)
        path = HERE/f'ppi_s{seed}.npy'
        np.save(path, np.concatenate(outputs))
        write(HERE/f'ppi_s{seed}.json',dict(seed=seed,rows=len(ids),hash=sha(path),
              ids=hashlib.sha256(ids.tobytes()).hexdigest(),teacher=sha(b),gate=sha(gate),
              program=sha(__file__),plan=sha(HERE/'PLAN.md'),anchor_rows=len(anchors),
              anchor_max_delta=float(np.max(np.abs(anchor_gold-anchor_now))),
              anchor_argmax_mismatch=int((anchor_gold.argmax(1)!=anchor_now.argmax(1)).sum())))
        print('verified frozen teacher',seed,len(ids),flush=True)
if __name__=='__main__':
    run()

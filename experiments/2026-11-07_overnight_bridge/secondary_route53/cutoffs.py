"""Freeze confidence cutoffs on the two historical development months only."""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / 'errors/hangouts53/data'
SEEDS = (501, 502)
BUDGETS = (10, 25, 50)
TEACHER = 'teacher_fusion'
STUDENT = 'student447_archived'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def write(path, record):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)

def margin(q):
    assert q.ndim == 2 and q.shape[1] == 53
    assert np.isfinite(q).all() and np.allclose(q.sum(1), 1, rtol=1e-5, atol=1e-5)
    top = np.partition(q, -2, axis=1)[:, -2:]
    return top[:, 1] - top[:, 0]

def main():
    stamp = {}
    plan = {'code': sha(Path(__file__)), 'protocol': sha(HERE/'PLAN.md')}
    dev = {}
    months = {'val202409', 'val202411'}
    for seed in SEEDS:
        pieces = []
        weights = []
        for tag in sorted(months):
            source = DATA/f'{tag}.npz'
            scores = DATA/f'{tag}_{seed}.npz'
            with np.load(source) as d, np.load(scores) as q:
                np.testing.assert_array_equal(d['id'], q['id'])
                assert len(np.unique(d['id'])) == len(d['id'])
                w = d['weight'].astype('f8')
                assert np.isfinite(w).all() and w.min() > 0
                pieces.append(margin(q[STUDENT]))
                weights.append(w / w.sum() / len(months))
                dev[tag] = {'rows':len(w), 'population_mass':w.sum(), 'days':len(np.unique(d['day']))}
            stamp[source.name] = sha(source)
            stamp[scores.name] = sha(scores)
        scores = np.concatenate(pieces)
        w = np.concatenate(weights)
        rank = np.argsort(scores, kind='stable')
        cumulative = w[rank].cumsum()
        plan.setdefault('cutoffs', {})[str(seed)] = {
            str(b): float(scores[rank[np.searchsorted(cumulative, b/100)]]) for b in BUDGETS}
    plan.update(development=dev, files=stamp)
    write(HERE/'cutoffs.json', plan)

if __name__ == '__main__':
    main()

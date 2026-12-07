"""Count exact cross-label packet-input groups in frozen April and May samples."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'review'))
from populations import D, ROOT, TASKS, TAX, binding, csvout, dump, read, sha

CASES = [(n, (0, 1, 2)) for n in (1, 5, 10, 20, 30)] + [(30, (1, 2))]
H = TAX.index('google-hangouts')
SOURCES = ['google-www', 'google-background', 'youtube']


def get_sample(month, seal, inputs):
    if month == 'April':
        base = D / 'unseen_april'
        path = base / 's_202504.npz'
        assert sha(path) == read(base / 'sample.json')['sample']
    else:
        base = ROOT / 'side_experiments/2026-11-06_specificity53/unused_may'
        path = base / 's_202505.npz'
        assert sha(path) == read(base / 'sample.json')['cohort_sha256']
    inputs[str(path.relative_to(ROOT))] = sha(path)
    with np.load(path) as z:
        x, y, w, ids = (z[k] for k in ('X', 'y', 'weight', 'id'))
    assert x.dtype == np.int32 and x.shape == (len(y), 3, 30)
    assert np.array_equal(x, x.astype('f4'))
    assert np.all((x[:,1] == 0) == (x[:,2] == 0))
    assert len(np.unique(ids)) == len(y) and len(np.unique(y)) == len(TAX)
    assert len(y) == (163441 if month == 'April' else 129327)
    assert np.isfinite(w).all() and np.all(w > 0)
    frozen = read(D/'all53/complete.json')
    preds = {}
    for seed in (501, 502):
        if month == 'April':
            path = D / f'review/holdout/all53/S_April/s{seed}.npz'
            expected = seal
        else:
            path = D / f'all53/predictions/fresh_s_may_{seed}.npz'
            assert sha(path) == frozen['predictions'][path.name]
            expected = frozen['decision_lock']
        with np.load(path) as z:
            assert str(z['freeze']) == expected and np.array_equal(z['id'], ids)
            preds[seed] = z['teacher_fusion']
        inputs[str(path.relative_to(ROOT))] = sha(path)
    return x, y, w, preds


def exact_groups(x):
    rows = np.ascontiguousarray(x.reshape(len(x), -1))
    # Each key contains all input bytes (no truncation or hash-based equality).
    keys = rows.view(np.dtype((np.void, rows.shape[1] * rows.itemsize))).ravel()
    unique, groups = np.unique(keys, return_inverse=True)
    np.testing.assert_array_equal(unique[groups], keys)
    return groups, len(unique)


def pack_counts(groups, labels, w):
    pair = groups.astype('i8') * len(TAX) + labels
    occupied, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
    g = occupied // len(TAX)
    active, starts, kinds = np.unique(g, return_index=True, return_counts=True)
    by_pair = np.bincount(inv, weights=w)
    rows = np.add.reduceat(cnt, starts)
    mass = np.add.reduceat(by_pair, starts)
    raw_loss = rows - np.maximum.reduceat(cnt, starts)
    loss = mass - np.maximum.reduceat(by_pair, starts)
    multi = kinds > 1
    return active[multi], dict(
        rows=len(w), mass=w.sum(), groups=len(starts), singleton_groups=int((rows == 1).sum()),
        cross_label_groups=int(multi.sum()), cross_label_rows=int(rows[multi].sum()),
        cross_label_mass=mass[multi].sum(), cross_label_mass_pct=100 * mass[multi].sum() / w.sum(),
        minimum_errors_unweighted=int(raw_loss.sum()), minimum_error_mass=loss.sum(),
        minimum_error_pct=100 * loss.sum() / w.sum(),
        empirical_max_weighted_accuracy_pct=100 * (1 - loss.sum() / w.sum()))


def overlap(meta, category, y, w, groups, n):
    is_h = y == H
    other = y != H if category == 'all_non_H' else y == TAX.index(category)
    ch = np.bincount(groups[is_h], minlength=n)
    co = np.bincount(groups[other], minlength=n)
    shared = (ch > 0) & (co > 0)
    rows = shared[groups]
    return rows, dict(**meta, comparator=category, shared_groups=int(shared.sum()),
                      all_H_rows=int(is_h.sum()), all_H_mass=w[is_h].sum(),
                      H_rows_with_source=int((rows & is_h).sum()),
                      H_mass_with_source=w[rows & is_h].sum(),
                      all_source_rows=int(other.sum()), all_source_mass=w[other].sum(),
                      source_rows_with_H=int((rows & other).sum()), source_mass_with_H=w[rows & other].sum())


def run():
    seal = binding()
    summaries, overlaps, errors, sanity = [], [], [], []
    inputs = {}
    for month in ('April', 'May'):
        x, y, w, preds = get_sample(month, seal, inputs)
        google = np.isin(y, TASKS['google20']['codes'])
        assert [TAX[i] for i in TASKS['google20']['codes']] == TASKS['google20']['classes']
        for length, channels in CASES:
            mode = 'interval_direction_size' if len(channels) == 3 else 'direction_size'
            meta = dict(month=month, packets=length, channels=mode)
            groups, n = exact_groups(x[:, channels, :length])
            multi = None
            for scope, lab, use in [('all53', y, np.ones(len(y), dtype=bool)),
                                    ('true_Google20_only', y[google], google),
                                    ('H_vs_all_others', (y==H).astype('i8'), np.ones(len(y), dtype=bool))]:
                mixedgroups, stats = pack_counts(groups[use], lab, w[use])
                summaries.append({**meta, 'scope': scope, **stats})
                if scope == 'all53':
                    multi = np.isin(groups, mixedgroups)
            mixed_h = None
            for source in ['all_non_H', *SOURCES]:
                mask, values = overlap(meta, source, y, w, groups, n)
                overlaps.append(values)
                if source == 'all_non_H':
                    mixed_h = mask
            for seed, pred in preds.items():
                events = {'all_errors': pred != y, 'H_TP': (pred == H) & (y == H),
                          'H_FP': (pred == H) & (y != H), 'H_FN': (pred != H) & (y == H)}
                for source in SOURCES:
                    events['H_FP_from_' + source] = (pred == H) & (y == TAX.index(source))
                for name, event in events.items():
                    ct = w[event].sum()
                    errors.append(dict(**meta, seed=seed, event=name,
                        rows=int(event.sum()), mass=ct,
                        in_any_conflict_rows=int((multi & event).sum()), in_any_conflict_mass=w[multi & event].sum(),
                        in_any_conflict_mass_pct=100*w[multi & event].sum()/ct if ct else '',
                        in_H_conflict_rows=int((mixed_h & event).sum()), in_H_conflict_mass=w[mixed_h & event].sum(),
                        in_H_conflict_mass_pct=100*w[mixed_h & event].sum()/ct if ct else ''))
                if length == 30 and len(channels) == 3:
                    lo = np.full(n, len(TAX)); hi = np.full(n, -1)
                    np.minimum.at(lo, groups, pred); np.maximum.at(hi, groups, pred)
                    sanity.append(dict(month=month, seed=seed, conflicting_teacher_prediction_groups=int((lo != hi).sum())))
        for scope in ('all53', 'true_Google20_only', 'H_vs_all_others'):
            main = [r for r in summaries if r['month'] == month and r['scope'] == scope and r['channels'] == 'interval_direction_size']
            for shorter, longer in zip(main, main[1:]):
                assert shorter['groups'] <= longer['groups']
                assert shorter['cross_label_rows'] >= longer['cross_label_rows']
                assert shorter['minimum_error_mass'] + 1e-5 >= longer['minimum_error_mass']
        print('checked', month, len(y), flush=True)
    csvout(HERE/'accuracy_bounds.csv', summaries)
    csvout(HERE/'overlap_by_source.csv', overlaps)
    csvout(HERE/'frozen_teacher_errors.csv', errors)
    files = [HERE/s for s in ('PLAN.md', 'measure.py', 'accuracy_bounds.csv', 'overlap_by_source.csv', 'frozen_teacher_errors.csv')]
    dump(HERE/'receipt.json', dict(frozen_family=seal, inputs=inputs,
                                   files={f.name:sha(f) for f in files},
                                   duplicate_key_prediction_check=sanity))
    print('complete', sanity, flush=True)


if __name__ == '__main__':
    run()

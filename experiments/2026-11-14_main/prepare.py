"""Prepare the new pooled, exact-input-group split; fit no models."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / '2026-10-30_midterm_restart'
sys.path.insert(0, str(BASE))
from data import canonical, curate, digest, exact_keys, save_npz, write_json

MONTHS = ['202501', '202502', '202503', '202504', '202505']
SPLIT_SEED = 20261114
RUN_SEEDS = [701, 702, 711, 712, 713, 714, 715]
BUDGET = 200


def group_partition(x, seed):
    """Equal canonical inputs always receive the same label-free partition."""
    keys = exact_keys(x)
    _, inverse = np.unique(keys, return_inverse=True)
    draw = np.random.default_rng(seed).random(int(inverse.max()) + 1)
    by_group = np.where(draw < .70, 0, np.where(draw < .85, 1, 2)).astype('u1')
    return by_group[inverse], inverse


def choose(y, candidates, seed, classes):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(classes):
        eligible = candidates[y[candidates] == label]
        if len(eligible) < BUDGET:
            raise ValueError(f'class {label}: only {len(eligible)} unique eligible inputs')
        selected.extend(rng.choice(eligible, BUDGET, replace=False))
    return np.sort(np.asarray(selected, dtype='i8'))


def main():
    out = HERE / 'prepared'
    if out.exists():
        raise FileExistsError('Preserve existing split; inspect it instead of silently regenerating')
    cfg = json.loads((BASE / 'config.json').read_text())
    old = json.loads((BASE / 'prepared/manifest.json').read_text())
    audit_dir = HERE.parent / '2026-10-28_data_audit'
    audit = json.loads((audit_dir / 'manifest.json').read_text())
    hashes = {}
    for path, expected in [(ROOT / cfg['source'], cfg['source_sha256']),
                           (ROOT / cfg['pretrained_checkpoint'], cfg['pretrained_sha256']),
                           *[(audit_dir / n, h) for n, h in old['cache_sha256'].items()]]:
        actual = digest(path)
        if actual != expected:
            raise ValueError(f'Source changed: {path}')
        hashes[str(path.relative_to(ROOT))] = actual
    print('Source and cache hashes verified', flush=True)
    meta = np.load(audit_dir / 'meta.npy', mmap_mode='r')[:audit['selected_valid_rows']]
    ppi = np.load(audit_dir / 'ppi.npy', mmap_mode='r')[:len(meta)]
    cohort = cfg['cohorts']['google_included20']
    classes = len(cohort['codes'])
    rows = np.flatnonzero(np.isin(meta['month'], [audit['months'].index(m) for m in MONTHS]) &
                          np.isin(meta['app'], cohort['codes']))
    mm = meta[rows]
    ids = mm['id']
    if len(np.unique(ids)) != len(ids):
        raise ValueError('Duplicate source IDs')
    mapping = np.full(256, -1, dtype='i4')
    mapping[cohort['codes']] = np.arange(classes)
    y = mapping[mm['app']]
    x = canonical(ppi[rows].transpose(0, 2, 1))
    split, groups = group_partition(x, SPLIT_SEED)
    print(f'Grouped {len(rows)} rows into {int(groups.max()) + 1} exact inputs', flush=True)
    low = np.full(int(groups.max()) + 1, 3, dtype='u1')
    high = np.zeros_like(low)
    np.minimum.at(low, groups, split)
    np.maximum.at(high, groups, split)
    assert np.array_equal(low, high), 'Input group crosses partitions'
    pools = [np.flatnonzero(split == n) for n in range(3)]
    clean = []
    curation = {}
    for name, pool in zip(['train', 'validation'], pools[:2]):
        keep, detail, report = curate(x[pool], y[pool], ids[pool])
        clean.append(pool[keep])
        curation[name] = report
        del detail
    val = choose(y, clean[1], SPLIT_SEED + 1, classes)
    selections = {'validation': val, 'test': pools[2]}
    for seed in RUN_SEEDS:
        selections[f'train_s{seed}'] = choose(y, clean[0], seed, classes)
    out.mkdir()
    save_npz(out / 'partition.npz', cache_row=rows, id=ids, partition=split)
    records = {}
    for name, pos in selections.items():
        save_npz(out / f'{name}.npz', cache_row=rows[pos], id=ids[pos], y=y[pos],
                 month=mm['month'][pos], day=mm['day'][pos], length=mm['length'][pos])
        records[name] = {'rows': len(pos), 'per_class': np.bincount(y[pos], minlength=classes).tolist()}
        if name != 'test':
            assert records[name]['per_class'] == [BUDGET] * classes
    for seed in RUN_SEEDS:
        assert not np.intersect1d(ids[selections[f'train_s{seed}']], ids[val]).size
        assert not np.intersect1d(ids[selections[f'train_s{seed}']], ids[pools[2]]).size
    assert not np.intersect1d(ids[val], ids[pools[2]]).size
    manifest = {
        'status': 'split_prepared_no_models_trained_no_test_scores',
        'months': MONTHS, 'month_code_order': audit['months'], 'classes': cohort['classes'],
        'split_seed': SPLIT_SEED, 'run_seeds': RUN_SEEDS, 'budget_per_class': BUDGET,
        'rows': len(rows), 'exact_input_groups': int(groups.max()) + 1,
        'candidate_pools': {n: {'rows': len(p), 'per_class': np.bincount(y[p], minlength=classes).tolist()}
                            for n, p in zip(['train', 'validation', 'test'], pools)},
        'curation': curation, 'selections': records,
        'checks': {'source_hashes_match': True, 'source_ids_unique': True,
                   'exact_input_groups_disjoint': True, 'selected_ids_disjoint': True,
                   'train_and_validation_each_200_per_class': True},
        'label_usage': 'Curation is partition-local; all test rows including conflicts are retained.',
        'scope': 'Historical same-network pooled evaluation; session/device independence not established.',
        'cache': str(audit_dir.relative_to(ROOT)), 'source_hashes': hashes,
        'code_hashes': {'prepare.py': digest(Path(__file__)), 'reused_data.py': digest(BASE / 'data.py')},
        'artifacts': {p.name: digest(p) for p in sorted(out.glob('*.npz'))},
    }
    write_json(out / 'manifest.json', manifest)
    print(json.dumps({'candidate_pools': {n: len(p) for n, p in zip(['train','validation','test'],pools)},
                      'selections': {n: r['rows'] for n,r in records.items()}, 'checks': manifest['checks']}, indent=2))


if __name__ == '__main__':
    main()

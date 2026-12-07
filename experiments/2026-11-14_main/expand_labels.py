"""Expand only the frozen training partition; preserve original 200/class sets."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = HERE.parent / '2026-10-30_midterm_restart'
sys.path.insert(0, str(BASE))
from data import canonical, curate, digest, save_npz, write_json


def main():
    prepared = HERE / 'prepared'
    out = prepared / 'label_budgets'
    if out.exists():
        raise FileExistsError('Keep existing expanded samples')
    manifest = json.loads((prepared / 'manifest.json').read_text())
    cfg = json.loads((BASE / 'config.json').read_text())
    codes = cfg['cohorts']['google_included20']['codes']
    audit = ROOT / manifest['cache']
    meta = np.load(audit / 'meta.npy', mmap_mode='r')
    ppi = np.load(audit / 'ppi.npy', mmap_mode='r')
    # Verify the stored split and all already-selected samples before extending them.
    for name, expected in manifest['artifacts'].items():
        if digest(prepared / name) != expected:
            raise ValueError(f'Existing split artifact changed: {name}')
    with np.load(prepared / 'partition.npz', allow_pickle=False) as z:
        rows = z['cache_row'][z['partition'] == 0]
    mm = meta[rows]
    mapping = np.full(256, -1, dtype='i4')
    mapping[codes] = np.arange(len(codes))
    y = mapping[mm['app']]
    keep, _, report = curate(canonical(ppi[rows].transpose(0, 2, 1)), y, mm['id'])
    rows, y = rows[keep], y[keep]
    counts = np.bincount(y, minlength=len(codes))
    if counts.min() < 2000:
        raise ValueError(f'Cannot provide 2000 distinct examples per service: {counts.tolist()}')
    out.mkdir()
    selection_records = {}
    for seed in manifest['run_seeds']:
        with np.load(prepared / f'train_s{seed}.npz', allow_pickle=False) as old:
            old_rows, old_y = old['cache_row'], old['y']
        rng = np.random.default_rng(seed + 30000)
        selected, ranks = [], []
        for label in range(len(codes)):
            initial = old_rows[old_y == label]
            available = rows[y == label]
            assert len(initial) == 200 and np.isin(initial, available).all()
            remaining = available[~np.isin(available, initial)]
            chosen = np.concatenate([rng.permutation(initial), rng.choice(remaining, 1800, replace=False)])
            selected.extend(chosen)
            ranks.extend(range(2000))
        selected = np.asarray(selected, dtype='i8')
        ranks = np.asarray(ranks, dtype='i4')
        labels = mapping[meta['app'][selected]]
        assert len(np.unique(selected)) == 40000
        assert np.array_equal(np.sort(selected[ranks < 200]), np.sort(old_rows))
        for budget in (200, 1000, 2000):
            assert np.bincount(labels[ranks < budget], minlength=20).tolist() == [budget] * 20
        name = f'train_s{seed}.npz'
        save_npz(out / name, cache_row=selected, id=meta['id'][selected], y=labels,
                 budget_rank=ranks, month=meta['month'][selected], day=meta['day'][selected],
                 length=meta['length'][selected])
        selection_records[name] = {'sha256': digest(out / name), 'rows': len(selected)}
    with (out / 'service_support.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['service', 'unique_training_candidates', 'n200', 'n1000', 'n2000'])
        w.writerows((name, int(n), 200, 1000, 2000) for name, n in zip(manifest['classes'], counts))
    write_json(out / 'manifest.json', {
        'status': 'prepared_no_models_trained', 'source_split_manifest_sha256': digest(prepared / 'manifest.json'),
        'classes': manifest['classes'], 'run_seeds': manifest['run_seeds'],
        'budgets_per_service': [200, 1000, 2000], 'main_budget_per_service': 2000,
        'selection': 'budget_rank < requested budget; original n200 preserved exactly',
        'clean_training_support': counts.tolist(), 'curation': report,
        'validation_and_test': 'Unchanged; use original prepared/validation.npz and test.npz',
        'code_sha256': digest(Path(__file__)), 'artifacts': selection_records,
    })
    print(json.dumps({'main_rows': 40000, 'minimum_clean_support': int(counts.min()),
                      'nested_budgets': [200, 1000, 2000], 'seeds': len(selection_records)}, indent=2))


if __name__ == '__main__':
    main()

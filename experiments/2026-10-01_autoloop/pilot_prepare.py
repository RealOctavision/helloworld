"""Prepare the fixed XS pilot from June 1–20 only; never read evaluation tables.

Run with research/2026-09-22_plan_support/data/.venv/bin/python.
X arrays retain original, unscaled PPI. The model owns the 1,000 ms crop.
"""
import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np
import tables

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'research/2026-09-22_plan_support/data'
CLASSES = ['youtube', 'instagram', 'tiktok', 'snapchat', 'spotify', 'discord']
CODES = [14, 31, 35, 36, 48, 50]
SPLITS = {'train': (range(1, 15), 160), 'val': (range(15, 21), 40)}
CONFIG = {'seed': 42, 'classes': CLASSES, 'class_codes': CODES,
          'train_dates': ['20240601', '20240614'], 'val_dates': ['20240615', '20240620'],
          'per_class_train': 160, 'per_class_val': 40, 'observation_ms': 1000,
          'X_storage': 'original unscaled int32 PPI; no observation crop applied'}


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def quality(ppi):
    """Return valid rows and overlapping rejection reasons before sampling."""
    assert ppi.ndim == 3 and ppi.shape[1:] == (3, 30)
    active = ppi[:, 1] != 0
    pad = ~active
    elapsed = np.cumsum(ppi[:, 0], axis=1, dtype=np.int64)
    reasons = {
        'nonfinite': ~np.isfinite(ppi).all(axis=(1, 2)),
        'negative_ipt': (ppi[:, 0] < 0).any(axis=1),
        'first_ipt_nonzero': ppi[:, 0, 0] != 0,
        'invalid_direction': ~np.isin(ppi[:, 1], [-1, 0, 1]).all(axis=1),
        'nonpositive_packet_size': (active & (ppi[:, 2] <= 0)).any(axis=1),
        'nonzero_padding': (pad & (ppi != 0).any(axis=1)).any(axis=1),
        'nontrailing_padding': (active & (np.cumsum(pad, axis=1) > 0)).any(axis=1),
        'no_observation_within_1000ms': ~(active & (elapsed <= 1000)).any(axis=1),
    }
    return ~np.logical_or.reduce(list(reasons.values())), reasons


def select_indices(labels, count, rng):
    selected = []
    for label in range(len(CLASSES)):
        candidates = np.flatnonzero(labels == label)
        if len(candidates) < count:
            raise ValueError(f'{CLASSES[label]}: only {len(candidates)} eligible rows, need {count}')
        selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
    return np.asarray(selected, dtype=np.int64)


def validate(arrays, counts):
    for split, count in counts.items():
        x, y = arrays[f'X_{split}'], arrays[f'y_{split}']
        assert x.dtype == np.int32 and x.shape == (len(CLASSES) * count, 3, 30)
        assert np.array_equal(np.bincount(y, minlength=len(CLASSES)), [count] * len(CLASSES))
        assert quality(x)[0].all()
        assert len(set(arrays[f'id_{split}'])) == len(x), 'Repeated source ID within split'
        assert len(set(arrays[f'identity_{split}'])) == len(x)
        allowed = {f'202406{day:02d}' for day in SPLITS[split][0]}
        assert set(arrays[f'date_{split}']) <= allowed
    for key in ('id', 'identity', 'date'):
        assert not set(arrays[f'{key}_train']) & set(arrays[f'{key}_val']), f'{key} leakage'
    assert not any(value.dtype.hasobject for value in arrays.values())


def duplicate_report(train, val, crop):
    def hashes(ppi):
        ppi = ppi.copy()
        if crop:
            keep = (ppi[:, 1] != 0) & (np.cumsum(ppi[:, 0], axis=1, dtype=np.int64) <= 1000)
            ppi *= keep[:, None, :]
        return np.asarray([hashlib.sha256(row.astype('<i4', copy=False).tobytes()).hexdigest()
                           for row in ppi])
    a, b = hashes(train), hashes(val)
    shared = set(a) & set(b)
    report = {}
    for split, values in [('train', a), ('val', b)]:
        _, counts = np.unique(values, return_counts=True)
        report[split] = {'rows': len(values), 'unique_hashes': len(counts),
                         'duplicate_excess_rows': int(len(values) - len(counts)),
                         'duplicate_excess_rate': float((len(values) - len(counts)) / len(values)),
                         'rows_with_repeated_hash': int(counts[counts > 1].sum()),
                         'rows_matching_other_split': sum(value in shared for value in values),
                         'rate_matching_other_split': sum(value in shared for value in values) / len(values)}
    report['shared_unique_hashes'] = len(shared)
    return report


def self_check():
    ppi = np.zeros((5, 3, 30), dtype=np.int32)
    ppi[:, 1, :3] = [1, -1, 1]
    ppi[:, 2, :3] = [1200, 100, 200]
    ppi[:, 0, :3] = [0, 800, 300]
    ppi[1, :, 1] = 0  # Reject a hole before another packet.
    ppi[2] = 0
    ppi[3, 2, 0] = 0
    ppi[4, 0, 1] = -1
    assert quality(ppi)[0].tolist() == [True, False, False, False, False]
    assert ((np.cumsum(ppi[0, 0], dtype=np.int64) <= 1000) & (ppi[0, 1] != 0)).sum() == 2
    labels = np.repeat(np.arange(6), 3)
    chosen = select_indices(labels, 2, np.random.default_rng(42))
    assert np.array_equal(chosen, select_indices(labels, 2, np.random.default_rng(42)))
    assert len(set(chosen)) == 12 and np.array_equal(np.bincount(labels[chosen]), [2] * 6)
    try:
        select_indices(labels, 4, np.random.default_rng(42))
    except ValueError:
        pass
    else:
        raise AssertionError('Insufficient support was accepted')
    arrays = {}
    for split, day in [('train', '20240601'), ('val', '20240615')]:
        arrays.update({f'X_{split}': np.repeat(ppi[:1], 6, axis=0),
                       f'y_{split}': np.arange(6), f'id_{split}': np.array([f'{split}{i}' for i in range(6)]),
                       f'identity_{split}': np.array([f'{split}{i}' for i in range(6)]),
                       f'date_{split}': np.array([day] * 6)})
    validate(arrays, {'train': 1, 'val': 1})
    arrays['id_val'][0] = arrays['id_train'][0]
    # Use enough Unicode width to preserve the deliberately repeated identifier.
    arrays['id_val'] = arrays['id_train'].copy()
    try:
        validate(arrays, {'train': 1, 'val': 1})
    except AssertionError:
        pass
    else:
        raise AssertionError('Cross-split source-ID leakage was accepted')
    print('PASS: deterministic counts, separation, support abort, padding and observation checks')


def main():
    source_manifest_path = SOURCE / 'manifest.json'
    source_manifest = json.loads(source_manifest_path.read_text())
    assets = {asset['path']: asset for asset in source_manifest['assets']}
    source_file = SOURCE / 'CESNET-QUICEXT-25-XS.h5'
    assert source_file.stat().st_size == assets[source_file.name]['bytes'] == 3544625537
    constants_path = SOURCE / 'source/datasets_constants.py'
    assert sha256(constants_path) == assets['source/datasets_constants.py']['sha256']
    for statement in ast.parse(constants_path.read_text()).body:
        if isinstance(statement, ast.Assign) and statement.targets[0].id == '_CESNET_QUICEXT_25_TABLES_APP_ENUM':
            app_enum = ast.literal_eval(statement.value)
            break
    assert [app_enum[code] for code in CODES] == CLASSES
    output = ROOT / 'data'
    if output.exists():
        manifest = json.loads((output / 'manifest.json').read_text())
        assert manifest['config'] == CONFIG and manifest['prepare_script_sha256'] == sha256(__file__), 'Existing output configuration differs; refusing overwrite'
        for filename, expected in manifest['artifact_sha256'].items():
            assert sha256(output / filename) == expected, f'Existing artifact changed: {filename}'
        with np.load(output / 'split_seed42.npz', allow_pickle=False) as existing:
            validate(dict(existing), {'train': 160, 'val': 40})
        print('PASS: existing matching pilot artifacts verified; no files overwritten')
        return

    arrays, daily, membership = {}, [], []
    rng = np.random.default_rng(42)
    read_tables = []
    with tables.open_file(source_file, mode='r') as h5:
        first = h5.get_node('/flows/D20240601')
        assert {value: key for key, value in dict(first.get_enum('APP')).items()} == app_enum
        assert first.dtype['PPI'].shape == (3, 30) and first.dtype['PPI'].base == np.dtype('int32')
        for split, (days, count) in SPLITS.items():
            pools = {key: [] for key in ['X', 'y', 'id', 'date', 'row', 'classcode', 'identity']}
            for day in days:
                date = f'202406{day:02d}'
                table = h5.get_node(f'/flows/D{date}')
                read_tables.append(table._v_pathname)
                app = table.col('APP')
                row = np.flatnonzero(np.isin(app, CODES))
                ppi = table.read_coordinates(row, field='PPI')
                ids = table.read_coordinates(row, field='ID').astype(str)
                good, reasons = quality(ppi)
                daily.append({'split': split, 'date': date, 'table_rows': int(table.nrows),
                              'target_candidates': len(row), 'eligible': int(good.sum()),
                              'rejected_any': int((~good).sum()),
                              'rejection_reasons_overlap': {key: int(value.sum()) for key, value in reasons.items()},
                              'per_class': {name: {'candidates': int((app[row] == code).sum()),
                                                   'eligible': int(((app[row] == code) & good).sum())}
                                            for name, code in zip(CLASSES, CODES)}})
                row, ppi, ids = row[good], ppi[good], ids[good]
                pools['X'].append(ppi)
                pools['y'].append(np.asarray([CODES.index(int(code)) for code in app[row]], dtype=np.int64))
                pools['id'].append(ids)
                pools['date'].append(np.full(len(row), date))
                pools['row'].append(row)
                pools['classcode'].append(app[row])
                pools['identity'].append(np.asarray([f'CESNET-QUICEXT-25-XS/{date}/{i}/{r}' for i, r in zip(ids, row)]))
            pool = {key: np.concatenate(value) for key, value in pools.items()}
            chosen = select_indices(pool['y'], count, rng)
            for key, value in pool.items():
                arrays[f'{key}_{split}'] = value[chosen]
            for index, candidate in enumerate(chosen):
                membership.append({'index': index, 'split': split, 'date': str(pool['date'][candidate]),
                                   'ID': str(pool['id'][candidate]), 'row': int(pool['row'][candidate]),
                                   'classcode': int(pool['classcode'][candidate]), 'label': int(pool['y'][candidate]),
                                   'identity': str(pool['identity'][candidate])})
    validate(arrays, {'train': 160, 'val': 40})
    duplicates = {name: duplicate_report(arrays['X_train'], arrays['X_val'], crop)
                  for name, crop in [('raw', False), ('observed_1000ms', True)]}
    manifest = {'config': CONFIG, 'prepare_script_sha256': sha256(__file__),
                'source': {**assets[source_file.name], 'local_path': str(source_file),
                           'current_size_verified': True,
                           'sha256_verification': 'reused previously verified download manifest; large H5 not rehashed',
                           'manifest_sha256': sha256(source_manifest_path),
                           'official_enum_sha256': sha256(constants_path)},
                'read_tables': read_tables, 'daily_candidate_quality': daily,
                'sampling': 'One numpy.default_rng(42), train then val, fixed class order; choose without replacement from ascending date then table-row eligible candidates. Keep rng.choice order.',
                'identity': 'Official per-dataset unique ID retained as Unicode; zero-based original row and date retained. identity = dataset/date/ID/row. Selected IDs and dates are disjoint.',
                'duplicates': duplicates,
                'duplicate_policy': 'PPI SHA256 matches are feature collisions, not proof of identical connections. Report only; no deduplication.',
                'selected_rows': membership,
                'environment': {'numpy': np.__version__, 'tables': tables.__version__}}
    stage = Path(tempfile.mkdtemp(prefix='.prepare-data-', dir=ROOT))
    try:
        np.savez_compressed(stage / 'split_seed42.npz', **arrays)
        (stage / 'class_to_index.json').write_text(json.dumps(dict(zip(CLASSES, range(6))), indent=2) + '\n')
        with (stage / 'split_ids.csv').open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=['index', 'split', 'date', 'ID', 'row', 'classcode', 'label'])
            writer.writeheader()
            writer.writerows({key: row[key] for key in writer.fieldnames} for row in membership)
        manifest['artifact_sha256'] = {path.name: sha256(path) for path in sorted(stage.iterdir())}
        (stage / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        with np.load(stage / 'split_seed42.npz', allow_pickle=False) as saved:
            validate(dict(saved), {'train': 160, 'val': 40})
        if output.exists():
            raise FileExistsError('Output appeared while preparing; refusing overwrite')
        os.rename(stage, output)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(json.dumps({'shapes': {key: list(arrays[key].shape) for key in ['X_train', 'X_val']},
                      'candidate_rows': sum(day['target_candidates'] for day in daily),
                      'rejected_rows': sum(day['rejected_any'] for day in daily),
                      'duplicates': duplicates, 'artifact_sha256': manifest['artifact_sha256']}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    if parser.parse_args().self_check:
        self_check()
    else:
        main()

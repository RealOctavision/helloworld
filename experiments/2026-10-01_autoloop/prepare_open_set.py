"""Prepare a fixed March diagnostic with known and previously unevaluated apps.

Run with research/2026-09-22_plan_support/data/.venv/bin/python.
PPI remains raw; evaluation uses runner.clip just like the existing experiments.
"""
import argparse
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Reuse the two existing local environments; do not install a training stack here.
sys.path.append(str(ROOT / 'research/2026-09-22_plan_support/.venv/lib/python3.12/site-packages'))
import runner
import pilot_prepare

runner.preparation = pilot_prepare
SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_SHA = '6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'
KNOWN = ROOT / 'experiments/2026-10-01_width/evaluation_202503.npz'
ROWS_PER_GROUP = 100000
KNOWN_SEED, UNKNOWN_SEED = 20261005, 20261006


def sample(arrays, count, seed):
    if len(arrays['id']) < count:
        raise ValueError(f'Only {len(arrays["id"])} rows; need {count}')
    rows = np.random.default_rng(seed).choice(len(arrays['id']), count, replace=False)
    return {key: value[rows] for key, value in arrays.items()}


def validate(arrays, codes):
    n = len(arrays['id'])
    assert arrays['X'].shape == (n, 3, 30) and arrays['X'].dtype == np.int32
    assert arrays['app'].dtype == np.int16 and arrays['id'].dtype == np.uint32
    assert arrays['date'].dtype == np.dtype('U8') and arrays['y'].dtype == np.int64
    assert np.char.startswith(arrays['date'], '202503').all()
    assert len(np.unique(arrays['id'])) == n, 'Repeated source ID'
    assert pilot_prepare.quality(arrays['X'])[0].all()
    assert not any(value.dtype.hasobject for value in arrays.values())
    known = arrays['y'] >= 0
    assert np.isin(arrays['app'][known], codes).all()
    assert not np.isin(arrays['app'][~known], codes).any()
    assert (arrays['y'][~known] == -1).all()
    assert np.array_equal(np.asarray(codes)[arrays['y'][known]], arrays['app'][known])


def self_check():
    ppi = np.zeros((6, 3, 30), dtype=np.int32)
    ppi[:, 1, :2] = [1, -1]
    ppi[:, 2, :2] = [1700, 100]
    arrays = dict(X=ppi, app=np.array([16, 14, 16, 50, 0, 52], dtype=np.int16),
                  id=np.arange(6, dtype=np.uint32), date=np.full(6, '20250301', dtype='U8'),
                  y=np.array([0, 1, 0, -1, -1, -1], dtype=np.int64))
    validate(arrays, [16, 14])
    chosen = sample(arrays, 4, KNOWN_SEED)
    assert np.array_equal(chosen['id'], sample(arrays, 4, KNOWN_SEED)['id'])
    clipped = runner.clip(arrays['X'])
    assert clipped.dtype == np.float32 and clipped[:, 2].max() == 1500
    assert arrays['X'][:, 2].max() == 1700, 'Clipping changed stored raw data'
    invalid = {**arrays, 'id': np.zeros(6, dtype=np.uint32)}
    try:
        validate(invalid, [16, 14])
    except AssertionError:
        pass
    else:
        raise AssertionError('Repeated IDs accepted')
    try:
        sample(arrays, 7, KNOWN_SEED)
    except ValueError:
        pass
    else:
        raise AssertionError('Insufficient support accepted')
    print('PASS: deterministic sampling, class mapping, raw/clip contract and ID checks', flush=True)


def main():
    output = HERE / 'evaluation'
    manifest_path = output / 'open_set_manifest.json'
    npz_path = output / 'open_set_202503.npz'
    zip_path = output / 'open_set_202503.zip'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['prepare_script_sha256'] == pilot_prepare.sha256(__file__)
        assert manifest['npz_sha256'] == pilot_prepare.sha256(npz_path)
        print(json.dumps(dict(status='ready', rows=manifest['rows'], bytes=npz_path.stat().st_size,
                              sha256=manifest['npz_sha256'])), flush=True)
        return
    output.mkdir(exist_ok=True)
    assert not npz_path.exists(), 'Refusing to overwrite unmanifested output'
    data_manifest = json.loads((HERE / 'data_manifest.json').read_text())
    assert data_manifest['source_sha256'] == SOURCE_SHA
    assert data_manifest['source_sha256_verified_during_preparation']
    assert SOURCE.stat().st_size == data_manifest['source_bytes'] == 3544625537
    codes, classes = data_manifest['codes'], data_manifest['classes']
    march_manifest = json.loads((KNOWN.parent / 'march_manifest.json').read_text())
    assert march_manifest['codes'] == codes and march_manifest['classes'] == classes
    assert pilot_prepare.sha256(KNOWN) == march_manifest['sha256']
    with np.load(KNOWN, allow_pickle=False) as archive:
        known = dict(archive)
    known['y'] = np.asarray([codes.index(int(code)) for code in known['app']], dtype=np.int64)
    validate(known, codes)
    assert (known['y'] >= 0).all()
    known_counts = {str(code): int((known['app'] == code).sum()) for code in codes}
    known_total = len(known['id'])
    known = sample(known, ROWS_PER_GROUP, KNOWN_SEED)
    with tables.open_file(SOURCE, 'r') as h5:
        names = {int(code): name for name, code in dict(h5.get_node('/flows/D20250301').get_enum('APP')).items()}
    unknown_codes = sorted(set(names) - set(codes))
    unknown, quality_counts = runner.raw_month(SOURCE, '202503', unknown_codes)
    unknown_total = len(unknown['id'])
    unknown_counts = {str(code): int((unknown['app'] == code).sum()) for code in unknown_codes}
    unknown = sample(unknown, ROWS_PER_GROUP, UNKNOWN_SEED)
    unknown['app'] = unknown['app'].astype(np.int16)
    unknown['date'] = unknown['date'].astype('U8')
    unknown['y'] = np.full(len(unknown['id']), -1, dtype=np.int64)
    arrays = {key: np.concatenate([known[key], unknown[key]]) for key in known}
    validate(arrays, codes)
    assert len(arrays['id']) == 2 * ROWS_PER_GROUP
    overlap = {}
    for name in data_manifest['artifacts']:
        path = HERE / 'data' / name
        assert pilot_prepare.sha256(path) == data_manifest['artifacts'][name]
        with np.load(path, allow_pickle=False) as reference:
            overlap[name] = int(np.intersect1d(arrays['id'], reference['id']).size)
        assert overlap[name] == 0, f'Source IDs cross March and {name}'
    np.savez_compressed(npz_path, **arrays)
    with np.load(npz_path, allow_pickle=False) as saved:
        validate(dict(saved), codes)
        assert all(np.array_equal(saved[key], value) for key, value in arrays.items())
    manifest = dict(
        month='202503', rows=len(arrays['id']), known_rows=ROWS_PER_GROUP, unknown_rows=ROWS_PER_GROUP,
        classes=classes, codes=codes, label_contract='Selected 20 app codes map to y=0..19; all other app codes map to y=-1',
        app_names={str(code): name for code, name in sorted(names.items())}, unknown_codes=unknown_codes,
        known_source_rows=known_total, unknown_source_rows=unknown_total,
        known_source_counts=known_counts, unknown_source_counts=unknown_counts,
        sampled_app_counts={str(code): int((arrays['app'] == code).sum()) for code in sorted(names)},
        sampling=dict(known_seed=KNOWN_SEED, unknown_seed=UNKNOWN_SEED,
                      method='Uniform without replacement within each group; known rows then unknown rows',
                      artificial_known_unknown_ratio='50/50',
                      known_source_fraction=ROWS_PER_GROUP / known_total,
                      unknown_source_fraction=ROWS_PER_GROUP / unknown_total),
        interpretation=['March known-app population was already evaluated; this is not a new temporal holdout.',
                        'The unknown-app/background population was previously unevaluated.',
                        'Artificial 50/50 sampling does not establish deployment prevalence; do not treat overall accuracy as a deployment estimate.',
                        'Novel-app/background labels are dataset annotations, not certainty about actual user traffic.'],
        ppi_storage='Raw original int32 PPI; evaluate with the existing runner.clip transformation',
        fields={key: str(value.dtype) for key, value in arrays.items()}, shape=list(arrays['X'].shape),
        quality_unknown=quality_counts, source_id_overlap_with_training_and_pretraining=overlap,
        source_sha256=SOURCE_SHA, source_bytes=SOURCE.stat().st_size,
        source_integrity='Source SHA was already verified during loop-data preparation; size checked again, no redundant full-file hash',
        source_manifest_sha256=pilot_prepare.sha256(HERE / 'data_manifest.json'),
        known_march_npz_sha256=march_manifest['sha256'],
        prepare_script_sha256=pilot_prepare.sha256(__file__),
        reused_source_sha256={path.name: pilot_prepare.sha256(path) for path in [Path(runner.__file__), Path(pilot_prepare.__file__)]},
        npz_bytes=npz_path.stat().st_size, npz_sha256=pilot_prepare.sha256(npz_path))
    runner.atomic_json(manifest_path, manifest)
    with zipfile.ZipFile(zip_path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(npz_path, npz_path.name)
        archive.write(manifest_path, manifest_path.name)
    assert zip_path.stat().st_size < 12000000, 'Bundle exceeds requested 12 MB'
    print(json.dumps(dict(status='ready', rows=manifest['rows'], known_source=known_total, unknown_source=unknown_total,
                          npz_bytes=npz_path.stat().st_size, npz_sha256=manifest['npz_sha256'],
                          zip_bytes=zip_path.stat().st_size, zip_sha256=pilot_prepare.sha256(zip_path))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else main()

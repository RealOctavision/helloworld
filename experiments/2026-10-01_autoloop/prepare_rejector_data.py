"""January-only labeled negatives for a separate frozen-feature rejection probe."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
from prepare_open_set import runner, pilot_prepare, SOURCE, SOURCE_SHA
from prepare_loop_data import artifact_summary, nested_indices

ROOT = Path(__file__).resolve().parent
SEED = 20261008


def balanced_take(labels, count, seed):
    labels = np.asarray(labels)
    if labels.ndim != 1 or not isinstance(count, int) or count < 1 or count > len(labels):
        raise ValueError('Invalid sample count or label shape')
    rng = np.random.default_rng(seed)
    groups = [rng.permutation(np.flatnonzero(labels == code)) for code in np.unique(labels)]
    chosen, offset = [], 0
    while len(chosen) < count:
        for group in groups:
            if offset < len(group) and len(chosen) < count:
                chosen.append(group[offset])
        offset += 1
    result = np.asarray(chosen, dtype=np.int64)
    assert len(result) == len(np.unique(result)) == count
    return result


def main():
    out = ROOT/'rejector_data'; manifest_path = out/'data_manifest.json'; path = out/'january_rejector_train.npz'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['prepare_sha256'] == pilot_prepare.sha256(__file__)
        assert manifest['npz_sha256'] == pilot_prepare.sha256(path)
        print('REJECTOR_DATA_READY', manifest['npz_sha256'], flush=True)
        return
    out.mkdir(exist_ok=True)
    assert not list(out.iterdir()), 'Refusing to overwrite unmanifested data'
    original = json.loads((ROOT/'data_manifest.json').read_text())
    open_set = json.loads((ROOT/'evaluation/open_set_manifest.json').read_text())
    assert original['source_sha256'] == SOURCE_SHA and original['source_sha256_verified_during_preparation']
    assert SOURCE.stat().st_size == original['source_bytes'] == 3544625537
    assert original['classes'] == open_set['classes'] and original['codes'] == open_set['codes']
    train_path = ROOT/'data/train_seed42.npz'
    assert pilot_prepare.sha256(train_path) == original['artifacts']['train_seed42.npz']
    with np.load(train_path, allow_pickle=False) as archive:
        train = dict(archive)
    known_rows = nested_indices(train['y'], 500, SEED)
    known = {key:value[known_rows] for key,value in train.items()}
    assert len(known['id']) == 10000 and np.array_equal(np.bincount(known['y']), [500]*20)
    unknown_codes = sorted(set(map(int, open_set['app_names'])) - set(original['codes']))
    unknown, quality_counts = runner.raw_month(SOURCE, '202501', unknown_codes)
    counts = {str(code):int((unknown['app'] == code).sum()) for code in unknown_codes}
    selected = []
    for group_index, mask in enumerate([np.isin(unknown['app'], [0,51,52]), ~np.isin(unknown['app'], [0,51,52])]):
        pool = np.flatnonzero(mask)
        selected.extend(pool[balanced_take(unknown['app'][pool], 5000, SEED+1+group_index)])
    selected = np.asarray(selected, dtype=np.int64)
    negative = {key:value[selected] for key,value in unknown.items()}
    negative['app'] = negative['app'].astype(np.int16)
    negative['date'] = negative['date'].astype('U8')
    negative['y'] = np.full(len(selected), -1, dtype=np.int64)
    assert not np.isin(negative['app'], original['codes']).any()
    assert not np.intersect1d(negative['id'], train['id']).size
    arrays = {key:np.concatenate([known[key], negative[key]]) for key in known}
    assert len(arrays['id']) == len(np.unique(arrays['id'])) == 20000
    assert arrays['X'].shape == (20000,3,30) and arrays['X'].dtype == np.int32
    assert np.char.startswith(arrays['date'], '202501').all() and pilot_prepare.quality(arrays['X'])[0].all()
    assert np.array_equal(np.asarray(original['codes'])[arrays['y'][:10000]], arrays['app'][:10000])
    assert all(not value.dtype.hasobject for value in arrays.values())
    evaluation_overlap = {}
    for reference, expected in [(ROOT/'data/validation.npz', original['artifacts']['validation.npz']),
        (ROOT/'evaluation/open_set_202503.npz', open_set['npz_sha256']),
        (ROOT/'february_holdout/february_reserved.npz', json.loads((ROOT/'february_holdout/data_manifest.json').read_text())['npz_sha256'])]:
        assert pilot_prepare.sha256(reference) == expected
        with np.load(reference, allow_pickle=False) as archive:
            overlap = int(np.intersect1d(arrays['id'], archive['id']).size)
        assert overlap == 0
        evaluation_overlap[reference.name] = dict(overlap=overlap, sha256=expected)
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as saved:
        assert set(saved.files) == set(arrays) and all(np.array_equal(saved[k],v) for k,v in arrays.items())
    manifest = dict(status='frozen_rejector_training_data', classes=original['classes'], codes=original['codes'],
        app_names=open_set['app_names'], summary=artifact_summary(arrays), known_rows=10000, extra_negative_labels=10000,
        negative_background_rows=5000, negative_named_app_rows=5000, unknown_source_counts=counts,
        sampled_negative_counts={str(code):int((negative['app'] == code).sum()) for code in unknown_codes},
        known_training_source_sha256=original['artifacts']['train_seed42.npz'], seed=SEED,
        sampling='Known:500 per class from existing seed42 January training. Negatives:5000 background plus5000 named outside-head; round-robin across app codes after within-code shuffling, without replacement.',
        evaluation_overlap=evaluation_overlap, quality_counts=quality_counts,
        source_sha256=SOURCE_SHA, source_bytes=SOURCE.stat().st_size,
        source_integrity='Original source hash already verified; unchanged expected file size checked here',
        prepare_sha256=pilot_prepare.sha256(__file__),
        reused_source_sha256={Path(p).name:pilot_prepare.sha256(p) for p in [runner.__file__,pilot_prepare.__file__,__import__('prepare_loop_data').__file__]},
        npz_sha256=pilot_prepare.sha256(path), npz_bytes=path.stat().st_size,
        interpretation=['Separate supervised-rejection experiment using10000 extra outside-head labels; not label-budget-matched to earlier classifiers.',
            'Existing neural classifiers remain frozen. Detector training uses January only; no February/March examples or scores select these samples.',
            'Known detector examples were already used to train the neural classifiers.',
            'Outside-head app categories are explicitly exposed during rejection training; future evaluation is not globally-unseen-class detection.',
            'Sampling proportions are experimental and do not estimate deployment prevalence.'])
    runner.atomic_json(manifest_path, manifest)
    bundle = ROOT/'rejector_data.zip'
    with zipfile.ZipFile(bundle, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for p in [path, manifest_path]:
            archive.write(p, str(p.relative_to(ROOT)))
    print('REJECTOR_DATA_READY', json.dumps(dict(rows=20000, negative_labels=10000, npz_sha256=manifest['npz_sha256'],
        bundle_bytes=bundle.stat().st_size, bundle_sha256=pilot_prepare.sha256(bundle))), flush=True)


def self_check():
    labels = np.asarray([1]*2+[2]*6+[3]*6)
    chosen = balanced_take(labels, 8, SEED)
    assert np.array_equal(chosen, balanced_take(labels, 8, SEED))
    assert np.array_equal(np.bincount(labels[chosen])[1:], [2,3,3])
    try:
        balanced_take(labels, 15, SEED)
    except ValueError:
        pass
    else:
        raise AssertionError('Sampling with insufficient support accepted')
    print('PASS: deterministic app-balanced sampling, unique rows and insufficient-support rejection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else main()

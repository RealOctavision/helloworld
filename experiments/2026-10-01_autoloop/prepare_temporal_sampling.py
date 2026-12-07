"""Prepare a fixed-200-label temporal ablation; no training or test-score selection.

Run with research/2026-09-22_plan_support/data/.venv/bin/python.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import numpy as np
import tables

from prepare_loop_data import (HERE, ROOT, SOURCE, SOURCE_SHA, SEEDS,
                               artifact_summary, quality, read_selected, sha256)

OUTPUT = HERE / 'temporal_sampling'
MONTHS = [f'2024{month:02d}' for month in range(6, 13)]
QUOTAS = [100 // 7 + (i < 100 % 7) for i in range(7)]


def sample_history(pool, seed, classes):
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(classes):
        for month_index, quota in enumerate(QUOTAS):
            rows = np.flatnonzero((pool['y'] == label) & (pool['month'] == month_index))
            if len(rows) < quota:
                raise ValueError(f'Class {label}, {MONTHS[month_index]}: {len(rows)} eligible, need {quota}')
            selected.extend(rng.permutation(rows)[:quota])
    return np.asarray(selected, dtype=np.int64)


def main():
    manifest_path = OUTPUT / 'data_manifest.json'
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text())
        assert saved['prepare_script_sha256'] == sha256(__file__), 'Preparation script changed'
        for name, expected in saved['artifacts'].items():
            assert sha256(OUTPUT / name) == expected, name
        print('PASS: existing temporal artifacts and preparation script verified')
        return
    OUTPUT.mkdir(exist_ok=True)
    assert not list(OUTPUT.iterdir()), 'Refusing to overwrite unmanifested output'
    original_path = HERE / 'data_manifest.json'
    original = json.loads(original_path.read_text())
    source_claim = SOURCE.parent / 'manifest.json'
    source_asset = next(a for a in json.loads(source_claim.read_text())['assets'] if a['path'] == SOURCE.name)
    assert original['source_sha256_verified_during_preparation'] is True
    assert source_asset['sha256'] == original['source_sha256'] == SOURCE_SHA
    assert SOURCE.stat().st_size == source_asset['bytes'] == original['source_bytes'] == 3544625537
    classes, codes = original['classes'], original['codes']
    assert len(classes) == len(codes) == 20
    assert original['downstream']['train_month'] == '202501'
    assert original['downstream']['validation_month'] == '202502'
    january, excluded, exclusions = {}, [], []
    # Exact representation sets and downstream source IDs are small to load.
    for name in original['artifacts']:
        path = HERE / 'data' / name
        assert sha256(path) == original['artifacts'][name], name
        with np.load(path, allow_pickle=False) as archive:
            ids = archive['id']
            excluded.append(ids)
            exclusions.append(dict(path=str(path.relative_to(ROOT)), fields=['id'], rows=len(ids),
                                   artifact_sha256=original['artifacts'][name],
                                   source_ids_sha256=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest()))
            if name.startswith('train_seed'):
                seed = int(name.removeprefix('train_seed').removesuffix('.npz'))
                assert np.char.startswith(archive['date'], '202501').all()
                assert np.array_equal(np.bincount(archive['y']), [5000] * 20)
                first = np.concatenate([np.flatnonzero(archive['y'] == label)[:100] for label in range(20)])
                january[seed] = {key: archive[key][first] for key in archive.files}
            elif name == 'validation.npz':
                assert len(ids) == 4000 and np.char.startswith(archive['date'], '202502').all()
    # Historical pilot examples were used before this ablation; exclude them too.
    for path, fields in [(ROOT / 'pilot/data/split_seed42.npz', ['id_train', 'id_val']),
                         (SOURCE.parent / 'june_train_ppi4.npz', ['ID'])]:
        with np.load(path, allow_pickle=False) as archive:
            ids = np.concatenate([archive[field].astype(np.uint32) for field in fields])
        excluded.append(ids)
        exclusions.append(dict(path=str(path.relative_to(ROOT)), fields=fields, rows=len(ids),
                               artifact_sha256=sha256(path),
                               source_ids_sha256=hashlib.sha256(ids.astype('<u4').tobytes()).hexdigest()))
    excluded = np.unique(np.concatenate(excluded))
    pools = {key: [] for key in ['day', 'row', 'y', 'month']}
    dates, daily = [], {}
    mapping = np.full(max(codes) + 1, -1, dtype=np.int64)
    mapping[codes] = np.arange(20)
    with tables.open_file(SOURCE, 'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(), key=lambda node: node._v_name):
            date = table._v_name.removeprefix('D')
            if date[:6] not in MONTHS:
                continue
            day_index = len(dates)
            dates.append(date)
            app, ids = table.col('APP'), table.col('ID')
            candidates = np.flatnonzero(np.isin(app, codes) & ~np.isin(ids, excluded))
            good, _ = quality(table.read_coordinates(candidates, field='PPI'))
            rows = candidates[good]
            pools['day'].append(np.full(len(rows), day_index, dtype=np.uint16))
            pools['row'].append(rows.astype(np.uint32))
            pools['y'].append(mapping[app[rows]].astype(np.int64))
            pools['month'].append(np.full(len(rows), MONTHS.index(date[:6]), dtype=np.uint8))
            daily[date] = dict(known_rows=int(np.isin(app, codes).sum()),
                               candidates_after_ID_exclusion=len(candidates), quality_accepted=len(rows))
            if date.endswith('01') or date.endswith('31'):
                print(json.dumps(dict(stage='SCAN', date=date, accepted=len(rows))), flush=True)
        pool = {key: np.concatenate(parts) for key, parts in pools.items()}
        support = {month: np.bincount(pool['y'][pool['month'] == i], minlength=20).tolist()
                   for i, month in enumerate(MONTHS)}
        summaries = {}
        for seed in SEEDS:
            selected = sample_history(pool, seed, 20)
            historical = read_selected(h5, dates, {key: pool[key][selected] for key in ['day', 'row']})
            historical['y'] = pool['y'][selected]
            assert not np.intersect1d(historical['id'], excluded).size
            train = {key: np.concatenate([january[seed][key], historical[key]]) for key in january[seed]}
            order = np.argsort(train['y'], kind='stable')
            train = {key: values[order] for key, values in train.items()}
            assert len(np.unique(train['id'])) == 4000
            assert np.array_equal(np.bincount(train['y']), [200] * 20)
            assert quality(train['X'])[0].all()
            assert np.array_equal(train['app'], np.asarray(codes)[train['y']])
            for label in range(20):
                rows = np.flatnonzero(train['y'] == label)
                assert np.char.startswith(train['date'][rows[:100]], '202501').all()
                for key in train:
                    assert np.array_equal(train[key][rows[:100]], january[seed][key][january[seed]['y'] == label])
                for month, quota in zip(MONTHS, QUOTAS):
                    assert np.char.startswith(train['date'][rows], month).sum() == quota
            name = f'train_seed{seed}.npz'
            np.savez_compressed(OUTPUT / name, **train)
            summaries[name] = dict(artifact_summary(train), per_class_total=200, january_per_class=100,
                                   historical_per_class=100, historical_overlap_with_exclusions=0)
    shutil.copyfile(HERE / 'data/validation.npz', OUTPUT / 'validation.npz')
    assert sha256(OUTPUT / 'validation.npz') == original['artifacts']['validation.npz']
    teacher_path = HERE / 'teacher_results/teacher_summary.json'
    selected_teacher = json.loads(teacher_path.read_text())['selected']['config']
    manifest = dict(classes=classes, codes=codes, seeds=SEEDS, prepare_script_sha256=sha256(__file__),
        source_sha256=SOURCE_SHA, source_bytes=SOURCE.stat().st_size,
        source_sha256_verified_during_preparation=False,
        source_hash_verification='Reuse previously verified source SHA256; current byte size checked; H5 not rehashed',
        verified_source_claim=dict(path=str(original_path.relative_to(ROOT)), sha256=sha256(original_path),
                                   download_manifest_sha256=sha256(source_claim)),
        downstream=dict(per_class_train=200, total_train=4000, january_per_class=100,
                        historical_per_class=100, historical_month_quotas=dict(zip(MONTHS, QUOTAS)),
                        validation_month='202502', validation_per_class=200, valid_training_budget=200,
                        january_sampling='Exact first100 per class from existing nested5000 January artifact',
                        historical_sampling='Seeded uniform permutation per class/month after quality and ID exclusions'),
        preprocessing=dict(X='Original unscaled int32 PPI (IPT,DIR,SIZE), shape(N,3,30); no crop/scale',
                           quality_filter='pilot.prepare_data.quality unchanged', model_inputs=['X']),
        historical_eligible_per_class_by_month=support, daily_quality=daily, exclusions=exclusions,
        reference_separation='June-Dec2024 source tables only; Jan-May2025 reference months disjoint by dated source/global IDs. Exact January/February artifact IDs also excluded from historical samples; reference scores never read.',
        caveat='Label budget is unchanged, but the intervention assumes labeled historical data are available; it changes label availability and temporal composition together.',
        comparison_plan=dict(selected_teacher=selected_teacher, teacher_summary_sha256=sha256(teacher_path),
                             baseline='Existing same-recipe January-only200/class seeds42/43/44',
                             comparison_seeds=SEEDS,
                             selection='February fixed validation only; no March/April/May scores',
                             automatic_training=False),
        summaries=summaries, original_validation_sha256=original['artifacts']['validation.npz'],
        artifacts={path.name: sha256(path) for path in sorted(OUTPUT.glob('*.npz'))})
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(OUTPUT / 'temporal_sampling.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.write(manifest_path, 'data_manifest.json')
        for name in manifest['artifacts']:
            archive.write(OUTPUT / name, name)
    print(json.dumps(dict(stage='TEMPORAL_DATA_READY', artifacts=manifest['artifacts'],
                         zip_sha256=sha256(OUTPUT / 'temporal_sampling.zip'),
                         zip_bytes=(OUTPUT / 'temporal_sampling.zip').stat().st_size), indent=2), flush=True)


def self_check():
    pool = dict(y=np.repeat(np.arange(2), 7 * 30), month=np.tile(np.repeat(np.arange(7), 30), 2))
    selected = sample_history(pool, 42, 2)
    assert np.array_equal(selected, sample_history(pool, 42, 2))
    assert len(np.unique(selected)) == 200
    assert sum(QUOTAS) == 100 and max(QUOTAS) - min(QUOTAS) <= 1
    for label in range(2):
        assert [int(((pool['y'][selected] == label) & (pool['month'][selected] == i)).sum())
                for i in range(7)] == QUOTAS
    try:
        sample_history(dict(y=np.array([0]), month=np.array([0])), 42, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Insufficient monthly support accepted')
    print('PASS: exact balanced monthly quotas, unique reproducible sampling, insufficient-support rejection')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    self_check() if args.self_check else main()

"""Prepare nested January samples and ID-disjoint 2024 representation data.

Run with research/2026-09-22_plan_support/data/.venv/bin/python.
Only one date's PPI is held while scanning; candidate pools contain coordinates.
"""
import argparse
from collections import Counter
import ipaddress
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import numpy as np
import tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pilot.prepare_data import quality, sha256

SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_SHA = '6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'
OLD = ROOT / 'experiments/2026-09-30_a100/prepared'
SEEDS = [42, 43, 44]
PRETRAIN_SEED = 20261001
PER_CLASS = 5000
DOMAIN_LIMIT = 256
DOMAIN_CAP = 500
UNLABELED_ROWS = 100000


def normalized_domain(raw):
    """Reject potentially truncated S50 labels and malformed/IP SNI values."""
    if not raw or len(raw) >= 50:
        return None
    try:
        value = raw.decode('ascii').lower().removesuffix('.')
    except UnicodeDecodeError:
        return None
    labels = value.split('.')
    if len(labels) < 2 or any(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', label) is None
                              for label in labels):
        return None
    try:
        ipaddress.ip_address(value)
    except ValueError:
        return value
    return None


def nested_indices(labels, count, seed):
    # Exact sampling order from experiments/2026-09-30_a100/runner.py.
    rng = np.random.default_rng(seed)
    selected = []
    for label in range(int(labels.max()) + 1):
        rows = np.flatnonzero(labels == label)
        if len(rows) < count:
            raise ValueError(f'Class {label}: {len(rows)} valid rows, need {count}')
        selected.extend(rng.permutation(rows)[:count])
    return np.asarray(selected, dtype=np.int64)


def domain_partitions(labels, seed):
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in range(int(labels.max()) + 1):
        rows = rng.permutation(np.flatnonzero(labels == label))
        if len(rows) < 10:
            raise ValueError('Domain requires at least 10 samples for a 90/10 partition')
        validation_count = max(1, int(round(len(rows) * 0.1)))
        validation.extend(rows[:validation_count])
        train.extend(rows[validation_count:])
    return np.asarray(train, dtype=np.int64), np.asarray(validation, dtype=np.int64)


def read_selected(h5, dates, coordinates):
    """Materialize only chosen coordinates, preserving their sample order."""
    n = len(coordinates['row'])
    result = dict(X=np.empty((n, 3, 30), dtype=np.int32),
                  app=np.empty(n, dtype=np.int16), id=np.empty(n, dtype=np.uint32),
                  date=np.empty(n, dtype='U8'))
    for day_index in np.unique(coordinates['day']):
        chosen = np.flatnonzero(coordinates['day'] == day_index)
        date = dates[int(day_index)]
        table = h5.get_node(f'/flows/D{date}')
        rows = coordinates['row'][chosen]
        result['X'][chosen] = table.read_coordinates(rows, field='PPI')
        result['app'][chosen] = table.read_coordinates(rows, field='APP')
        result['id'][chosen] = table.read_coordinates(rows, field='ID')
        result['date'][chosen] = date
    assert len(np.unique(result['id'])) == n, 'Repeated source ID within artifact'
    assert quality(result['X'])[0].all()
    return result


def artifact_summary(arrays):
    return dict(rows=len(arrays['id']), shape=list(arrays['X'].shape),
                dates=sorted(np.unique(arrays['date']).tolist()),
                source_ids_sha256=__import__('hashlib').sha256(arrays['id'].astype('<u4').tobytes()).hexdigest(),
                fields={key: str(value.dtype) for key, value in arrays.items()})


def main():
    manifest_path = HERE / 'data_manifest.json'
    output = HERE / 'data'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['prepare_script_sha256'] == sha256(__file__), 'Preparation script changed'
        for name, expected in manifest['artifacts'].items():
            assert sha256(output / name) == expected, f'Artifact changed: {name}'
        print('PASS: existing data artifacts and preparation script verified', flush=True)
        return
    output.mkdir(exist_ok=True)
    assert not list(output.glob('*.npz')), 'Refusing to overwrite unmanifested data'
    source_manifest = json.loads((SOURCE.parent / 'manifest.json').read_text())
    source_asset = next(asset for asset in source_manifest['assets'] if asset['path'] == SOURCE.name)
    assert SOURCE.stat().st_size == source_asset['bytes'] == 3544625537
    assert sha256(SOURCE) == source_asset['sha256'] == SOURCE_SHA
    old_manifest = json.loads((OLD / 'data_manifest.json').read_text())
    classes, codes = old_manifest['classes'], old_manifest['codes']
    for name in ['validation.npz', *[f'train_seed{s}.npz' for s in SEEDS]]:
        assert sha256(OLD / name) == old_manifest['artifacts'][name]
    shutil.copyfile(OLD / 'validation.npz', output / 'validation.npz')
    with np.load(output / 'validation.npz', allow_pickle=False) as archive:
        validation = dict(archive)
    assert len(validation['id']) == 4000 and np.char.startswith(validation['date'], '202502').all()

    historical = {key: [] for key in ['day', 'row', 'domain']}
    january = {key: [] for key in ['day', 'row', 'y']}
    domains, domain_counts = {}, Counter()
    daily, dates = {}, []
    rejected_sni = Counter()
    train_ids, summaries, nested_preserved = {}, {}, {}
    with tables.open_file(SOURCE, 'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(), key=lambda node: node._v_name):
            date = table._v_name.removeprefix('D')
            if not ('20240601' <= date <= '20241231' or date.startswith('202501')):
                continue
            day_index = len(dates)
            dates.append(date)
            app = table.col('APP')
            positions = np.flatnonzero(np.isin(app, codes)) if date.startswith('202501') else np.arange(len(app))
            x = table.read_coordinates(positions, field='PPI')
            good, reasons = quality(x)
            daily[date] = dict(table_rows=int(table.nrows), candidates=len(x), accepted=int(good.sum()),
                               rejection_reasons_overlap={key: int(value.sum()) for key, value in reasons.items()})
            positions = positions[good]
            destination = january if date.startswith('202501') else historical
            destination['day'].append(np.full(len(positions), day_index, dtype=np.uint16))
            destination['row'].append(positions.astype(np.uint32))
            if destination is january:
                destination['y'].append(np.asarray([codes.index(int(code)) for code in app[positions]], dtype=np.int16))
            else:
                raw_sni = table.read_coordinates(positions, field='QUIC_SNI')
                unique, inverse, counts = np.unique(raw_sni, return_inverse=True, return_counts=True)
                mapping = np.full(len(unique), -1, dtype=np.int32)
                for index, (raw, count) in enumerate(zip(unique, counts)):
                    domain = normalized_domain(raw)
                    if domain is None:
                        reason = 'empty' if not raw else 'length_ge50' if len(raw) >= 50 else 'invalid_hostname'
                        rejected_sni[reason] += int(count)
                        continue
                    if domain not in domains:
                        domains[domain] = len(domains)
                    mapping[index] = domains[domain]
                    domain_counts[domain] += int(count)
                destination['domain'].append(mapping[inverse])
            del x
            if date.endswith('01') or date.endswith('31'):
                print(json.dumps(dict(stage='SCAN', date=date, accepted=len(positions))), flush=True)

        january = {key: np.concatenate(value) for key, value in january.items()}
        counts = np.bincount(january['y'], minlength=len(classes))
        assert counts.min() >= PER_CLASS
        for seed in SEEDS:
            selected = nested_indices(january['y'], PER_CLASS, seed)
            train = read_selected(h5, dates, {key: value[selected] for key, value in january.items()})
            train['y'] = january['y'][selected].astype(np.int64)
            assert np.array_equal(np.bincount(train['y']), [PER_CLASS] * len(classes))
            assert not np.intersect1d(train['id'], validation['id']).size
            with np.load(OLD / f'train_seed{seed}.npz', allow_pickle=False) as old:
                for label in range(len(classes)):
                    first = np.flatnonzero(train['y'] == label)[:1000]
                    previous = np.flatnonzero(old['y'] == label)
                    for key in old.files:
                        assert np.array_equal(train[key][first], old[key][previous]), f'Nested {seed}/{label}/{key} differs'
            name = f'train_seed{seed}.npz'
            np.savez_compressed(output / name, **train)
            summaries[name] = artifact_summary(train)
            nested_preserved[str(seed)] = dict(first_1000_per_class_all_fields_exact=True, budgets=[50, 200, 1000, 5000])
            train_ids[str(seed)] = train['id'].copy()
            print(json.dumps(dict(stage='JANUARY_SAVED', seed=seed, rows=len(train['id']))), flush=True)
        del january, train

        historical = {key: np.concatenate(value) for key, value in historical.items()}
        selected_domains = [domain for domain, count in sorted(domain_counts.items(), key=lambda item: (-item[1], item[0]))
                            if count >= 10][:DOMAIN_LIMIT]
        domain_rows, domain_labels = [], []
        rng = np.random.default_rng(PRETRAIN_SEED)
        for label, domain in enumerate(selected_domains):
            candidates = np.flatnonzero(historical['domain'] == domains[domain])
            chosen = rng.permutation(candidates)[:DOMAIN_CAP]
            domain_rows.extend(chosen)
            domain_labels.extend([label] * len(chosen))
        domain_rows = np.asarray(domain_rows, dtype=np.int64)
        domain_labels = np.asarray(domain_labels, dtype=np.int64)
        assert len(domain_rows) >= 1000, 'Insufficient historical domain supervision'
        domain_data = read_selected(h5, dates, {key: value[domain_rows] for key, value in historical.items()})
        domain_data['y_domain'] = domain_labels
        domain_data['y'] = domain_labels
        domain_train, domain_validation = domain_partitions(domain_labels, PRETRAIN_SEED + 1)
        for name, selected in [('domain_pretrain_train.npz', domain_train),
                               ('domain_pretrain_validation.npz', domain_validation)]:
            arrays = {key: value[selected] for key, value in domain_data.items()}
            np.savez_compressed(output / name, **arrays)
            summaries[name] = artifact_summary(arrays)

        # Sample independently within each month, excluding all supervised source rows.
        available = np.ones(len(historical['row']), dtype=bool)
        available[domain_rows] = False
        lookup = np.full(len(domains), -1, dtype=np.int64)
        for label, domain in enumerate(selected_domains):
            lookup[domains[domain]] = label
        selected = []
        month_counts = {}
        rng = np.random.default_rng(PRETRAIN_SEED + 2)
        months = [f'2024{month:02d}' for month in range(6, 13)]
        for index, month in enumerate(months):
            day_indices = [i for i, date in enumerate(dates) if date.startswith(month)]
            candidates = np.flatnonzero(available & np.isin(historical['day'], day_indices))
            quota = UNLABELED_ROWS // len(months) + (index < UNLABELED_ROWS % len(months))
            assert len(candidates) >= quota, f'{month}: insufficient unlabeled support'
            chosen = rng.permutation(candidates)[:quota]
            selected.extend(chosen)
            month_counts[month] = dict(available_after_domain_exclusion=len(candidates), sampled=len(chosen))
        selected = np.asarray(selected, dtype=np.int64)
        pretrain = read_selected(h5, dates, {key: value[selected] for key, value in historical.items()})
        original_domains = historical['domain'][selected]
        pretrain['y_domain'] = np.where(original_domains >= 0, lookup[np.maximum(original_domains, 0)], -1)
        assert len(pretrain['id']) <= 200000
        assert not np.intersect1d(pretrain['id'], domain_data['id']).size
        downstream_ids = np.unique(np.concatenate([validation['id'], *train_ids.values()]))
        assert not np.intersect1d(downstream_ids, domain_data['id']).size
        assert not np.intersect1d(downstream_ids, pretrain['id']).size
        assert not np.intersect1d(domain_data['id'][domain_train], domain_data['id'][domain_validation]).size
        np.savez_compressed(output / 'pretrain_2024.npz', **pretrain)
        summaries['pretrain_2024.npz'] = artifact_summary(pretrain)
        summaries['validation.npz'] = artifact_summary(validation)

    manifest = dict(source_sha256=SOURCE_SHA, source_bytes=SOURCE.stat().st_size,
                    source_sha256_verified_during_preparation=True,
                    prepare_script_sha256=sha256(__file__), classes=classes, codes=codes,
                    downstream=dict(train_month='202501', validation_month='202502', per_class_train=PER_CLASS,
                                    validation_per_class=200, seeds=SEEDS, nested_preserved=nested_preserved,
                                    january_eligible_counts=dict(zip(classes, counts.astype(int).tolist())),
                                    sampling='numpy.default_rng(seed).permutation per class over ascending date/table row'),
                    representation=dict(months=months, unlabeled_rows=len(pretrain['id']),
                                        unlabeled_seed=PRETRAIN_SEED + 2, unlabeled_month_counts=month_counts,
                                        unlabeled_sampling='Equal month quotas; uniform without replacement among quality rows; supervised domain rows excluded',
                                        domain_seed=PRETRAIN_SEED, split_seed=PRETRAIN_SEED + 1,
                                        qualifying_domains_ge10=sum(count >= 10 for count in domain_counts.values()),
                                        all_clean_domains=len(domain_counts), selected_domains=len(selected_domains),
                                        domain_classes=selected_domains,
                                        domain_eligible_counts=[domain_counts[domain] for domain in selected_domains],
                                        domain_sampled_counts=np.bincount(domain_labels).tolist(),
                                        domain_train_counts=np.bincount(domain_labels[domain_train]).tolist(),
                                        domain_validation_counts=np.bincount(domain_labels[domain_validation]).tolist(),
                                        domain_rows=len(domain_rows), domain_train_rows=len(domain_train), domain_validation_rows=len(domain_validation),
                                        domain_sampling='Top up to 256 quality-eligible domains with >=10 rows; uniform max500 per domain',
                                        domain_split='Per-domain randomized 90/10 within 2024; same domains appear in both splits, not class-disjoint; no temporal-generalization claim',
                                        y_domain_unknown=-1, unlabeled_known_domain_rows=int((pretrain['y_domain'] >= 0).sum()),
                                        rejected_sni_quality_rows=dict(rejected_sni),
                                        sni_policy='QUIC_SNI S50: exclude empty/length>=50, strict ASCII hostnames, reject IP/whitespace, lowercase and remove one trailing dot'),
                    preprocessing=dict(X='Original unscaled int32 PPI (IPT,DIR,SIZE), shape(N,3,30); no crop/scale',
                                       quality_filter='pilot.prepare_data.quality unchanged',
                                       source_sni_is_model_input=False, model_inputs=['X'],
                                       labels='SNI-derived domain labels for representation supervision only; downstream y retains app mapping'),
                    separation=dict(source_ID_checks_passed=True, domain_train_validation_overlap=0,
                                    unlabeled_domain_supervised_overlap=0, historical_downstream_overlap=0,
                                    train_validation_overlap=0, no_2025_test_source_tables_read=True),
                    read_tables=[f'/flows/D{date}' for date in dates], daily_quality=daily,
                    summaries=summaries, original_data_manifest_sha256=sha256(OLD / 'data_manifest.json'),
                    original_validation_sha256=old_manifest['artifacts']['validation.npz'],
                    artifacts={path.name: sha256(path) for path in sorted(output.glob('*.npz'))},
                    environment=dict(numpy=np.__version__, tables=tables.__version__))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    with zipfile.ZipFile(output / 'autoloop_data.zip', 'w', compression=zipfile.ZIP_STORED) as archive:
        archive.write(manifest_path, 'data_manifest.json')
        for name in manifest['artifacts']:
            archive.write(output / name, name)
    print(json.dumps(dict(stage='DATA_READY', domain_classes=len(selected_domains),
                          domain_train=len(domain_train), domain_validation=len(domain_validation),
                          unlabeled=len(pretrain['id']), files={path.name: path.stat().st_size for path in sorted(output.iterdir())}), indent=2), flush=True)


def self_check():
    assert normalized_domain(b'WWW.Example.COM.') == 'www.example.com'
    for value in [b'', b'a' * 50, b'a b.com', b'-a.com', b'a..com', b'127.0.0.1', b'localhost', b'a.com..', b'\xff.com']:
        assert normalized_domain(value) is None, value
    labels = np.repeat(np.arange(3), 12)
    small = nested_indices(labels, 3, 42)
    large = nested_indices(labels, 10, 42)
    assert all(np.array_equal(small[labels[small] == label], large[labels[large] == label][:3]) for label in range(3))
    train, validation = domain_partitions(labels, 42)
    assert not np.intersect1d(train, validation).size
    assert len(train) + len(validation) == len(labels)
    assert set(labels[train]) == set(labels[validation]) == {0, 1, 2}
    print('PASS: clean SNI, nested subsets, stratified same-domain ID-disjoint split')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    if parser.parse_args().self_check:
        self_check()
    else:
        main()

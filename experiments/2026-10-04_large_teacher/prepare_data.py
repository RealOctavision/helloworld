"""Prepare uncapped January domain supervision and a common downstream comparison.

Run with research/2026-09-22_plan_support/data/.venv/bin/python.
Only January source tables and the existing January/February cached split are read.
The source is the public XS subset, not every flow in the original dataset.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import tables

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pilot.prepare_data import quality, sha256

_spec = importlib.util.spec_from_file_location(
    'old_prepare_loop_data', ROOT / 'experiments/2026-10-01_autoloop/prepare_loop_data.py')
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
normalized_domain = _old.normalized_domain

SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_SHA = '6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab'
OLD = ROOT / 'experiments/2026-10-01_autoloop'
OUTPUT = HERE / 'data'


def clipped_hashes(raw):
    """SHA256 of exact model inputs: clip all 30 packets, retain zero padding."""
    clipped = np.array(raw, dtype='<i4', copy=True)
    np.clip(clipped[:, 0], 0, 65000, out=clipped[:, 0])
    np.clip(clipped[:, 2], 1, 1500, out=clipped[:, 2])
    padding = clipped[:, 1] == 0
    clipped[:, 0][padding] = 0
    clipped[:, 2][padding] = 0
    return np.asarray([hashlib.sha256(row.tobytes()).hexdigest() for row in clipped], dtype='S64')


def subset(arrays, keep):
    return {key: value[keep] for key, value in arrays.items()}


def summary(arrays, class_count):
    return dict(rows=len(arrays['id']), shape=list(arrays['X'].shape),
                dates=sorted(np.unique(arrays['date']).tolist()),
                class_counts=np.bincount(arrays['y'], minlength=class_count).tolist(),
                source_ids_sha256=hashlib.sha256(arrays['id'].astype('<u4').tobytes()).hexdigest(),
                fields={key: str(value.dtype) for key, value in arrays.items()})


def load_cached(name, manifest):
    path = OLD / 'data' / name
    assert sha256(path) == manifest['artifacts'][name], f'Cached artifact changed: {name}'
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def main(output=OUTPUT, domain_limit=256):
    output = Path(output)
    manifest_path = output / 'data_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest['prepare_script_sha256'] == sha256(__file__), 'Preparation script changed'
        assert manifest['config']['domain_limit'] == domain_limit
        for name, expected in manifest['artifacts'].items():
            assert sha256(output / name) == expected, f'Artifact changed: {name}'
        print(json.dumps(dict(stage='EXISTING_VERIFIED', output=str(output))), flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    assert not list(output.glob('*.npz')), 'Refusing to overwrite unmanifested artifacts'
    source_manifest = json.loads((SOURCE.parent / 'manifest.json').read_text())
    source_asset = next(asset for asset in source_manifest['assets'] if asset['path'] == SOURCE.name)
    assert SOURCE.stat().st_size == source_asset['bytes'] == 3544625537
    assert sha256(SOURCE) == source_asset['sha256'] == SOURCE_SHA
    old_manifest = json.loads((OLD / 'data_manifest.json').read_text())
    classes, codes = old_manifest['classes'], old_manifest['codes']
    downstream_original = load_cached('train_seed42.npz', old_manifest)
    validation = load_cached('validation.npz', old_manifest)
    assert len(downstream_original['id']) == 100000
    assert len(validation['id']) == 4000
    assert np.char.startswith(downstream_original['date'], '202501').all()
    assert np.char.startswith(validation['date'], '202502').all()
    feb_hashes = clipped_hashes(validation['X'])
    downstream_hashes_original = clipped_hashes(downstream_original['X'])
    downstream_rejected = np.isin(downstream_hashes_original, feb_hashes)
    downstream = subset(downstream_original, ~downstream_rejected)
    downstream_hashes = downstream_hashes_original[~downstream_rejected]
    assert not np.intersect1d(downstream['id'], validation['id']).size

    pools = {key: [] for key in ['X', 'app', 'id', 'date', 'row', 'domain_index']}
    domains, train_domain_counts, invalid_sni, daily = {}, Counter(), Counter(), {}
    read_tables = []
    with tables.open_file(SOURCE, 'r') as h5:
        for table in sorted(h5.root.flows._f_iter_nodes(), key=lambda node: node._v_name):
            date = table._v_name.removeprefix('D')
            if not date.startswith('202501'):
                continue
            read_tables.append(table._v_pathname)
            x = table.col('PPI')
            good, reasons = quality(x)
            rows = np.flatnonzero(good)
            raw_sni = table.read_coordinates(rows, field='QUIC_SNI')
            unique, inverse, counts = np.unique(raw_sni, return_inverse=True, return_counts=True)
            mapping = np.full(len(unique), -1, dtype=np.int32)
            for index, (raw, count) in enumerate(zip(unique, counts)):
                domain = normalized_domain(raw)
                if domain is None:
                    reason = 'empty' if not raw else 'length_ge50' if len(raw) >= 50 else 'invalid_hostname'
                    invalid_sni[reason] += int(count)
                    continue
                if domain not in domains:
                    domains[domain] = len(domains)
                mapping[index] = domains[domain]
                if date <= '20250124':
                    train_domain_counts[domain] += int(count)
            domain_indices = mapping[inverse]
            clean = domain_indices >= 0
            rows, domain_indices = rows[clean], domain_indices[clean]
            pools['X'].append(x[rows])
            pools['app'].append(table.read_coordinates(rows, field='APP').astype(np.int16))
            pools['id'].append(table.read_coordinates(rows, field='ID').astype(np.uint32))
            pools['date'].append(np.full(len(rows), date, dtype='U8'))
            pools['row'].append(rows.astype(np.uint32))
            pools['domain_index'].append(domain_indices)
            daily[date] = dict(table_rows=int(table.nrows), quality_accepted=int(good.sum()),
                               clean_domain_rows=len(rows),
                               rejection_reasons_overlap={key: int(value.sum()) for key, value in reasons.items()})
            print(json.dumps(dict(stage='JANUARY_SCAN', date=date, rows=len(rows))), flush=True)
    data = {key: np.concatenate(value) for key, value in pools.items()}
    del pools
    selected_domains = [domain for domain, count in sorted(train_domain_counts.items(),
                        key=lambda item: (-item[1], item[0])) if count >= 10][:domain_limit]
    assert len(selected_domains) >= 2
    lookup = np.full(len(domains), -1, dtype=np.int64)
    for label, domain in enumerate(selected_domains):
        lookup[domains[domain]] = label
    labels = lookup[data.pop('domain_index')]
    data['y'] = labels
    data = subset(data, labels >= 0)
    assert len(np.unique(data['id'])) == len(data['id'])
    hashes = clipped_hashes(data['X'])
    early = data['date'] <= '20250124'
    late = ~early
    matches_feb = np.isin(hashes, feb_hashes)
    matches_downstream = np.isin(hashes, downstream_hashes)
    downstream_id = np.isin(data['id'], downstream['id'])
    # Keep the existing downstream sample order; reserve separate late-January
    # rows for selecting the pretraining checkpoint before downstream training.
    pretrain_val_keep = late & ~matches_feb & ~matches_downstream & ~downstream_id
    val_hashes = hashes[pretrain_val_keep]
    matches_pretrain_val = np.isin(hashes, val_hashes)
    pretrain_train_keep = early & ~matches_feb & ~matches_pretrain_val
    pretrain_train = subset(data, pretrain_train_keep)
    pretrain_val = subset(data, pretrain_val_keep)
    assert len(pretrain_train['id']) and len(pretrain_val['id'])
    assert np.bincount(pretrain_train['y'], minlength=len(selected_domains)).min() > 0
    for heldout in [validation, pretrain_val]:
        for training in [downstream, pretrain_train]:
            assert not np.intersect1d(training['id'], heldout['id']).size
    assert not np.intersect1d(hashes[pretrain_train_keep], val_hashes).size
    assert not np.intersect1d(downstream_hashes, val_hashes).size
    assert not np.intersect1d(hashes[pretrain_train_keep], feb_hashes).size
    assert not np.intersect1d(downstream_hashes, feb_hashes).size

    artifacts = {'domain_pretrain_train.npz': pretrain_train,
                 'domain_pretrain_validation.npz': pretrain_val,
                 'train_seed42.npz': downstream, 'validation.npz': validation}
    summaries = {}
    for name, arrays in artifacts.items():
        if name == 'validation.npz':
            shutil.copyfile(OLD / 'data' / name, output / name)
        else:
            np.savez_compressed(output / name, **arrays)
        summaries[name] = summary(arrays, len(selected_domains) if name.startswith('domain_') else len(classes))
        print(json.dumps(dict(stage='SAVED', name=name, rows=len(arrays['id']), bytes=(output / name).stat().st_size)), flush=True)
    manifest = dict(
        config=dict(domain_limit=domain_limit, pretrain_train_dates=['20250101', '20250124'],
                    pretrain_validation_dates=['20250125', '20250131'], seed=42,
                    sampling='No per-domain or overall row cap; all eligible rows of train-selected domains',
                    clipping='All 30 packets; IPT [0,65000], size [1,1500], zero padding restored; no 1-second crop'),
        classes=classes, codes=codes, domain_classes=selected_domains,
        source_path=str(SOURCE.relative_to(ROOT)), source_sha256=SOURCE_SHA,
        source_bytes=SOURCE.stat().st_size, source_sha256_verified_during_preparation=True,
        source_scope='Public CESNET-QUICEXT-25-XS subset; January 2025 only, not the complete original January dataset',
        prepare_script_sha256=sha256(__file__),
        original_data_manifest_sha256=sha256(OLD / 'data_manifest.json'),
        original_artifacts={name: old_manifest['artifacts'][name] for name in ['train_seed42.npz', 'validation.npz']},
        downstream=dict(original_rows=100000, retained_rows=len(downstream['id']),
                        original_order_and_all_fields_preserved_for_retained_rows=True,
                        removed_exact_clipped_matches_to_february=int(downstream_rejected.sum()),
                        original_removed_class_counts=np.bincount(downstream_original['y'][downstream_rejected], minlength=len(classes)).tolist(),
                        validation_exact_original_4000=True),
        pretraining=dict(domain_selection='Top domains by quality rows on January 1–24 only; >=10 rows; ties lexical',
                         domain_selection_train_counts=[train_domain_counts[name] for name in selected_domains],
                         qualifying_train_domains_ge10=sum(count >= 10 for count in train_domain_counts.values()),
                         rows_before_exclusions=dict(train=int(early.sum()), validation=int(late.sum())),
                         exclusion_reasons_overlap=dict(train_matches_february=int((early & matches_feb).sum()),
                                                        train_matches_pretrain_validation=int((early & matches_pretrain_val).sum()),
                                                        validation_matches_february=int((late & matches_feb).sum()),
                                                        validation_matches_downstream_train=int((late & matches_downstream).sum()),
                                                        validation_downstream_id=int((late & downstream_id).sum())),
                         validation_classes_with_zero_rows=np.flatnonzero(np.bincount(pretrain_val['y'], minlength=len(selected_domains)) == 0).tolist(),
                         invalid_sni_reasons=invalid_sni),
        separation=dict(all_training_vs_heldout_source_ids_disjoint=True,
                        all_training_vs_heldout_exact_clipped_inputs_disjoint=True,
                        pretrain_validation_excludes_downstream_training_ids_and_inputs=True,
                        pretrain_downstream_training_source_id_overlap=int(np.intersect1d(pretrain_train['id'], downstream['id']).size),
                        pretrain_downstream_training_shared_clipped_inputs=int(np.intersect1d(hashes[pretrain_train_keep], downstream_hashes).size),
                        pretrain_downstream_overlap_allowed='Both are training data; heldout data excluded from both',
                        no_2025_march_or_later_source_tables_read=True),
        read_tables=read_tables, daily_quality=daily, summaries=summaries,
        artifacts={name: sha256(output / name) for name in artifacts},
        environment=dict(numpy=np.__version__, tables=tables.__version__))
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(dict(stage='DATA_READY', output=str(output),
                         rows={name: item['rows'] for name, item in summaries.items()})), flush=True)


def self_check():
    raw = np.zeros((4, 3, 30), dtype=np.int32)
    raw[:, 1, :2] = [1, -1]
    raw[:, 2, :2] = [1200, 1501]
    raw[:, 0, :2] = [0, 65001]
    raw[1, 2, 1] = 9000
    raw[2, 0, 1] = 99999
    raw[3, 2, 0] = 1300
    signatures = clipped_hashes(raw)
    assert signatures[0] == signatures[1] == signatures[2]
    assert signatures[0] != signatures[3]
    assert raw[0, 2, 1] == 1501, 'Hashing must preserve stored raw input'
    assert normalized_domain(b'WWW.Example.COM.') == 'www.example.com'
    assert normalized_domain(b'127.0.0.1') is None
    assert normalized_domain(b'a' * 50) is None
    print('PASS: clipped-input duplicate detection and clean-SNI rules')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--domain-limit', type=int, default=256)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        assert 2 <= args.domain_limit <= 256
        main(args.output, args.domain_limit)

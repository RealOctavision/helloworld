"""Reconstruct I's exact G training draws, collapsing repeated indices only.

No model loading/forwards, optimization, captures, development, reference or
calibration input reads. Different indices with identical features stay distinct.
"""
from collections import Counter
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-03_domain_adaptation'))
import train_pilot as base

DESIGN_SHA = 'f60bf7b8a1f6a4930f4b66d9552dfe958ce35328f36b79ca781692dc092937d5'
GROUPS = ['source_known', 'native_known', 'source_OE', 'native_OE']
TOTALS = [4800, 1600, 4800, 1600]


def collapse_indices(draws, pool_size):
    """Return sorted distinct indices and exact empirical draw multiplicities."""
    draws = np.asarray(draws)
    assert draws.dtype == np.int64 and draws.size and np.all((draws >= 0) & (draws < pool_size))
    flat = draws.reshape(-1)
    indices, inverse, counts = np.unique(flat, return_inverse=True, return_counts=True)
    indices, counts = indices.astype(np.int64), counts.astype(np.int64)
    assert np.array_equal(indices[inverse], flat)
    assert np.array_equal(np.bincount(inverse, minlength=len(indices)), counts)
    assert int(counts.sum()) == flat.size and np.all(counts > 0)
    return indices, counts, dict(draw_shape=list(draws.shape), total_draws=int(flat.size),
        unique_indices=len(indices), full_draw_indices_sha256=base.ARRAY_SHA(draws, '<i8'),
        ordered_unique_indices_sha256=base.ARRAY_SHA(indices, '<i8'),
        multiplicities_sha256=base.ARRAY_SHA(counts, '<i8'),
        exact_draw_order_reconstructs=True, exact_multiplicities_reconstruct=True)


def prepare_seed(plan, seed):
    """Return normalized X, y, multiplicity, group, rows and an auditable receipt.

    plan.paths: design, original_design, protocol, native_pool,
    native_pool_manifest, G_training_plan. per_seed entries extend G with
    control_G_register, control_G_metrics, native_schedule (as in H's plan).
    Every accessed file/helper must be bound in plan.sources_sha256.
    """
    seed = int(seed)
    assert seed in [42, 43, 44]
    accessed = {}

    def verified(relative, expected=None):
        path = Path(relative)
        path = path if path.is_absolute() else ROOT/path
        key = str(path.resolve().relative_to(ROOT))
        assert key in plan['sources_sha256'], 'Unregistered training input/helper: ' + key
        digest = base.verified(path, plan['sources_sha256'][key])
        if expected is not None:
            assert digest == expected, 'Training provenance changed: ' + key
        accessed[key] = digest
        return path

    def path(name):
        return verified(plan['paths'][name])

    def arrays(file):
        with np.load(file, allow_pickle=False) as data:
            return {key:data[key] for key in data.files}

    for module in [base, base.r, base.r.runner, base.r.runner.legacy,
                   sys.modules[base.mixture.__module__], sys.modules[base.r.cropped.__module__]]:
        verified(Path(module.__file__))
    verified(Path(__file__))
    design_path = path('design')
    assert base.SHA(design_path) == DESIGN_SHA
    design = base.READ(design_path)
    assert design['arm'] == 'I_train_fit' and design['seeds'] == [42, 43, 44]
    protocol = base.READ(path('protocol'))
    original = base.READ(path('original_design'))
    g_plan_path = path('G_training_plan')
    g_plan = base.READ(g_plan_path)
    entry, g_entry = plan['per_seed'][str(seed)], g_plan['per_seed'][str(seed)]
    assert all(entry[key] == value for key, value in g_entry.items()), 'G perseed recipe changed'
    assert entry['initial_model'] == protocol['seeds'][str(seed)]['models']['original']
    base.r.runner.legacy.CLASSES = protocol['class_order']
    register_path = verified(entry['control_G_register'])
    register = base.READ(register_path)
    control = base.READ(verified(entry['control_G_metrics']))
    assert control['status'] == 'complete' and control['arm'] == 'G' and control['steps'] == 100
    assert base.SHA(register_path) == control['identity']['training_register_sha256']
    assert register['identity']['plan_sha256'] == base.SHA(g_plan_path)
    assert register['seed'] == control['seed'] == seed
    assert register['config'] == control['config'] == entry['config']
    expected_equivalence = register['source_equivalence']

    # Reuse G's exact deterministic mixture/crop/clip, without source_data's
    # validation.npz read. Only training-source files are opened here.
    raw_path = verified(entry['source_raw_path'])
    raw = arrays(raw_path)
    assert raw['X'].shape == (100000, 3, 30) and raw['X'].dtype == np.int32
    assert np.array_equal(np.bincount(raw['y'], minlength=20), [5000]*20)
    assert len(np.unique(raw['id'])) == 100000 and np.char.startswith(raw['date'], '202501').all()
    class_manifest = base.READ(verified(entry['initial_model']['class_order_source']))
    assert class_manifest['seed'] == seed and class_manifest['classes'] == protocol['class_order']
    recreated, mask = base.mixture(raw, budget=5000)
    changed = int(np.any(recreated['X'] != raw['X'], axis=(1, 2)).sum())
    assert int(mask.sum()) == 25000
    if seed == 42:
        known = original['source_known']
        assert entry['source_augmented_path'] is None
        assert entry['source_raw_path'] == known['path'] and base.SHA(raw_path) == known['sha256']
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **recreated)
        augmented_sha = hashlib.sha256(buffer.getvalue()).hexdigest()
        assert augmented_sha == known['augmented_original_npz_sha256_verified_in_memory']
        assert base.ARRAY_SHA(recreated['X'], '<i4') == known['augmented_raw_X_sha256']
        assert hashlib.sha256(mask.tobytes()).hexdigest() == known['mask_sha256']
        assert augmented_sha == expected_equivalence['recreated_original_mix25_sha256']
        assert changed == expected_equivalence['source_augmentation_changed']
    else:
        augmented_path = verified(entry['source_augmented_path'])
        saved = arrays(augmented_path)
        assert set(saved) == set(recreated) and all(np.array_equal(saved[k], recreated[k]) for k in saved)
        augmented_sha = base.SHA(augmented_path)
        assert base.SHA(raw_path) == class_manifest['original_sha256'] == expected_equivalence['source_raw_sha256']
        assert augmented_sha == class_manifest['artifacts'][f'train_seed{seed}.npz'] == expected_equivalence['source_augmented_sha256']
        assert hashlib.sha256(mask.tobytes()).hexdigest() == class_manifest['mask_sha256']
        assert int(mask.sum()) == class_manifest['selected_augmented_rows'] == expected_equivalence['augmented_rows']
        assert changed == class_manifest['changed_rows'] == expected_equivalence['changed_rows']
        assert base.ARRAY_SHA(raw['id'], '<u4') == expected_equivalence['source_ids_sha256']
        del saved
    source500 = base.r.cropped(recreated['X'], 500)
    assert base.ARRAY_SHA(source500, '<i4') == expected_equivalence['source_raw500_sha256']
    outside = original['source_outside']
    outside_path = verified(outside['path'], outside['sha256'])
    negatives = arrays(outside_path)
    eligible = negatives['y'] < 0
    outside_file_indices = np.flatnonzero(eligible)
    assert eligible.sum() == 10000 and np.char.startswith(negatives['date'][eligible], '202501').all()
    assert not np.intersect1d(raw['id'], negatives['id'][eligible]).size
    negative500 = base.r.cropped(negatives['X'][eligible], 500)
    negative_sha = base.ARRAY_SHA(negative500, '<i4')
    assert negative_sha == outside['raw500_X_sha256']
    assert negative_sha == expected_equivalence['outside_raw500_sha256' if seed == 42 else 'source_outside_raw500_sha256']
    assert base.ARRAY_SHA(negatives['id'][eligible], '<u4') == outside['training_ids_little_endian_uint32_sha256']

    pool_path, pool_manifest_path = path('native_pool'), path('native_pool_manifest')
    pool, pool_manifest = arrays(pool_path), base.READ(pool_manifest_path)
    assert pool_manifest['status'] == 'complete'
    assert base.SHA(pool_path) == pool_manifest['native_pool_sha256'] == control['identity']['native_pool_sha256']
    assert base.SHA(pool_manifest_path) == control['identity']['native_pool_manifest_sha256']
    pool_rows = pool_manifest['rows']
    assert pool['X'].shape == (58, 3, 30) and pool['X'].dtype == np.int32
    assert np.array_equal(pool['y'], [row['y'] for row in pool_rows])
    assert all(row['split'] == 'train' and row['known'] == (row['y'] >= 0) for row in pool_rows)
    assert len({row['id'] for row in pool_rows}) == 58 and len({row['capture_id'] for row in pool_rows}) == 56
    assert int((pool['y'] >= 0).sum()) == 34 and int((pool['y'] == -1).sum()) == 24
    draws_path, native_path = verified(entry['base_schedule']), verified(entry['native_schedule'])
    assert base.SHA(draws_path) == control['identity']['base_schedule_sha256']
    assert base.SHA(native_path) == control['identity']['expanded_native_schedule_sha256']
    draws, native = arrays(draws_path), arrays(native_path)
    schedules = [draws['common_source'], native['known_indices'], draws['outside'][:, :48], native['outside_indices']]
    assert [x.shape for x in schedules] == [(100, 48), (100, 16), (100, 48), (100, 16)]
    assert np.array_equal(raw['y'][schedules[0]], draws['common_labels'])
    assert np.array_equal(pool['y'][schedules[1]], draws['native_labels'])
    assert np.array_equal(native['known_labels'], draws['native_labels'])
    assert (pool['y'][schedules[3]] == -1).all()
    assert base.ARRAY_SHA(schedules[0], '<i8') == register['source_known_indices_sha256']
    assert base.ARRAY_SHA(schedules[2], '<i8') == register['source_outside_indices_sha256']
    assert base.ARRAY_SHA(np.concatenate([draws['common_labels'], draws['native_labels']], axis=1), '<i8') == register['known_labels_sha256']

    tensors = [base.r.runner.clip(source500), base.r.runner.clip(pool['X']),
               base.r.runner.clip(negative500), None]
    tensors[3] = tensors[1]
    labels = [raw['y'], pool['y'], np.full(10000, -1, np.int64), pool['y']]
    X, y, multiplicity, group, rows, role_receipts = [], [], [], [], [], []
    for role, schedule in enumerate(schedules):
        indices, counts, role_receipt = collapse_indices(schedule, len(tensors[role]))
        assert int(counts.sum()) == TOTALS[role]
        X.append(tensors[role][indices])
        y.append(labels[role][indices].astype(np.int64))
        multiplicity.append(counts)
        group.append(np.full(len(indices), role, np.int64))
        for index, count in zip(indices.tolist(), counts.tolist()):
            metadata = dict(id=f'{GROUPS[role]}:{index}', group=role, group_name=GROUPS[role],
                input_index=index, y=int(labels[role][index]), multiplicity=count)
            if role in [1, 3]:
                native_row = pool_rows[index]
                metadata.update(native_id=native_row['id'], capture_id=native_row['capture_id'],
                    capture_session_id=native_row['capture_id'], service=native_row['service'],
                    known=native_row['known'], mode=native_row['mode'], endpoint_role=native_row['role'],
                    pool_source=native_row['pool_source'], native_pool_index=index, split='train')
            else:
                file_index = index if role == 0 else int(outside_file_indices[index])
                source_array = raw if role == 0 else negatives
                metadata.update(source_id=int(source_array['id'][file_index]), source_file_row=file_index,
                    source_path=entry['source_raw_path'] if role == 0 else outside['path'],
                    known=role == 0, class_name=protocol['class_order'][metadata['y']] if role == 0 else None,
                    split='train')
            rows.append(metadata)
        role_receipts.append(dict(group=role, group_name=GROUPS[role], **role_receipt))
    X = np.ascontiguousarray(np.concatenate(X), dtype=np.float32)
    y, multiplicity, group = [np.concatenate(parts).astype(np.int64) for parts in [y, multiplicity, group]]
    assert X.shape == (len(rows), 3, 30) and np.isfinite(X).all()
    assert np.array_equal(y >= 0, group < 2)
    assert [int(multiplicity[group == role].sum()) for role in range(4)] == TOTALS
    assert int(multiplicity[y >= 0].sum()) == int(multiplicity[y < 0].sum()) == 6400
    ordered_identity = [{key:row.get(key) for key in ['id', 'group', 'input_index', 'source_id', 'native_id', 'capture_id']} for row in rows]
    receipt = dict(seed=seed, status='training_inputs_prepared', new_model_forwards=0, new_fits=0,
        ordered_input_indices=len(rows), total_empirical_draws=int(multiplicity.sum()),
        groups=role_receipts, native_connections=58, native_capture_sessions=56,
        native_known_class_connections=dict(Counter(row['service'] for row in pool_rows if row['known'])),
        native_capture_groups={capture:[row['id'] for row in pool_rows if row['capture_id'] == capture]
                               for capture in sorted({row['capture_id'] for row in pool_rows})},
        arrays_sha256=dict(X_float32=base.ARRAY_SHA(X, '<f4'), y_int64=base.ARRAY_SHA(y, '<i8'),
            multiplicity_int64=base.ARRAY_SHA(multiplicity, '<i8'), group_int64=base.ARRAY_SHA(group, '<i8')),
        ordered_identity_sha256=hashlib.sha256(json.dumps(ordered_identity, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        rows_sha256=hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        source_reconstruction=dict(source_raw500_sha256=base.ARRAY_SHA(source500, '<i4'), source_augmented_sha256=augmented_sha,
            source_outside_raw500_sha256=negative_sha, exact_G_training_hashes=True,
            augmentation_selected=int(mask.sum()), augmentation_changed=changed),
        source_sha256=accessed, native_development_loaded=False, source_reference_loaded=False,
        calibration_inputs_loaded=False, source_validation_inputs_loaded=False,
        collapse_policy='Within each role collapse repeated source/native-pool indices only. Different indices with identical raw/normalized feature patterns remain separate; counts are empirical draw weights.',
        normalization='Exact G runner.clip on reconstructed raw source500 and saved native raw500; no transform fitting.')
    return dict(X=torch.from_numpy(X), y=y, multiplicity=multiplicity, group=group, rows=rows, receipt=receipt)


def self_check():
    # Index repeats collapse, whereas distinct indices are preserved regardless
    # of whether their hypothetical feature values are identical.
    draws = np.array([[3, 1, 3], [2, 1, 3]], dtype=np.int64)
    indices, counts, receipt = collapse_indices(draws, 4)
    assert indices.tolist() == [1, 2, 3] and counts.tolist() == [2, 1, 3]
    identical_features = np.zeros((4, 3, 30), dtype=np.float32)
    assert len(identical_features[indices]) == 3 and counts.sum() == draws.size
    assert receipt['exact_draw_order_reconstructs'] and receipt['exact_multiplicities_reconstruct']
    print('SELF_CHECK_PASS: synthetic index multiplicities only; no actual input preparation, model or optimizer execution.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        parser.error('This helper is called by the registered fitter; standalone use supports only --self-check.')

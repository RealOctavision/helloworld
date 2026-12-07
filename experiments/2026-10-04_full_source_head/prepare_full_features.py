"""Prepare L's full existing January known-source features; never fit a model.

Only previously uncached known-source indices are forwarded. Native and source
OE features, labels and empirical counts come unchanged from the verified I cache.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import io
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN_SHA = 'f001c01dd3019548be12421785a321dcb7c6f7ba26ce05e7e13a9f993f024d31'
EXPECTED_NEW = {42: 95325, 43: 95306, 44: 95338}


def missing_indices(size, cached_indices):
    indices = np.asarray(cached_indices, dtype=np.int64)
    assert indices.ndim == 1 and len(np.unique(indices)) == len(indices)
    assert np.all((indices >= 0) & (indices < size))
    missing = np.setdiff1d(np.arange(size, dtype=np.int64), indices, assume_unique=True)
    assert len(missing) + len(indices) == size and not np.intersect1d(missing, indices).size
    return missing


def prepare_seed(plan, seed, folder):
    """Return ordinary CPU features/y/count/group tensors, metadata and A head.

    Required paths: design, I_plan, I_summary, K_fitter, feature_preparation.
    Per-seed entries contain K's I-cache paths and initial_model. The registered
    I plan supplies exact source paths/config and G's reconstruction receipt.
    """
    seed, folder = int(seed), Path(folder)
    assert seed in EXPECTED_NEW and plan['status'] == 'registered_before_execution'
    assert not torch.is_inference_mode_enabled()
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    assert folder.is_dir()
    assert not any((folder/name).exists() for name in ['features.npz', 'input_manifest.json', 'feature_receipt.json'])
    accessed = {}

    def verify(relative, expected=None):
        path = Path(relative)
        path = path if path.is_absolute() else ROOT/path
        key = str(path.resolve().relative_to(ROOT))
        assert key in plan['sources_sha256'], 'Unregistered feature source: ' + key
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == plan['sources_sha256'][key], 'Changed feature source: ' + key
        if expected is not None:
            assert digest == expected, 'Changed registered provenance: ' + key
        accessed[key] = digest
        return path

    def path(key):
        return verify(plan['paths'][key])

    def read(file):
        return json.loads(Path(file).read_text())

    def arrays(file):
        with np.load(file, allow_pickle=False) as data:
            return {key:data[key] for key in data.files}

    def json_sha(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    assert path('feature_preparation').resolve() == Path(__file__).resolve()
    design_path = path('design')
    assert hashlib.sha256(design_path.read_bytes()).hexdigest() == DESIGN_SHA
    design = read(design_path)
    assert design['data']['expected_new_feature_rows_per_seed'][str(seed)] == EXPECTED_NEW[seed]
    k_path = path('K_fitter')
    spec = importlib.util.spec_from_file_location('L_immutable_K_cache_helpers', k_path)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    base = k.base
    for module in [k.original, base, base.r, base.r.runner, base.r.runner.legacy, base.teacher,
                   sys.modules[base.mixture.__module__], sys.modules[base.r.cropped.__module__]]:
        verify(Path(module.__file__))
    i_plan = read(path('I_plan'))
    i_summary = read(path('I_summary'))
    verify(i_plan['paths']['input_preparation'])
    entry, i_entry = plan['per_seed'][str(seed)], i_plan['per_seed'][str(seed)]
    for key in ['I_summary', 'I_register', 'I_result', 'I_head', 'inputs', 'features', 'input_manifest', 'feature_receipt']:
        verify(entry[key])
    assert entry['initial_model'] == i_entry['initial_model']
    protocol = read(verify(i_plan['paths']['protocol']))
    assert entry['initial_model'] == protocol['seeds'][str(seed)]['models']['original']
    base.r.runner.legacy.CLASSES = protocol['class_order']
    initial_path = verify(entry['initial_model']['checkpoint_path'], entry['initial_model']['checkpoint_sha256'])
    cached = k.load_cache(plan, seed, i_plan, i_summary)
    i_manifest = read(verify(entry['input_manifest']))
    i_inputs = arrays(verify(entry['inputs']))
    i_rows, i_receipt = i_manifest['rows'], i_manifest['receipt']
    old_features = cached['features'].float().numpy().copy()
    old_y = cached['y'].numpy().copy()
    old_group = cached['group'].numpy().copy()
    old_counts = cached['multiplicity'].to(torch.int64).numpy().copy()
    assert np.array_equal(cached['multiplicity'].numpy(), old_counts)
    assert np.array_equal(i_inputs['group'], old_group)
    source_cache_positions = np.flatnonzero(old_group == 0)
    other_positions = np.flatnonzero(old_group != 0)
    cached_indices = np.asarray([i_rows[int(i)]['input_index'] for i in source_cache_positions], dtype=np.int64)
    new_indices = missing_indices(100000, cached_indices)
    assert len(new_indices) == EXPECTED_NEW[seed]

    # Same known-source reconstruction as I, without opening any validation,
    # reference, native development or source-OE raw input.
    original = read(verify(i_plan['paths']['original_design']))
    g_register = read(verify(i_entry['control_G_register']))
    expected = g_register['source_equivalence']
    raw_path = verify(i_entry['source_raw_path'])
    raw = arrays(raw_path)
    assert raw['X'].shape == (100000, 3, 30) and raw['X'].dtype == np.int32
    assert np.array_equal(np.bincount(raw['y'], minlength=20), [5000]*20)
    assert len(np.unique(raw['id'])) == 100000 and np.char.startswith(raw['date'], '202501').all()
    class_manifest = read(verify(i_entry['initial_model']['class_order_source']))
    assert class_manifest['seed'] == seed and class_manifest['classes'] == protocol['class_order']
    recreated, mask = base.mixture(raw, budget=5000)
    changed = int(np.any(recreated['X'] != raw['X'], axis=(1, 2)).sum())
    assert int(mask.sum()) == 25000
    if seed == 42:
        known = original['source_known']
        assert i_entry['source_augmented_path'] is None and i_entry['source_raw_path'] == known['path']
        assert base.SHA(raw_path) == known['sha256']
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **recreated)
        augmented_sha = hashlib.sha256(buffer.getvalue()).hexdigest()
        assert augmented_sha == known['augmented_original_npz_sha256_verified_in_memory'] == expected['recreated_original_mix25_sha256']
        assert base.ARRAY_SHA(recreated['X'], '<i4') == known['augmented_raw_X_sha256']
        assert hashlib.sha256(mask.tobytes()).hexdigest() == known['mask_sha256']
        assert changed == expected['source_augmentation_changed']
    else:
        saved_path = verify(i_entry['source_augmented_path'])
        saved = arrays(saved_path)
        assert set(saved) == set(recreated) and all(np.array_equal(saved[key], recreated[key]) for key in saved)
        augmented_sha = base.SHA(saved_path)
        assert base.SHA(raw_path) == class_manifest['original_sha256'] == expected['source_raw_sha256']
        assert augmented_sha == class_manifest['artifacts'][f'train_seed{seed}.npz'] == expected['source_augmented_sha256']
        assert hashlib.sha256(mask.tobytes()).hexdigest() == class_manifest['mask_sha256']
        assert changed == class_manifest['changed_rows'] == expected['changed_rows']
        assert base.ARRAY_SHA(raw['id'], '<u4') == expected['source_ids_sha256']
        del saved
    source500 = base.r.cropped(recreated['X'], 500)
    raw500_sha = base.ARRAY_SHA(source500, '<i4')
    assert raw500_sha == expected['source_raw500_sha256'] == i_receipt['source_reconstruction']['source_raw500_sha256']
    assert augmented_sha == i_receipt['source_reconstruction']['source_augmented_sha256']
    normalized = base.r.runner.clip(source500)
    assert normalized.dtype == np.float32 and normalized.shape == (100000, 3, 30) and np.isfinite(normalized).all()
    assert np.array_equal(normalized[cached_indices], i_inputs['X'][source_cache_positions])
    assert np.array_equal(raw['y'][cached_indices], old_y[source_cache_positions])
    for position, index in zip(source_cache_positions.tolist(), cached_indices.tolist()):
        row = i_rows[position]
        assert row['source_id'] == int(raw['id'][index]) and row['source_file_row'] == index
        assert row['source_path'] == i_entry['source_raw_path'] and row['split'] == 'train'
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    initial_digest = base.state_digest(initial)
    assert initial_digest == cached['receipt']['extractor_state_sha256']
    model = base.teacher.make_model(i_entry['config'])
    model.load_state_dict(initial, strict=True)
    model.requires_grad_(False)
    model.eval()
    assert all(not m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters())
    features = np.empty((100000 + len(other_positions), 448), dtype=np.float32)
    features[cached_indices] = old_features[source_cache_positions]
    features[100000:] = old_features[other_positions]
    captures, batches, maximum_error = [], 0, 0.
    hook = model.backbone.classifier.register_forward_pre_hook(lambda module, args: captures.append(args[0].detach().clone()))
    started = time.monotonic()
    try:
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            for begin in range(0, len(new_indices), 64):
                ids = new_indices[begin:begin+64]
                captures.clear()
                logits = model(torch.from_numpy(normalized[ids]))
                assert len(captures) == 1 and captures[0].shape == (len(ids), 448)
                block = captures[0]
                reconstructed = F.linear(block, initial['backbone.classifier.weight'], initial['backbone.classifier.bias'])
                error = float((logits - reconstructed).abs().max())
                assert error <= 1e-6 and torch.isfinite(block).all()
                maximum_error = max(maximum_error, error)
                features[ids] = block.cpu().numpy()
                batches += 1
                if batches % 256 == 0:
                    print('FULL_SOURCE_FEATURES', json.dumps(dict(seed=seed, completed_new_rows=begin+len(ids), total_new_rows=len(new_indices))), flush=True)
    finally:
        hook.remove()
    assert base.state_digest(model.state_dict()) == initial_digest
    assert np.array_equal(features[cached_indices], old_features[source_cache_positions])
    assert np.array_equal(features[100000:], old_features[other_positions]) and np.isfinite(features).all()
    y = np.concatenate([raw['y'].astype(np.int64), old_y[other_positions]])
    multiplicity = np.concatenate([np.ones(100000, np.float64), old_counts[other_positions].astype(np.float64)])
    group = np.concatenate([np.zeros(100000, np.int64), old_group[other_positions]])
    rows = [dict(id=f'source_known:{i}', group=0, group_name='source_known', input_index=i,
                 y=int(raw['y'][i]), multiplicity=1, source_id=int(raw['id'][i]), source_file_row=i,
                 source_path=i_entry['source_raw_path'], known=True,
                 class_name=protocol['class_order'][int(raw['y'][i])], split='train') for i in range(100000)]
    rows.extend(i_rows[int(i)] for i in other_positions)
    assert rows[100000:] == [i_rows[int(i)] for i in other_positions]
    assert np.array_equal(y[100000:], old_y[other_positions]) and np.array_equal(group[100000:], old_group[other_positions])
    assert np.array_equal(multiplicity[100000:], old_counts[other_positions])
    assert [int(multiplicity[group == g].sum()) for g in range(4)] == [100000, 1600, 4800, 1600]
    assert np.array_equal(y >= 0, group < 2)
    old_other_hashes = dict(features=base.ARRAY_SHA(old_features[other_positions], '<f4'),
        y=base.ARRAY_SHA(old_y[other_positions], '<i8'), group=base.ARRAY_SHA(old_group[other_positions], '<i8'),
        multiplicity_int64=base.ARRAY_SHA(old_counts[other_positions], '<i8'), rows=json_sha(rows[100000:]))
    input_receipt = dict(seed=seed, full_known_source_rows=100000, source_classes=20,
        source_raw500_sha256=raw500_sha, normalized_full_known_input_sha256=base.ARRAY_SHA(normalized, '<f4'),
        source_augmented_sha256=augmented_sha, source_ids_sha256=base.ARRAY_SHA(raw['id'], '<u4'),
        cached_known_indices_sha256=base.ARRAY_SHA(cached_indices, '<i8'),
        newly_extracted_indices_sha256=base.ARRAY_SHA(new_indices, '<i8'),
        cached_known_index_id_normalized_input_join_exact=True, cached_known_feature_assignments_exact=True,
        unchanged_I_other_roles=old_other_hashes, other_role_values_and_order_exact=True,
        rows_sha256=json_sha(rows), counting='Distinct source indices/IDs preserved even when feature patterns match; full known source uniform1, other roles unchanged I draw counts.')
    np.savez_compressed(folder/'features.npz', features=features, y=y, multiplicity=multiplicity, group=group)
    base.write(folder/'input_manifest.json', dict(rows=rows, receipt=input_receipt))
    receipt = dict(status='full_source_features_prepared', seed=seed,
        feature_file_sha256=base.SHA(folder/'features.npz'), input_manifest_sha256=base.SHA(folder/'input_manifest.json'),
        feature_array_sha256=base.ARRAY_SHA(features, '<f4'), labels_sha256=base.ARRAY_SHA(y, '<i8'),
        multiplicity_float64_sha256=base.ARRAY_SHA(multiplicity, '<f8'), group_sha256=base.ARRAY_SHA(group, '<i8'),
        shape=list(features.shape), extractor_state_sha256=initial_digest,
        A_checkpoint_sha256=base.SHA(initial_path), extractor_state_unchanged=True,
        new_feature_forward_rows=len(new_indices), new_feature_forward_batches=batches,
        reused_known_feature_rows=len(cached_indices), reused_other_feature_rows=len(other_positions),
        classifier_input_reconstruction_max_abs_error=maximum_error,
        seconds=time.monotonic()-started, extractor_mode='eval, CPU1, FP32, batch64, NNPackoff, all parameters frozen',
        input_receipt=input_receipt, I_feature_file_sha256=cached['receipt']['feature_file_sha256'],
        sources_sha256=accessed, new_head_fits=0, development_forward_rows=0,
        validation_inputs_loaded=False, source_reference_inputs_loaded=False, native_development_inputs_loaded=False,
        native_or_OE_inputs_retransformed=False,
        multiplicity_storage='Float64 values; non-source-known role counts are exact integer-valued I multiplicities.')
    base.write(folder/'feature_receipt.json', receipt)
    a_head = {key:initial['backbone.classifier.'+key].double().clone() for key in ['weight', 'bias']}
    result = dict(features=torch.from_numpy(features).double(), y=torch.from_numpy(y),
        multiplicity=torch.from_numpy(multiplicity), group=torch.from_numpy(group), rows=rows, a_head=a_head, receipt=receipt)
    assert not any(torch.is_inference(result[key]) for key in ['features', 'y', 'multiplicity', 'group'])
    return result


def self_check():
    for seed, expected in EXPECTED_NEW.items():
        cached = np.arange(100000-expected, dtype=np.int64)[::-1]
        missing = missing_indices(100000, cached)
        assert len(missing) == expected
    assert missing_indices(7, np.array([5, 0, 3])).tolist() == [1, 2, 4, 6]
    print('SELF_CHECK_PASS: index coverage/counts only; no actual inputs, encoder forwards or fitting.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        parser.error('Call prepare_seed from the registered fitter; only --self-check is standalone.')

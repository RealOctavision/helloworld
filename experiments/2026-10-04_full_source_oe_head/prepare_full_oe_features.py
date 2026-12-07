"""Prepare full January source-OE features while preserving L's other roles.

No fitting or development reads. Existing OE vectors are joined by eligible
index, file row, ID and normalized input; only missing indices are forwarded.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'2026-10-03_domain_adaptation'))
import train_pilot as base

DESIGN_SHA = '6c366f649c3ecc70d363c3ea7693067dd5900e38a221df7e66fa539910ad4b1d'
EXPECTED_NEW = {42: 6168, 43: 6199, 44: 6182}


def prepare_seed(plan, seed, folder):
    """Return ordinary CPU features/y/count/group tensors, rows, A head, receipt.

    Paths: design, feature_preparation, L_feature_preparation, L_plan, L_summary,
    I_plan. Per seed: initial_model, L_features, L_manifest, L_feature_receipt,
    L_summary, L_register. L's plan locates the I cache used for exact OE joins.
    """
    seed, folder = int(seed), Path(folder)
    assert seed in EXPECTED_NEW and plan['status'] == 'registered_before_execution'
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    assert not torch.is_inference_mode_enabled() and folder.is_dir()
    assert not any((folder/name).exists() for name in ['features.npz', 'input_manifest.json', 'feature_receipt.json'])
    accessed, design_bound = {}, {}

    def verify(relative, expected=None):
        path = Path(relative)
        path = path if path.is_absolute() else ROOT/path
        key = str(path.resolve().relative_to(ROOT))
        assert key in plan['sources_sha256'], 'Unregistered feature source: ' + key
        digest = base.verified(path, plan['sources_sha256'][key])
        if expected is not None:
            assert digest == expected, 'Changed source provenance: ' + key
        if key in design_bound:
            assert digest == design_bound[key], 'Changed design-bound source: ' + key
        accessed[key] = digest
        return path

    def path(key):
        return verify(plan['paths'][key])

    def arrays(file):
        with np.load(file, allow_pickle=False) as data:
            return {key:data[key] for key in data.files}

    def json_sha(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    assert path('feature_preparation').resolve() == Path(__file__).resolve()
    design_path = path('design')
    assert base.SHA(design_path) == DESIGN_SHA
    design = base.READ(design_path)
    design_bound.update(design['sources_sha256'])
    assert design['data']['new_feature_rows_per_seed'][str(seed)] == EXPECTED_NEW[seed]
    l_helper_path = path('L_feature_preparation')
    spec = importlib.util.spec_from_file_location('M_L_feature_index_helpers', l_helper_path)
    l_helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(l_helper)
    for module in [base, base.r, base.r.runner, base.r.runner.legacy, base.teacher,
                   sys.modules[base.r.cropped.__module__]]:
        verify(Path(module.__file__))
    l_plan_path = path('L_plan')
    l_plan = base.READ(l_plan_path)
    l_summary = base.READ(path('L_summary'))
    assert l_summary['status'] == 'training_only_solves_terminal' and l_summary['plan_sha256'] == base.SHA(l_plan_path)
    i_plan = base.READ(path('I_plan'))
    entry, l_entry, i_entry = plan['per_seed'][str(seed)], l_plan['per_seed'][str(seed)], i_plan['per_seed'][str(seed)]
    assert entry['initial_model'] == l_entry['initial_model'] == i_entry['initial_model']
    protocol = base.READ(verify(i_plan['paths']['protocol']))
    assert entry['initial_model'] == protocol['seeds'][str(seed)]['models']['original']
    base.r.runner.legacy.CLASSES = protocol['class_order']
    seed_summary = base.READ(verify(entry['L_summary']))
    assert seed_summary == l_summary['seeds'][str(seed)] and seed_summary['status'] == 'terminal_iterate_recorded'
    l_register_path = verify(entry['L_register'], seed_summary['fit_register_sha256'])
    l_register = base.READ(l_register_path)
    assert l_register['identity'] == seed_summary['identity']
    assert seed_summary['identity']['plan_sha256'] == base.SHA(l_plan_path)
    l_receipt_path = verify(entry['L_feature_receipt'], seed_summary['identity']['feature_receipt_sha256'])
    l_receipt = base.READ(l_receipt_path)
    assert l_receipt == seed_summary['feature_receipt'] == l_register['feature_receipt']
    assert l_receipt['extractor_state_unchanged'] and l_receipt['classifier_input_reconstruction_max_abs_error'] <= 1e-6
    l_features_path = verify(entry['L_features'], l_receipt['feature_file_sha256'])
    l_manifest_path = verify(entry['L_manifest'], l_receipt['input_manifest_sha256'])
    old, l_manifest = arrays(l_features_path), base.READ(l_manifest_path)
    old_rows = l_manifest['rows']
    assert l_manifest['receipt'] == l_receipt['input_receipt']
    assert json_sha(old_rows) == l_manifest['receipt']['rows_sha256']
    for key, dtype, receipt_key in [('features', '<f4', 'feature_array_sha256'), ('y', '<i8', 'labels_sha256'),
                                  ('multiplicity', '<f8', 'multiplicity_float64_sha256'), ('group', '<i8', 'group_sha256')]:
        assert base.ARRAY_SHA(old[key], dtype) == l_receipt[receipt_key]
    assert old['features'].dtype == np.float32 and old['features'].shape == (len(old_rows), 448)
    assert old['y'].dtype == old['group'].dtype == np.int64 and old['multiplicity'].dtype == np.float64
    assert np.isfinite(old['features']).all() and (old['multiplicity'] > 0).all()
    assert [int(old['multiplicity'][old['group'] == g].sum()) for g in range(4)] == [100000,1600,4800,1600]
    assert all(row['split'] == 'train' and row['group'] == int(old['group'][i]) and row['y'] == int(old['y'][i])
               and row['multiplicity'] == old['multiplicity'][i] for i, row in enumerate(old_rows))

    # I stored normalized OE inputs. L reused those same features and identities;
    # verify that join directly rather than forwarding already cached inputs.
    i_receipt = base.READ(verify(l_entry['feature_receipt']))
    i_manifest = base.READ(verify(l_entry['input_manifest'], i_receipt['input_manifest_sha256']))
    i_inputs = arrays(verify(l_entry['inputs'], i_receipt['input_file_sha256']))
    i_features = arrays(verify(l_entry['features'], i_receipt['feature_file_sha256']))
    assert json_sha(i_manifest['rows']) == i_manifest['receipt']['rows_sha256']
    assert base.ARRAY_SHA(i_inputs['X'], '<f4') == i_receipt['input_array_sha256']
    assert base.ARRAY_SHA(i_features['features'], '<f4') == i_receipt['feature_array_sha256']
    i_by_id = {row['id']:i for i, row in enumerate(i_manifest['rows'])}
    assert len(i_by_id) == len(i_manifest['rows'])
    outside = design['data']['source_outside']
    original = base.READ(verify(i_plan['paths']['original_design']))
    assert outside == original['source_outside']
    negatives = arrays(verify(outside['path'], outside['sha256']))
    assert len(negatives['X']) == outside['file_rows'] == 20000
    eligible_rows = np.flatnonzero(negatives['y'] < 0)
    assert len(eligible_rows) == 10000 and np.char.startswith(negatives['date'][eligible_rows], '202501').all()
    negative_ids = negatives['id'][eligible_rows]
    assert len(np.unique(negative_ids)) == 10000
    assert base.ARRAY_SHA(negative_ids, '<u4') == outside['training_ids_little_endian_uint32_sha256']
    negative500 = base.r.cropped(negatives['X'][eligible_rows], 500)
    assert negative500.dtype == np.int32 and negative500.shape == (10000,3,30)
    assert base.ARRAY_SHA(negative500, '<i4') == outside['raw500_X_sha256']
    assert outside['raw500_X_sha256'] == i_manifest['receipt']['source_reconstruction']['source_outside_raw500_sha256']
    normalized = base.r.runner.clip(negative500)
    assert normalized.dtype == np.float32 and normalized.shape == (10000,3,30) and np.isfinite(normalized).all()
    oe_positions = np.flatnonzero(old['group'] == 2)
    cached_indices = np.asarray([old_rows[int(i)]['input_index'] for i in oe_positions], dtype=np.int64)
    missing = l_helper.missing_indices(10000, cached_indices)
    assert len(missing) == EXPECTED_NEW[seed] and (len(missing)+63)//64 == 97
    for position, index in zip(oe_positions.tolist(), cached_indices.tolist()):
        row = old_rows[position]
        i_position = i_by_id[row['id']]
        assert row == i_manifest['rows'][i_position]
        assert row['source_id'] == int(negative_ids[index]) and row['source_file_row'] == int(eligible_rows[index])
        assert row['source_path'] == outside['path'] and row['y'] == -1
        assert np.array_equal(old['features'][position], i_features['features'][i_position])
        assert np.array_equal(normalized[index], i_inputs['X'][i_position])
    known_positions = np.flatnonzero(old['group'] == 0)
    known_ids = np.asarray([old_rows[int(i)]['source_id'] for i in known_positions], dtype=np.uint32)
    assert len(known_ids) == len(np.unique(known_ids)) == 100000 and not np.intersect1d(known_ids, negative_ids).size
    assert np.all(old['multiplicity'][known_positions] == 1)
    assert np.array_equal([old_rows[int(i)]['input_index'] for i in known_positions], np.arange(100000))
    assert np.array_equal(np.bincount(old['y'][known_positions], minlength=20), [5000]*20)
    initial_path = verify(entry['initial_model']['checkpoint_path'], entry['initial_model']['checkpoint_sha256'])
    initial = torch.load(initial_path, map_location='cpu', weights_only=True)
    state_sha = base.state_digest(initial)
    assert state_sha == l_receipt['extractor_state_sha256'] == i_receipt['extractor_state_sha256']
    assert base.SHA(initial_path) == l_receipt['A_checkpoint_sha256']
    model = base.teacher.make_model(i_entry['config'])
    model.load_state_dict(initial, strict=True)
    model.requires_grad_(False)
    model.eval()
    assert all(not m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters())
    oe_features = np.empty((10000,448), np.float32)
    oe_features[cached_indices] = old['features'][oe_positions]
    captures, batches, maximum_error = [], 0, 0.
    hook = model.backbone.classifier.register_forward_pre_hook(lambda module, args: captures.append(args[0].detach().clone()))
    started = time.monotonic()
    try:
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            for begin in range(0, len(missing), 64):
                indices = missing[begin:begin+64]
                captures.clear()
                logits = model(torch.from_numpy(normalized[indices]))
                assert len(captures) == 1 and captures[0].shape == (len(indices),448)
                block = captures[0]
                reconstructed = F.linear(block, initial['backbone.classifier.weight'], initial['backbone.classifier.bias'])
                error = float((logits-reconstructed).abs().max())
                assert error <= 1e-6 and torch.isfinite(block).all()
                maximum_error = max(maximum_error, error)
                oe_features[indices] = block.numpy()
                batches += 1
    finally:
        hook.remove()
    assert batches == 97 and base.state_digest(model.state_dict()) == state_sha
    assert np.array_equal(oe_features[cached_indices], old['features'][oe_positions]) and np.isfinite(oe_features).all()
    blocks, labels, weights, groups, rows, unchanged = [], [], [], [], [], {}
    for role in range(4):
        positions = np.flatnonzero(old['group'] == role)
        if role == 2:
            blocks.append(oe_features)
            labels.append(np.full(10000,-1,np.int64))
            weights.append(np.ones(10000,np.float64))
            groups.append(np.full(10000,2,np.int64))
            rows.extend(dict(id=f'source_OE:{i}', group=2, group_name='source_OE', input_index=i, y=-1,
                multiplicity=1, source_id=int(negative_ids[i]), source_file_row=int(eligible_rows[i]),
                source_path=outside['path'], known=False, class_name=None, split='train') for i in range(10000))
        else:
            blocks.append(old['features'][positions]); labels.append(old['y'][positions])
            weights.append(old['multiplicity'][positions]); groups.append(old['group'][positions])
            role_rows = [old_rows[int(i)] for i in positions]
            rows.extend(role_rows)
            unchanged[str(role)] = dict(rows=len(positions), feature_sha256=base.ARRAY_SHA(blocks[-1],'<f4'),
                labels_sha256=base.ARRAY_SHA(labels[-1],'<i8'), multiplicity_sha256=base.ARRAY_SHA(weights[-1],'<f8'),
                group_sha256=base.ARRAY_SHA(groups[-1],'<i8'), rows_sha256=json_sha(role_rows), values_and_order_exact=True)
    features, y, multiplicity, group = [np.concatenate(values) for values in [blocks,labels,weights,groups]]
    assert features.shape == (110058,448) and features.dtype == np.float32
    assert [int((group == role).sum()) for role in range(4)] == design['data']['final_unique_role_counts']
    assert [int(multiplicity[group == role].sum()) for role in range(4)] == design['data']['final_role_weight_sums']
    assert np.array_equal(y >= 0, group < 2)
    for role in [0,1,3]:
        new_mask, old_mask = group == role, old['group'] == role
        assert all(np.array_equal(new[new_mask], old[key][old_mask]) for new,key in
                   [(features,'features'),(y,'y'),(multiplicity,'multiplicity'),(group,'group')])
    input_receipt = dict(seed=seed, full_source_OE_rows=10000, raw500_source_OE_sha256=outside['raw500_X_sha256'],
        normalized_full_source_OE_input_sha256=base.ARRAY_SHA(normalized,'<f4'),
        source_OE_ids_sha256=base.ARRAY_SHA(negative_ids,'<u4'), eligible_file_rows_sha256=base.ARRAY_SHA(eligible_rows,'<i8'),
        cached_OE_indices_sha256=base.ARRAY_SHA(cached_indices,'<i8'), newly_extracted_indices_sha256=base.ARRAY_SHA(missing,'<i8'),
        cached_OE_index_file_row_id_normalized_input_join_exact=True, cached_OE_feature_assignments_exact=True,
        unchanged_L_roles=unchanged, sourceknown_features_labels_multiplicity_order_exact_L=True,
        source_known_outside_id_overlap=0, rows_sha256=json_sha(rows),
        counting='Source-known100000 and source-OE10000 distinct indices uniform1; native exact L multiplicities. Identical feature patterns at different indices remain separate.')
    np.savez_compressed(folder/'features.npz',features=features,y=y,multiplicity=multiplicity,group=group)
    base.write(folder/'input_manifest.json',dict(rows=rows,receipt=input_receipt))
    receipt = dict(status='full_source_OE_features_prepared',seed=seed,
        feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'),
        feature_array_sha256=base.ARRAY_SHA(features,'<f4'),labels_sha256=base.ARRAY_SHA(y,'<i8'),
        multiplicity_float64_sha256=base.ARRAY_SHA(multiplicity,'<f8'),group_sha256=base.ARRAY_SHA(group,'<i8'),
        shape=list(features.shape),extractor_state_sha256=state_sha,A_checkpoint_sha256=base.SHA(initial_path),
        extractor_state_unchanged=True,new_feature_forward_rows=len(missing),new_feature_forward_batches=batches,
        reused_source_OE_feature_rows=len(cached_indices),reused_known_feature_rows=100000,reused_other_feature_rows=100058,
        classifier_input_reconstruction_max_abs_error=maximum_error,seconds=time.monotonic()-started,
        extractor_mode='eval, CPU1, FP32, batch64, NNPackoff, all parameters frozen',
        input_receipt=input_receipt,unchanged_L_roles=unchanged,sourceknown_features_labels_multiplicity_order_exact_L=True,
        L_feature_file_sha256=l_receipt['feature_file_sha256'],sources_sha256=accessed,new_head_fits=0,development_forward_rows=0,
        validation_inputs_loaded=False,source_reference_inputs_loaded=False,native_development_inputs_loaded=False,
        sourceknown_or_native_inputs_retransformed=False,native_inputs_retransformed=False,
        cached_OE_inputs_retransformed_for_join=True,full_eligible_source_OE_crop_clip_recomputed=True,
        cached_OE_encoder_reforwarded=False,source_OE_file_known_half_excluded=True)
    base.write(folder/'feature_receipt.json',receipt)
    a_head = {key:initial['backbone.classifier.'+key].double().clone() for key in ['weight','bias']}
    result = dict(features=torch.from_numpy(features).double(),y=torch.from_numpy(y),multiplicity=torch.from_numpy(multiplicity),
        group=torch.from_numpy(group),rows=rows,a_head=a_head,receipt=receipt)
    assert not any(torch.is_inference(result[key]) for key in ['features','y','multiplicity','group'])
    return result


def self_check():
    # Synthetic coverage and batch accounting only; no training data/model reads.
    batches = []
    for count in EXPECTED_NEW.values():
        old = np.arange(10000-count,dtype=np.int64)
        missing = np.setdiff1d(np.arange(10000,dtype=np.int64),old,assume_unique=True)
        assert len(missing) == count
        batches.append((len(missing)+63)//64)
    assert batches == [97,97,97] and sum(batches) == 291
    print('SELF_CHECK_PASS: missing-OE coverage and291batch count; no real inputs, encoder forwards or fits.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check',action='store_true')
    args = parser.parse_args()
    if args.self_check:
        self_check()
    else:
        parser.error('Use prepare_seed from the registered fitter; standalone supports only --self-check.')

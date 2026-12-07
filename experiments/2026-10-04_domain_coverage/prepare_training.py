"""AE TRAIN-only feature preparation; called only by the registered fitter."""
from pathlib import Path
import copy
import hashlib
import importlib.util
import json
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AD_PATH = HERE.parent/'2026-10-04_domain_selector/fit_gate.py'
spec = importlib.util.spec_from_file_location('AE_immutable_AD_gate', AD_PATH)
AD = importlib.util.module_from_spec(spec); spec.loader.exec_module(AD)
READ, SHA, WRITE, REL, ASHA = AD.READ, AD.sha, AD.write, AD.REL, AD.array_sha


def model_library():
    # Import definitions only; this function neither constructs a model nor reads data.
    sys.path.insert(0, str(HERE.parent/'2026-10-01_autoloop'))
    import teacher_lab
    return teacher_lab


def model_source_files():
    teacher = model_library()
    import cesnet_models
    return [Path(teacher.__file__), Path(teacher.runner.__file__), Path(teacher.legacy.__file__),
            *sorted(Path(cesnet_models.__file__).parent.rglob('*.py'))]


def source_key(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def state_sha(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode()); digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def admission_data(plan):
    paths = plan['paths']
    admission, manifest = [READ(ROOT/paths[k]) for k in ['training_admission', 'training_manifest']]
    assert admission == manifest, 'Registered AE preparer writes the same frozen receipt and manifest'
    assert admission['status'] == 'cloud_training_admission_frozen'
    assert admission['training_eligible'] and admission['admission_frozen_before_training']
    assert admission['registered_sessions'] == 24 and 20 <= admission['admitted_sessions'] <= 24
    assert len(admission['cells']) == 12 and all(v['admitted'] >= 1 for v in admission['cells'].values())
    assert admission['inputs_sha256'] == SHA(ROOT/paths['training_inputs'])
    with np.load(ROOT/paths['training_inputs'], allow_pickle=False) as file:
        raw, y = file['X'], file['y']
    rows = manifest['rows']
    assert raw.dtype == np.int32 and raw.shape == (len(rows), 3, 30)
    assert y.dtype == np.int64 and y.shape == (len(rows),)
    assert len(rows) == admission['admitted_sessions'] == admission['input_count']
    assert len({r['id'] for r in rows}) == len({r['capture_id'] for r in rows}) == len(rows)
    assert ASHA(raw, '<i4') == manifest['raw500_array_sha256']
    assert all(r['split'] == 'train' and r['known'] == bool(y[i] >= 0) and r['y'] == int(y[i])
               and r['novelty_passed'] for i, r in enumerate(rows))
    assert all(ASHA(raw[i], '<i4') == r['raw500_tensor_sha256'] for i, r in enumerate(rows))
    return manifest, raw, y


def old_arrays(plan, seed):
    entry = plan['per_seed'][str(seed)]
    paths = entry['old_cache_paths']
    receipt, saved = READ(ROOT/paths['feature_receipt']), READ(ROOT/paths['summary'])
    rows = READ(ROOT/paths['manifest'])['rows']
    assert saved['status'] == 'terminal_iterate_recorded' and saved['seed'] == seed
    assert saved['feature_receipt'] == receipt
    assert saved['identity']['feature_receipt_sha256'] == SHA(ROOT/paths['feature_receipt'])
    assert receipt['feature_file_sha256'] == SHA(ROOT/paths['features'])
    assert receipt['input_manifest_sha256'] == SHA(ROOT/paths['manifest'])
    assert receipt['extractor_state_unchanged']
    assert receipt['extractor_state_sha256'] == entry['extractor_state_sha256']
    assert receipt['A_checkpoint_sha256'] == entry['original_A_checkpoint']['checkpoint_sha256']
    with np.load(ROOT/paths['features'], allow_pickle=False) as file:
        arrays = {key:file[key] for key in ['features', 'y', 'group', 'multiplicity']}
    for key, dtype, field in [('features','<f4','feature_array_sha256'),('y','<i8','labels_sha256'),
            ('group','<i8','group_sha256'),('multiplicity','<f8','multiplicity_float64_sha256')]:
        assert ASHA(arrays[key], dtype) == receipt[field]
    assert list(arrays['features'].shape) == entry['old_shape'] == receipt['shape']
    assert len(rows) == len(arrays['y']) and len({r['id'] for r in rows}) == len(rows)
    assert all(r['split'] == 'train' and r['group'] == int(arrays['group'][i]) and r['y'] == int(arrays['y'][i])
               and r['multiplicity'] == float(arrays['multiplicity'][i]) for i, r in enumerate(rows))
    assert np.array_equal(arrays['y'] >= 0, arrays['group'] < 2)
    assert np.allclose([arrays['multiplicity'][arrays['group']==g].sum() for g in range(4)],
                       [100000,1600,4800,1600], rtol=0, atol=1e-9)
    return arrays, rows


def combined_weights(old_m, old_group, new_y):
    """Keep source weights; each native role splits its original1600 mass800/800."""
    m = np.asarray(old_m, np.float64).copy()
    native = np.isin(old_group, [1,3]); m[native] *= .5
    new_group = np.where(new_y >= 0, 1, 3).astype(np.int64)
    added = np.empty(len(new_y), np.float64)
    for role in [1,3]:
        mask = new_group == role
        assert mask.any()
        assert abs(float(m[old_group==role].sum()) - 800) < 1e-9
        added[mask] = 800. / int(mask.sum())
    assert np.array_equal(m[~native], np.asarray(old_m)[~native])
    return np.concatenate([m,added]), new_group


def assemble(old, old_rows, new_features, new_y, new_rows):
    multiplicity, new_group = combined_weights(old['multiplicity'], old['group'], new_y)
    n = len(old_rows)
    rows = [dict(row, multiplicity=float(multiplicity[i]), AE_bank='reused_U') for i,row in enumerate(old_rows)]
    for i, row in enumerate(new_rows):
        rows.append(dict(row, id='AE:'+row['id'], group=int(new_group[i]), y=int(new_y[i]),
                         multiplicity=float(multiplicity[n+i]), AE_bank='new_AE_training'))
    assert not {r['capture_id'] for r in new_rows} & {r['capture_id'] for r in old_rows if 'capture_id' in r}
    assert len({r['id'] for r in rows}) == len(rows)
    return dict(features=np.concatenate([old['features'],new_features]), y=np.concatenate([old['y'],new_y]),
                group=np.concatenate([old['group'],new_group]), multiplicity=multiplicity), rows


def prepare_seed(plan, plan_sha, seed):
    """Only new admitted TRAIN rows touch A; retain old U caches by reference."""
    entry = plan['per_seed'][str(seed)]
    folder = HERE/plan['output_dir']/'training_features'/f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    manifest, raw, y = admission_data(plan)
    old, old_rows = old_arrays(plan, seed)
    teacher = model_library()
    classes = READ(ROOT/entry['original_A_checkpoint']['class_order_source'])['classes']
    assert len(classes) == 20
    teacher.legacy.CLASSES = classes; teacher.runner.legacy.CLASSES = classes
    clipped = teacher.runner.clip(raw)  # Inputs are already raw500; no second crop.
    assert ASHA(clipped, '<f4') == manifest['normalized_array_sha256']
    assert all(ASHA(clipped[i], '<f4') == r['normalized_input_sha256'] for i,r in enumerate(manifest['rows']))
    assert all((classes[int(y[i])] == r['service']) if y[i] >= 0 else True for i,r in enumerate(manifest['rows']))
    info = entry['original_A_checkpoint']
    initial = torch.load(ROOT/info['checkpoint_path'], map_location='cpu', weights_only=True)
    assert state_sha(initial) == entry['extractor_state_sha256']
    model = teacher.make_model(entry['model_config']); model.load_state_dict(initial, strict=True)
    model.eval().requires_grad_(False)
    assert not any(module.training for module in model.modules())
    captures, features, errors = [], [], []
    hook = model.backbone.classifier.register_forward_pre_hook(lambda module,args: captures.append(args[0].detach().clone()))
    try:
        with torch.inference_mode():
            for i in range(len(raw)):
                captures.clear(); logits = model(torch.from_numpy(clipped[i:i+1]))
                assert len(captures) == 1 and captures[0].shape == (1,448)
                check = F.linear(captures[0],initial['backbone.classifier.weight'],initial['backbone.classifier.bias'])
                error = float((logits-check).abs().max()); assert error <= 1e-6
                assert torch.isfinite(captures[0]).all()
                features.append(captures[0].cpu().numpy().copy()); errors.append(error)
    finally:
        hook.remove()
    assert state_sha(model.state_dict()) == entry['extractor_state_sha256']
    del model, initial
    new_features = np.concatenate(features).astype(np.float32)
    combined, rows = assemble(old,old_rows,new_features,y,manifest['rows'])
    np.savez_compressed(folder/'features.npz', features=new_features, y=y)
    WRITE(folder/'input_manifest.json', dict(rows=manifest['rows'], old_U_manifest=entry['old_cache_paths']['manifest'],
        old_U_manifest_sha256=SHA(ROOT/entry['old_cache_paths']['manifest']), combined_rows=len(rows),
        storage='New TRAIN rows only; original U rows referenced without duplicating feature bank'))
    n = len(old_rows)
    role_weights = {}
    for role in range(4):
        mask = combined['group']==role; mass = combined['multiplicity'][mask].sum()
        role_weights[str(role)] = dict(rows=int(mask.sum()),multiplicity_sum=float(mass),q_sum=.25,
            old_q_sum=float(.25*combined['multiplicity'][:n][old['group']==role].sum()/mass),
            new_q_sum=float(.25*combined['multiplicity'][n:][np.where(y>=0,1,3)==role].sum()/mass))
    receipt = dict(status='AE_TRAIN_features_frozen', seed=seed, plan_sha256=plan_sha,
        preparer_sha256=SHA(__file__), original_AD_solver_sha256=SHA(AD_PATH),
        training_admission_sha256=SHA(ROOT/plan['paths']['training_admission']),
        training_inputs_sha256=SHA(ROOT/plan['paths']['training_inputs']),
        old_U_cache_paths=entry['old_cache_paths'],old_U_cache_sha256={k:SHA(ROOT/v) for k,v in entry['old_cache_paths'].items()},
        feature_file_sha256=SHA(folder/'features.npz'), input_manifest_sha256=SHA(folder/'input_manifest.json'),
        new_feature_array_sha256=ASHA(new_features,'<f4'), shape=list(combined['features'].shape),
        combined_array_sha256={k:ASHA(v,{'features':'<f4','y':'<i8','group':'<i8','multiplicity':'<f8'}[k]) for k,v in combined.items()},
        extractor_state_sha256=entry['extractor_state_sha256'], A_checkpoint_sha256=info['checkpoint_sha256'],
        extractor_state_unchanged=True, original_U_features_labels_groups_exact=True,
        source_role_weights_unchanged=True, old_native_multiplicity_scale=.5, new_native_role_mass=800.,
        role_weights=role_weights, new_feature_forward_rows=len(raw),new_feature_forward_batches=len(raw),
        new_target_forward_rows=0,development_forward_rows=0,B_forward_rows=0,
        native_rows=int(np.isin(combined['group'],[1,3]).sum()),
        native_capture_sessions=len({r['capture_id'] for r in rows if r['group'] in [1,3]}),
        maximum_classifier_reconstruction_error=max(errors), frozen_utc=AD.UTC())
    WRITE(folder/'feature_receipt.json',receipt)
    return receipt


def loadtrain(plan, seed):
    """AD solver adapter; validate new-only cache and assemble exact reused U bank."""
    entry = plan['per_seed'][str(seed)]; paths = entry['cache_paths']
    receipt = READ(ROOT/paths['feature_receipt'])
    assert receipt['status'] == 'AE_TRAIN_features_frozen'
    assert receipt['feature_file_sha256'] == SHA(ROOT/paths['features'])
    assert receipt['input_manifest_sha256'] == SHA(ROOT/paths['manifest'])
    old, old_rows = old_arrays(plan, seed)
    with np.load(ROOT/paths['features'],allow_pickle=False) as file:
        features,y = file['features'],file['y']
    new_rows = READ(ROOT/paths['manifest'])['rows']
    arrays,rows = assemble(old,old_rows,features,y,new_rows)
    for key,dtype in [('features','<f4'),('y','<i8'),('group','<i8'),('multiplicity','<f8')]:
        assert ASHA(arrays[key],dtype) == receipt['combined_array_sha256'][key]
    x,domain,q,mu,std,zero = AD.weights_and_standardize(arrays['features'],arrays['multiplicity'],arrays['group'])
    n = len(old_rows)
    for role in [1,3]:
        assert abs(float(q[:n][arrays['group'][:n]==role].sum())-.125)<1e-12
        assert abs(float(q[n:][arrays['group'][n:]==role].sum())-.125)<1e-12
    return dict(x=x,domain=domain,q=q,mu=mu,std=std,zero_std=zero,group=arrays['group'],
                multiplicity=arrays['multiplicity'],rows=rows,receipt=receipt)

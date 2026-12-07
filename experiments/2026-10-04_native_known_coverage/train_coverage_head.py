"""S: add fresh TRAIN8 coverage to fixed L training features; no development fitting."""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import importlib.util
import inspect
import json
import shutil
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L_PATH = HERE.parent / '2026-10-04_full_source_head/fit_full_source_head.py'
spec = importlib.util.spec_from_file_location('S_immutable_L_fit', L_PATH)
L = importlib.util.module_from_spec(spec)
spec.loader.exec_module(L)
base, original = L.base, L.original
objective, peak_memory_bytes = L.objective, L.peak_memory_bytes
ROLE_WEIGHTS = L.ROLE_WEIGHTS
SERVICES = ['youtube', 'instagram', 'snapchat', 'spotify', 'google-www', 'facebook-web']
ALLOCATION = dict(total_weight=1600., old_weight_scale=2/3, new_session_weight=200/3,
                  new_session_count=8, services=SERVICES)
CONSISTENCY = dict(temperature=2., coefficient=.5, source_known_draw_denominator=100000, outside_anchor=False)


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def native_weights(old, group, new_count):
    result = old.copy()
    if new_count == 0:
        return result
    assert new_count == 8
    result[group == 1] *= ALLOCATION['old_weight_scale']
    return np.concatenate([result, np.full(8, ALLOCATION['new_session_weight'], np.float64)])


def readout(features, y, multiplicity, group, rows, weight, bias, target_logp):
    with torch.no_grad():
        total, base_loss, components, anchor = objective(features, y, multiplicity, group, weight, bias, target_logp)
        logits = F.linear(features, weight, bias)
        pred, logp = logits.argmax(1), F.log_softmax(logits, dim=1)
        point_loss = torch.where(group < 2, -logp.gather(1, y.clamp_min(0)[:, None]).squeeze(1), -logp.mean(1))

        def describe(mask):
            known = mask & (group < 2)
            n, nk = int(mask.sum()), int(known.sum())
            draws, known_draws = float(multiplicity[mask].sum()), float(multiplicity[known].sum())
            correct = (pred == y) & known
            return dict(unique_indices=n, draws=draws, known_unique_indices=nk, known_draws=known_draws,
                known_correct_unique_indices=int(correct.sum()), known_correct_draws=float(multiplicity[correct].sum()),
                known_accuracy_unique_indices=float(correct.sum().double() / nk) if nk else None,
                known_accuracy_draw_weighted=float(multiplicity[correct].sum() / known_draws) if known_draws else None,
                mean_loss_draw_weighted=float((point_loss[mask] * multiplicity[mask]).sum() / draws) if draws else None)

        roles = {name: dict(**describe(group == role), objective_contribution=float(components[role]))
                 for role, name in enumerate(original.GROUPS)}
        services, captures = {}, {}
        native_rows = [(i, row) for i, row in enumerate(rows) if row['group'] == 1]
        for field, destination in [('service', services), ('capture_id', captures)]:
            for value in sorted({row[field] for _, row in native_rows}):
                mask = torch.zeros(len(rows), dtype=torch.bool)
                mask[[i for i, row in native_rows if row[field] == value]] = True
                destination[value] = describe(mask)
        assert torch.isfinite(total) and torch.isfinite(logits).all()
        return dict(objective=float(base_loss), base_objective=float(base_loss), known_source_anchor=float(anchor),
            total_objective=float(total), roles=roles, known=describe(group < 2),
            native_known_by_service=services, native_known_by_capture=captures,
            objective_semantics='Base role means have weights .75/.25/.075/.025; total adds .5*T2^2 source-known weighted mean KL',
            counting='Unique source/pool indices, not feature patterns. Float64 effective training weights; S native-known includes fractional weights, not literal draw counts.')


def solve(folder, data, settings, seed, target_logp, l_head):
    features, y, counts, group = [data[key] for key in ['features', 'y', 'multiplicity', 'group']]
    a = data['a_head']
    comparisons = {name: readout(features, y, counts, group, data['rows'], head['weight'], head['bias'], target_logp)
                   for name, head in [('A', a), ('L', l_head)]}
    assert abs(comparisons['A']['known_source_anchor']) <= 1e-14
    weight, bias = torch.nn.Parameter(a['weight'].clone()), torch.nn.Parameter(a['bias'].clone())
    optimizer = torch.optim.LBFGS([weight, bias], **settings)
    history, failure = [], None
    started = time.monotonic()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        total, base_loss, components, anchor = objective(features, y, counts, group, weight, bias, target_logp)
        if not torch.isfinite(total):
            raise FloatingPointError('Nonfinite objective')
        total.backward()
        gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs().max()))
        if not np.isfinite(gradient):
            raise FloatingPointError('Nonfinite gradient')
        history.append(dict(closure_evaluation=len(history) + 1, iteration=int(optimizer.state[weight].get('n_iter', 0)),
            objective=float(total.detach()), base_objective=float(base_loss.detach()), known_source_anchor=float(anchor.detach()),
            objective_components={name: float(components[j].detach()) for j, name in enumerate(original.GROUPS)},
            gradient_infinity_norm=gradient, elapsed_seconds=time.monotonic() - started))
        if len(history) == 1 or len(history) % 50 == 0:
            base.write(folder / 'history.json', history)
            print('COVERAGE_HEAD_CLOSURE', json.dumps(dict(seed=seed, **history[-1])), flush=True)
        return total

    try:
        optimizer.step(closure)
    except (RuntimeError, FloatingPointError) as error:
        failure = dict(type=type(error).__name__, message=str(error))
    final_loss, final_gradient = None, None
    finite_state = bool(torch.isfinite(weight).all() and torch.isfinite(bias).all())
    if finite_state:
        try:
            optimizer.zero_grad(set_to_none=True)
            terminal, _, _, _ = objective(features, y, counts, group, weight, bias, target_logp)
            terminal.backward()
            final_loss = float(terminal.detach())
            final_gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs().max()))
            if not np.isfinite(final_loss) or not np.isfinite(final_gradient):
                raise FloatingPointError('Nonfinite terminal objective/gradient')
            comparisons['S'] = readout(features, y, counts, group, data['rows'], weight, bias, target_logp)
            assert comparisons['S']['total_objective'] == final_loss
        except (RuntimeError, FloatingPointError) as error:
            failure = dict(type=type(error).__name__, message=str(error))
            final_loss, final_gradient = None, None
    else:
        failure = failure or dict(type='FloatingPointError', message='Nonfinite terminal head parameters')
    stop = original.stop_evidence(optimizer, weight, history, final_gradient, final_loss, settings, failure)
    torch.save(dict(weight=weight.detach().clone(), bias=bias.detach().clone()), folder / 'terminal_head.pt')
    torch.save(optimizer.state_dict(), folder / 'optimizer_state.pt')
    base.write(folder / 'history.json', history)
    changes = {}
    for name, w, b in [('A', a['weight'], a['bias']), ('L', l_head['weight'], l_head['bias']), ('S', weight.detach(), bias.detach())]:
        if torch.isfinite(w).all() and torch.isfinite(b).all():
            changes[name] = dict(weight_changed_elements=int(torch.count_nonzero(w != a['weight'])),
                bias_changed_elements=int(torch.count_nonzero(b != a['bias'])),
                weight_delta_l2=float((w - a['weight']).norm()), bias_delta_l2=float((b - a['bias']).norm()))
    result = dict(status='terminal_iterate_recorded' if failure is None else 'failed_terminal_state_recorded', seed=seed,
        subtype='native_known_coverage_frozen_head', comparisons=comparisons, stop=stop, failure=failure,
        finite_state=finite_state, head_parameters=8980, precision='float64',
        regularization='known_source_KL_only; no_parameter_L2_or_weight_decay', settings=settings,
        parameter_changes_from_A=changes, new_head_fits=1, new_parameter_fits=1, new_neural_fits=1,
        optimizer_step_calls=1, elapsed_fit_seconds=time.monotonic() - started,
        process_peak_resident_memory_bytes=peak_memory_bytes(), memory_scope='Process high-water mark through this seed, including prior seeds',
        materialized_feature_bytes=features.numel() * features.element_size(),
        detached_target_bytes=target_logp.numel() * target_logp.element_size(),
        terminal_head_sha256=base.SHA(folder / 'terminal_head.pt'), optimizer_state_sha256=base.SHA(folder / 'optimizer_state.pt'),
        history_sha256=base.SHA(folder / 'history.json'), final_objective_recomputed=True,
        history_semantics='Closure evaluations include line-search trials, not only accepted iterates; objective is base plus anchor',
        evaluations_performed_on_development=0, calibration_fits=0,
        model_selection='Sole terminal LBFGS iterate', interpretation='S changes native-known support and within-group weighting; fixed cap does not imply convergence')
    base.write(folder / 'result.json', result)
    return result


def prepare_seed(plan, seed, folder, manifest, raw):
    key, entry = str(seed), plan['per_seed'][str(seed)]
    verify = lambda path, expected=None: base.verified(ROOT / path, expected or plan['sources_sha256'][path])
    l_summary = base.READ(ROOT / plan['paths']['L_summary'])
    assert l_summary['plan_sha256'] == base.SHA(ROOT / plan['paths']['L_plan'])
    assert l_summary['fitter_sha256'] == base.SHA(L_PATH)
    saved = base.READ(ROOT / entry['L_summary'])
    assert saved == l_summary['seeds'][key] and saved['status'] == 'terminal_iterate_recorded'
    verify(entry['L_register'], saved['fit_register_sha256'])
    register = base.READ(ROOT / entry['L_register'])
    assert register['identity'] == saved['identity']
    receipt = base.READ(ROOT / entry['L_feature_receipt'])
    verify(entry['L_feature_receipt'], saved['identity']['feature_receipt_sha256'])
    assert receipt == saved['feature_receipt'] == register['feature_receipt']
    verify(entry['L_features'], receipt['feature_file_sha256'])
    verify(entry['L_manifest'], receipt['input_manifest_sha256'])
    old, old_manifest = arrays(ROOT / entry['L_features']), base.READ(ROOT / entry['L_manifest'])
    old_rows = old_manifest['rows']
    assert old_manifest['receipt'] == receipt['input_receipt']
    assert all(row['split'] == 'train' for row in old_rows)
    for name, dtype, receipt_key in [('features','<f4','feature_array_sha256'), ('y','<i8','labels_sha256'),
            ('multiplicity','<f8','multiplicity_float64_sha256'), ('group','<i8','group_sha256')]:
        assert base.ARRAY_SHA(old[name], dtype) == receipt[receipt_key]
    assert old['features'].shape == (len(old_rows),448) and old['features'].dtype == np.float32
    assert [float(old['multiplicity'][old['group'] == role].sum()) for role in range(4)] == [100000,1600,4800,1600]
    for service in SERVICES[:4]:
        mask = np.asarray([row.get('service') == service and row['group'] == 1 for row in old_rows])
        assert old['multiplicity'][mask].sum() == 400
    assert not {row['capture_id'] for row in manifest['rows']} & {row['capture_id'] for row in old_rows if 'capture_id' in row}
    verify(entry['L_targets'], saved['identity']['source_targets_sha256'])
    shutil.copyfile(ROOT / entry['L_targets'], folder / 'source_targets.npz')
    target = arrays(folder / 'source_targets.npz')
    assert target['target_logp'].shape == target['A_logits'].shape == (100000,20)
    assert target['target_logp'].dtype == np.float64 and np.isfinite(target['target_logp']).all()
    info = entry['initial_model']
    verify(info['checkpoint_path'], info['checkpoint_sha256'])
    initial = torch.load(ROOT / info['checkpoint_path'], map_location='cpu', weights_only=True)
    initial_sha = base.state_digest(initial)
    assert initial_sha == receipt['extractor_state_sha256']
    assert info['checkpoint_sha256'] == receipt['A_checkpoint_sha256']
    model = base.teacher.make_model(entry['config'])
    model.load_state_dict(initial, strict=True)
    model.eval().requires_grad_(False)
    assert not any(module.training for module in model.modules())
    captures = []
    hook = model.backbone.classifier.register_forward_pre_hook(lambda module,args: captures.append(args[0].detach().clone()))
    try:
        with torch.inference_mode():
            logits = model(torch.from_numpy(base.r.runner.clip(raw)))
            assert len(captures) == 1 and captures[0].shape == (8,448)
            reconstruction = F.linear(captures[0], initial['backbone.classifier.weight'], initial['backbone.classifier.bias'])
            error = float((logits-reconstruction).abs().max())
            assert error <= 1e-6 and torch.isfinite(captures[0]).all()
            new_features = captures[0].numpy().copy()
    finally:
        hook.remove()
    assert base.state_digest(model.state_dict()) == initial_sha
    features = np.concatenate([old['features'],new_features])
    y = np.concatenate([old['y'],np.asarray([row['y'] for row in manifest['rows']],np.int64)])
    group = np.concatenate([old['group'],np.ones(8,np.int64)])
    multiplicity = native_weights(old['multiplicity'],old['group'],8)
    rows = copy.deepcopy(old_rows)
    for i,row in enumerate(rows):
        if row['group'] == 1:
            row['L_original_multiplicity'] = row['multiplicity']
            row['multiplicity'] = float(multiplicity[i])
    for i,row in enumerate(manifest['rows']):
        rows.append(dict(copy.deepcopy(row), id='S_native_known:'+row['id'], native_id=row['id'],
            group=1,group_name='native_known',input_index=i,pool_source='S_fresh_TRAIN8',
            multiplicity=ALLOCATION['new_session_weight']))
    assert np.allclose([multiplicity[group==role].sum() for role in range(4)],[100000,1600,4800,1600],rtol=0,atol=1e-9)
    for service in SERVICES:
        mask = np.asarray([row.get('service') == service and row['group'] == 1 for row in rows])
        assert abs(multiplicity[mask].sum()-1600/6) <= 1e-9
    assert np.array_equal(features[:len(old_rows)],old['features']) and np.array_equal(y>=0,group<2)
    np.savez_compressed(folder/'features.npz',features=features,y=y,multiplicity=multiplicity,group=group)
    base.write(folder/'input_manifest.json',dict(rows=rows,allocation=ALLOCATION,
        unchanged_L_roles=[0,2,3],existing_features_and_order_exact=True,
        S_train_admission_sha256=base.SHA(ROOT/plan['paths']['train_manifest'])))
    new_receipt = dict(status='native_known_coverage_features_prepared',seed=seed,
        feature_file_sha256=base.SHA(folder/'features.npz'),input_manifest_sha256=base.SHA(folder/'input_manifest.json'),
        feature_array_sha256=base.ARRAY_SHA(features,'<f4'),labels_sha256=base.ARRAY_SHA(y,'<i8'),
        multiplicity_float64_sha256=base.ARRAY_SHA(multiplicity,'<f8'),group_sha256=base.ARRAY_SHA(group,'<i8'),
        extractor_state_sha256=initial_sha,A_checkpoint_sha256=info['checkpoint_sha256'],extractor_state_unchanged=True,
        classifier_input_reconstruction_max_abs_error=error,new_feature_forward_rows=8,new_feature_forward_batches=1,
        reused_feature_rows=len(old_rows),source_target_file_bytes_exact_L=True,new_target_forwards=0,
        source_targets_sha256=base.SHA(folder/'source_targets.npz'),L_feature_file_sha256=receipt['feature_file_sha256'],
        allocation=ALLOCATION,unchanged_L_roles=[0,2,3],old_native_relative_weights_preserved=True,
        development_forward_rows=0,calibration_fits=0,shape=list(features.shape))
    base.write(folder/'feature_receipt.json',new_receipt)
    l_result = base.READ(ROOT/entry['L_result'])
    verify(entry['L_result'],saved['result_sha256'])
    verify(entry['L_head'],l_result['terminal_head_sha256'])
    l_head = torch.load(ROOT/entry['L_head'],map_location='cpu',weights_only=True)
    a_head = {name:initial['backbone.classifier.'+name].double().clone() for name in ['weight','bias']}
    data = dict(features=torch.from_numpy(features).double(),y=torch.from_numpy(y),multiplicity=torch.from_numpy(multiplicity),
        group=torch.from_numpy(group),rows=rows,a_head=a_head,receipt=new_receipt)
    assert not torch.is_inference(data['features'])
    return data,torch.from_numpy(target['target_logp'].copy()),l_head


def prepare_plan():
    paths = dict(design=str((HERE/'design.json').relative_to(ROOT)),fitter=str(Path(__file__).relative_to(ROOT)),
        preparer=str((HERE/'prepare_cloud_training.py').relative_to(ROOT)),
        train_manifest=str((HERE/'admitted_data/input_manifest.json').relative_to(ROOT)),
        train_inputs=str((HERE/'admitted_data/inputs.npz').relative_to(ROOT)),
        admission=str((HERE/'admission.json').relative_to(ROOT)),
        protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        L_plan='experiments/2026-10-04_full_source_head/execution_plan.json',
        L_summary='experiments/2026-10-04_full_source_head/runs/summary.json',
        L_fitter=str(L_PATH.relative_to(ROOT)),I_plan='experiments/2026-10-04_frozen_feature_fit/execution_plan.json')
    design=base.READ(ROOT/paths['design']); lp=base.READ(ROOT/paths['L_plan']); ip=base.READ(ROOT/paths['I_plan'])
    assert design['status']=='registered_before_any_S_capture_or_fit'
    assert design['training']['native_allocation']==ALLOCATION and design['training']['consistency']==CONSISTENCY
    assert design['training']['optimizer']==lp['optimizer'] and design['training']['role_weights']==ROLE_WEIGHTS
    files=set(paths.values()); per_seed={}
    for seed in [42,43,44]:
        folder=HERE.parent/f'2026-10-04_full_source_head/runs/seed{seed}'
        entry=dict(initial_model=lp['per_seed'][str(seed)]['initial_model'],config=ip['per_seed'][str(seed)]['config'])
        for key,name in [('L_features','features.npz'),('L_manifest','input_manifest.json'),('L_feature_receipt','feature_receipt.json'),
                ('L_targets','source_targets.npz'),('L_summary','summary.json'),('L_register','fit_register.json'),
                ('L_result','result.json'),('L_head','terminal_head.pt')]:
            entry[key]=str((folder/name).relative_to(ROOT)); files.add(entry[key])
        files.add(entry['initial_model']['checkpoint_path']); per_seed[str(seed)]=entry
    if (ROOT/paths['train_manifest']).is_file():
        manifest=base.READ(ROOT/paths['train_manifest']); files.update(manifest['source_sha256'])
        assert manifest['design_sha256']==base.SHA(ROOT/paths['design'])
    for module in list(sys.modules.values())+[L]:
        name=getattr(module,'__file__',None)
        if name:
            path=Path(name).resolve()
            if path.is_file() and path.suffix=='.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:
                files.add(str(path.relative_to(ROOT)))
    pending=sorted(path for path in files if not (ROOT/path).is_file())
    plan=dict(status='draft_pending_training_admission' if pending else 'draft_ready_for_training_registration',
        created_utc=base.NOW(),seeds=[42,43,44],arm='S',output_dir='runs',paths=paths,per_seed=per_seed,
        optimizer=lp['optimizer'],role_weights=ROLE_WEIGHTS,consistency=CONSISTENCY,native_allocation=ALLOCATION,
        lbfgs_step_source_sha256=hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest(),
        objective_source_sha256=hashlib.sha256(inspect.getsource(objective).encode()).hexdigest(),
        runtime=dict(device='cpu',threads=1,interop_threads=1,nnpack=False,feature_precision='float32',head_precision='float64',feature_batch=64),
        pending_paths=pending,sources_sha256={path:base.SHA(ROOT/path) for path in sorted(files) if (ROOT/path).is_file()},
        expected_new_head_fits=3,expected_new_feature_forward_rows=24,expected_new_feature_forward_batches=3,
        expected_development_forward_rows=0,expected_calibration_fits=0,
        matched_control='Immutable existing L with same seed/A initialization/optimizer; no redundant L fit',
        registration_instructions='Require all8 fresh TRAIN admissions, regenerate draft, then register training_plan.json before feature/model/optimizer execution')
    base.write(HERE/'training_plan.draft.json',plan)
    print(json.dumps(dict(status=plan['status'],pending_paths=pending,sources=len(plan['sources_sha256']))))


def main(plan_path):
    plan_path=plan_path.resolve(); plan=base.READ(plan_path)
    assert plan['status']=='registered_before_training' and not plan['pending_paths']
    assert plan['seeds']==[42,43,44] and plan['output_dir']=='runs'
    original.verify_sources(plan)
    assert ROOT/plan['paths']['fitter']==Path(__file__).resolve()
    design=base.READ(ROOT/plan['paths']['design']); lp=base.READ(ROOT/plan['paths']['L_plan'])
    assert design['status']=='registered_before_any_S_capture_or_fit'
    assert plan['optimizer']==lp['optimizer']==design['training']['optimizer']
    assert plan['role_weights']==ROLE_WEIGHTS==design['training']['role_weights']
    assert plan['native_allocation']==ALLOCATION==design['training']['native_allocation']
    assert plan['consistency']==CONSISTENCY==design['training']['consistency']
    assert plan['lbfgs_step_source_sha256']==hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    assert plan['objective_source_sha256']==hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    manifest=base.READ(ROOT/plan['paths']['train_manifest'])
    assert manifest==base.READ(ROOT/plan['paths']['admission']) and manifest['status']=='cloud_training_admission_frozen'
    assert manifest['design_sha256']==base.SHA(ROOT/plan['paths']['design']) and manifest['admission_frozen_before_training']
    assert manifest['input_count']==manifest['registered_sessions']==8 and manifest['full_cohort_complete']
    assert not manifest['model_inference_performed'] and manifest['new_model_forwards']==0
    for field in ['capture_session_ids_disjoint','original_pcaps_disjoint','no_preflight_substitution','no_development_substitution']:
        assert manifest['preflight_leakage_check'][field]
    for path,digest in manifest['source_sha256'].items(): assert plan['sources_sha256'][path]==digest
    assert base.SHA(ROOT/plan['paths']['train_inputs'])==manifest['inputs_sha256']
    saved=arrays(ROOT/plan['paths']['train_inputs']); raw=saved['X']
    assert raw.dtype==np.int32 and raw.shape==(8,3,30) and base.ARRAY_SHA(raw,'<i4')==manifest['raw500_array_sha256']
    assert np.array_equal(saved['y'],[row['y'] for row in manifest['rows']]) and (saved['y']>=0).all()
    protocol=base.READ(ROOT/plan['paths']['protocol']); classes=protocol['class_order']
    base.r.runner.legacy.CLASSES=classes; base.teacher.legacy.CLASSES=classes
    assert manifest['class_order']==classes and len(classes)==20
    cases={row['id']:row for row in design['sessions']}
    for row in manifest['rows']:
        case=cases[row['capture_id']]
        assert row['split']=='train' and row['capture_id'].startswith('S_training_') and row['known']
        assert all(row[field]==case[field] for field in ['service','mode','repetition','order'])
        assert row['y']==classes.index(row['service']) and row['service'] in SERVICES[-2:]
    assert len({row['capture_id'] for row in manifest['rows']})==8
    output=HERE/'runs'; output.mkdir(exist_ok=False); summaries={}
    for seed in plan['seeds']:
        folder=output/f'seed{seed}'; folder.mkdir()
        data,targets,l_head=prepare_seed(plan,seed,folder,manifest,raw)
        entry=plan['per_seed'][str(seed)]
        identity=dict(plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(Path(__file__)),
            design_sha256=base.SHA(ROOT/plan['paths']['design']),L_plan_sha256=base.SHA(ROOT/plan['paths']['L_plan']),
            L_summary_sha256=base.SHA(ROOT/plan['paths']['L_summary']),L_terminal_head_sha256=base.SHA(ROOT/entry['L_head']),
            A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            feature_file_sha256=base.SHA(folder/'features.npz'),feature_receipt_sha256=base.SHA(folder/'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder/'input_manifest.json'),source_targets_sha256=base.SHA(folder/'source_targets.npz'),
            train_admission_sha256=base.SHA(ROOT/plan['paths']['train_manifest']))
        base.write(folder/'fit_register.json',dict(status='registered_before_optimizer_execution',registered_utc=base.NOW(),
            identity=identity,settings=plan['optimizer'],consistency=CONSISTENCY,role_weights=ROLE_WEIGHTS,
            native_allocation=ALLOCATION,feature_receipt=data['receipt'],source_target_unique_rows=100000,targets_detached=True))
        result=solve(folder,data,plan['optimizer'],seed,targets,l_head)
        summary=dict(status=result['status'],seed=seed,identity=identity,feature_receipt=data['receipt'],stop=result['stop'],
            result_path=str((folder/'result.json').relative_to(ROOT)),result_sha256=base.SHA(folder/'result.json'),
            fit_register_sha256=base.SHA(folder/'fit_register.json'),new_head_fits=1,new_parameter_fits=1,new_neural_fits=1,
            new_feature_forward_rows=8,new_feature_forward_batches=1,development_forward_rows=0,calibration_fits=0)
        base.write(folder/'summary.json',summary); summaries[str(seed)]=summary
        base.write(output/'progress.json',dict(completed_seeds=list(summaries),updated_utc=base.NOW()))
        del data,targets,l_head; gc.collect()
    original.verify_sources(plan)
    base.write(output/'summary.json',dict(status='training_only_solves_terminal',completed_utc=base.NOW(),seeds=summaries,
        plan_sha256=base.SHA(plan_path),fitter_sha256=base.SHA(Path(__file__)),subtype='native_known_coverage_frozen_head',
        new_head_fits=3,new_parameter_fits=3,new_neural_fits=3,new_feature_forward_rows=24,new_feature_forward_batches=3,
        development_forward_rows=0,source_reference_forward_rows=0,calibration_fits=0,gate_readouts=0,
        policy_adopted=False,final_test_opened=False,sources_unchanged=True))


def self_check():
    # No real inputs, model loads, optimizer execution, or development scoring.
    rng=np.random.default_rng(3)
    features=torch.tensor(rng.normal(size=(8,448)),dtype=torch.float64)
    group=torch.tensor([0,0,1,1,2,2,3,3]); y=torch.tensor([0,1,1,3,-1,-1,-1,-1])
    counts=np.asarray([50000,50000,800,800,2400,2400,800,800],np.float64)
    w=torch.tensor(rng.normal(size=(20,448))*.01,dtype=torch.float64,requires_grad=True)
    b=torch.zeros(20,dtype=torch.float64,requires_grad=True)
    target=F.log_softmax(F.linear(features[:2],w,b)/2,dim=1).detach()
    baseline=objective(features,y,torch.from_numpy(counts),group,w,b,target)[0]
    bg=torch.autograd.grad(baseline,(w,b))
    zero=objective(features,y,torch.from_numpy(native_weights(counts,group.numpy(),0)),group,w,b,target)[0]
    zg=torch.autograd.grad(zero,(w,b))
    assert baseline==zero and all(torch.equal(a,b) for a,b in zip(bg,zg))
    expanded=native_weights(counts,group.numpy(),8)
    assert abs(expanded[np.concatenate([group.numpy()==1,np.ones(8,bool)])].sum()-1600)<1e-9
    print(json.dumps(dict(zero_addition_loss_gradient_exact=True,expanded_native_total=1600,new_feature_forwards=0,new_fits=0)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan',action='store_true'); action.add_argument('--execute',action='store_true'); action.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path,default=HERE/'training_plan.json'); args=parser.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        if args.prepare_plan: prepare_plan()
        elif args.self_check: self_check()
        else: main(args.plan)

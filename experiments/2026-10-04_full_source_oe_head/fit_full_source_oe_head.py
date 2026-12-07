"""M: full existing source-OE support, with the immutable L population objective."""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import shutil
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L_PATH = HERE.parent / '2026-10-04_full_source_head' / 'fit_full_source_head.py'
spec = importlib.util.spec_from_file_location('immutable_L_population_fit', L_PATH)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
original, base = control.original, control.base
DESIGN_SHA = '6c366f649c3ecc70d363c3ea7693067dd5900e38a221df7e66fa539910ad4b1d'
objective = control.objective
peak_memory_bytes = control.peak_memory_bytes


def readout(*args):
    result = control.readout(*args)
    result['counting'] = 'Unique source/pool indices, not feature patterns; full source-known and source-OE weights are one per row, native weights reuse L.'
    return result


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
            print('FULL_SOURCE_OE_HEAD_CLOSURE', json.dumps(dict(seed=seed, **history[-1])), flush=True)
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
            comparisons['M'] = readout(features, y, counts, group, data['rows'], weight, bias, target_logp)
            assert comparisons['M']['total_objective'] == final_loss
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
    for name, w, b in [('A', a['weight'], a['bias']), ('L', l_head['weight'], l_head['bias']), ('M', weight.detach(), bias.detach())]:
        if torch.isfinite(w).all() and torch.isfinite(b).all():
            changes[name] = dict(weight_changed_elements=int(torch.count_nonzero(w != a['weight'])),
                bias_changed_elements=int(torch.count_nonzero(b != a['bias'])),
                weight_delta_l2=float((w - a['weight']).norm()), bias_delta_l2=float((b - a['bias']).norm()))
    result = dict(status='terminal_iterate_recorded' if failure is None else 'failed_terminal_state_recorded', seed=seed,
        subtype='full_source_OE_frozen_head', comparisons=comparisons, stop=stop, failure=failure,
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
        model_selection='Sole terminal LBFGS iterate', interpretation='M changes source-OE support and weighting; same iteration cap does not mean equal compute or convergence')
    base.write(folder / 'result.json', result)
    return result


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_execution' and plan['seeds'] == [42, 43, 44]
    assert ROOT / plan['paths']['fitter'] == Path(__file__).resolve()
    original.verify_sources(plan)
    base.verified(ROOT / plan['paths']['design'], DESIGN_SHA)
    design = base.READ(ROOT / plan['paths']['design'])
    assert plan['optimizer'] == design['fit']['optimizer']
    assert plan['role_weights'] == design['objective']['role_weights'] == control.ROLE_WEIGHTS
    assert plan['consistency'] == dict(temperature=2., coefficient=.5, source_known_draw_denominator=100000, outside_anchor=False)
    assert objective is control.objective
    assert plan['objective_reuse']['function_source_sha256'] == hashlib.sha256(inspect.getsource(objective).encode()).hexdigest()
    assert plan['objective_reuse']['status'] == 'unchanged_L_function_and_role_weights_verified'
    assert plan['lbfgs_step_source_sha256'] == hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location('M_full_OE_training_features', ROOT / plan['paths']['feature_preparation'])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    l_plan = base.READ(ROOT / plan['paths']['L_plan'])
    l_summary = base.READ(ROOT / plan['paths']['L_summary'])
    assert l_plan['optimizer'] == plan['optimizer'] and l_summary['status'] == 'training_only_solves_terminal'
    assert l_summary['plan_sha256'] == base.SHA(ROOT / plan['paths']['L_plan'])
    assert l_summary['fitter_sha256'] == base.SHA(L_PATH)
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'No overwrites; inspect existing run before recovery'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        seed_started = time.monotonic()
        folder = output / f'seed{seed}'
        folder.mkdir()
        data = helper.prepare_seed(plan, seed, folder)
        assert data['receipt']['sourceknown_features_labels_multiplicity_order_exact_L']
        assert all(data['receipt']['unchanged_L_roles'][str(role)]['values_and_order_exact'] for role in [0, 1, 3])
        assert data['features'].dtype == torch.float64 and not torch.is_inference(data['features'])
        assert data['features'].shape == (110058, 448) and torch.isfinite(data['features']).all()
        assert data['y'].dtype == data['group'].dtype == torch.int64 and data['multiplicity'].dtype == torch.float64
        assert torch.equal(data['y'] >= 0, data['group'] < 2)
        assert [int((data['group'] == role).sum()) for role in range(4)] == [100000, 34, 10000, 24]
        assert [int(data['multiplicity'][data['group'] == role].sum()) for role in range(4)] == [100000, 1600, 10000, 1600]
        source_known, source_oe = data['group'] == 0, data['group'] == 2
        assert torch.all(data['multiplicity'][source_known | source_oe] == 1)
        assert torch.equal(torch.nonzero(source_known, as_tuple=True)[0], torch.arange(100000))
        entry = plan['per_seed'][str(seed)]
        l_seed = l_summary['seeds'][str(seed)]
        l_result = base.READ(ROOT / entry['L_result'])
        assert base.SHA(ROOT / entry['L_result']) == l_seed['result_sha256']
        base.verified(ROOT / entry['L_head'], l_result['terminal_head_sha256'])
        l_head = torch.load(ROOT / entry['L_head'], map_location='cpu', weights_only=True)
        base.verified(ROOT / entry['L_targets'], l_seed['identity']['source_targets_sha256'])
        assert base.ARRAY_SHA(data['a_head']['weight'].numpy(), '<f8') == l_seed['identity']['A_head_weight_float64_sha256']
        assert base.ARRAY_SHA(data['a_head']['bias'].numpy(), '<f8') == l_seed['identity']['A_head_bias_float64_sha256']
        with np.load(ROOT / entry['L_targets'], allow_pickle=False) as saved:
            assert set(saved.files) == {'A_logits', 'target_logp'}
            target_array = saved['target_logp'].copy()
            assert target_array.dtype == np.float64 and target_array.shape == (100000, 20)
            assert np.isfinite(target_array).all()
        target_logp = torch.from_numpy(target_array)
        assert not target_logp.requires_grad and not torch.is_inference(target_logp)
        # Source-known features and order are proved identical by the helper;
        # preserve L's exact target bytes rather than run another target forward.
        shutil.copyfile(ROOT / entry['L_targets'], folder / 'source_targets.npz')
        assert base.SHA(folder / 'source_targets.npz') == l_seed['identity']['source_targets_sha256']
        identity = dict(plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)),
            feature_preparation_sha256=base.SHA(ROOT / plan['paths']['feature_preparation']),
            I_plan_sha256=base.SHA(ROOT / plan['paths']['I_plan']),
            L_plan_sha256=base.SHA(ROOT / plan['paths']['L_plan']), L_summary_sha256=base.SHA(ROOT / plan['paths']['L_summary']),
            feature_file_sha256=base.SHA(folder / 'features.npz'), feature_receipt_sha256=base.SHA(folder / 'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder / 'input_manifest.json'),
            A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            A_head_weight_float64_sha256=l_seed['identity']['A_head_weight_float64_sha256'],
            A_head_bias_float64_sha256=l_seed['identity']['A_head_bias_float64_sha256'],
            L_terminal_head_sha256=l_result['terminal_head_sha256'], source_targets_sha256=base.SHA(folder / 'source_targets.npz'))
        base.write(folder / 'fit_register.json', dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(),
            seed=seed, identity=identity, settings=plan['optimizer'], consistency=plan['consistency'],
            role_weights=control.ROLE_WEIGHTS, feature_receipt=data['receipt'],
            source_target_unique_rows=100000, source_target_draws=100000, targets_detached=True,
            reused_source_targets_path=entry['L_targets'], new_target_head_forward_rows=0,
            new_head_fits_so_far=0, stopping='Training total objective and fixed LBFGS settings only; sole terminal iterate'))
        result = solve(folder, data, plan['optimizer'], seed, target_logp, l_head)
        original.verify_sources(plan)
        summary = dict(status=result['status'], seed=seed, identity=identity,
            result_path=str((folder / 'result.json').relative_to(ROOT)), result_sha256=base.SHA(folder / 'result.json'),
            fit_register_sha256=base.SHA(folder / 'fit_register.json'), feature_receipt=data['receipt'], stop=result['stop'],
            new_head_fits=1, new_parameter_fits=1, new_neural_fits=1, elapsed_seed_seconds=time.monotonic() - seed_started,
            new_feature_forward_rows=data['receipt']['new_feature_forward_rows'],
            new_feature_forward_batches=data['receipt']['new_feature_forward_batches'], new_target_head_forward_rows=0,
            development_forward_rows=0, calibration_fits=0)
        base.write(folder / 'summary.json', summary)
        summaries[str(seed)] = summary
        base.write(output / 'progress.json', dict(status='running' if len(summaries) < 3 else 'terminal',
            completed_seeds=list(summaries), updated_utc=base.NOW()))
        del data, target_logp, target_array, source_known, source_oe, l_head
        gc.collect()
    original.verify_sources(plan)
    base.write(output / 'summary.json', dict(status='training_only_solves_terminal', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_head_fits=3, new_parameter_fits=3, new_neural_fits=3, subtype='full_source_OE_frozen_head',
        new_feature_forward_rows=sum(s['new_feature_forward_rows'] for s in summaries.values()),
        new_feature_forward_batches=sum(s['new_feature_forward_batches'] for s in summaries.values()), new_target_head_forward_rows=0,
        process_peak_resident_memory_bytes=peak_memory_bytes(),
        development_forward_rows=0, source_reference_forward_rows=0, calibration_fits=0, gate_readouts=0,
        policy_adopted=False, final_test_opened=False, sources_unchanged=True))
    print('FULL_SOURCE_OE_HEAD_FIT_TERMINAL', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'execution_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)

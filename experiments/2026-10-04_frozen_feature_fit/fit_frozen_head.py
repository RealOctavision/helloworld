"""One fixed training-only frozen-feature linear-head solve per declared seed."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-03_domain_adaptation'))
import train_pilot as base

HEAD = {'backbone.classifier.weight', 'backbone.classifier.bias'}
GROUPS = ['source_known', 'native_known', 'source_OE', 'native_OE']
DESIGN_SHA = 'f60bf7b8a1f6a4930f4b66d9552dfe958ce35328f36b79ca781692dc092937d5'


def verify_sources(plan):
    for rel, digest in plan['sources_sha256'].items():
        base.verified(ROOT / rel, digest)


def objective(features, y, multiplicity, group, weight, bias):
    """Each population has 6400 draws; native/source role weights are 1/4, 3/4."""
    logits = F.linear(features, weight, bias)
    logp = F.log_softmax(logits, dim=1)
    known = group < 2
    losses = torch.where(known, -logp.gather(1, y.clamp_min(0)[:, None]).squeeze(1), -logp.mean(1))
    contributions = torch.stack([(losses[group == role] * multiplicity[group == role]).sum() / 6400
                                 * (1. if role < 2 else .1) for role in range(4)])
    return contributions.sum(), contributions, logits


def readout(features, y, multiplicity, group, rows, weight, bias):
    with torch.no_grad():
        loss, contributions, logits = objective(features, y, multiplicity, group, weight, bias)
        pred = logits.argmax(1)
        logp = F.log_softmax(logits, dim=1)
        point_loss = torch.where(group < 2, -logp.gather(1, y.clamp_min(0)[:, None]).squeeze(1), -logp.mean(1))

        def describe(mask):
            n = int(mask.sum())
            if not n:
                return dict(unique_indices=0, draws=0)
            known = mask & (group < 2)
            n_known = int(known.sum())
            known_draws = int(multiplicity[known].sum())
            correct = (pred == y) & known
            return dict(unique_indices=n, draws=int(multiplicity[mask].sum()),
                known_unique_indices=n_known, known_draws=known_draws,
                known_correct_unique_indices=int(correct.sum()),
                known_correct_draws=int(multiplicity[correct].sum()),
                known_accuracy_unique_indices=float(correct.sum() / n_known) if n_known else None,
                known_accuracy_draw_weighted=float(multiplicity[correct].sum() / known_draws) if known_draws else None,
                mean_loss_draw_weighted=float((point_loss[mask] * multiplicity[mask]).sum() / multiplicity[mask].sum()))

        roles = {}
        for role, name in enumerate(GROUPS):
            roles[name] = dict(**describe(group == role), objective_contribution=float(contributions[role]))
        native = group == 1
        services, captures = {}, {}
        for field, destination in [('service', services), ('capture_id', captures)]:
            for value in sorted({row[field] for i, row in enumerate(rows) if int(group[i]) == 1}):
                mask = torch.as_tensor([row.get(field) == value for row in rows], dtype=torch.bool) & native
                destination[value] = describe(mask)
        assert torch.isfinite(loss) and torch.isfinite(logits).all()
        return dict(objective=float(loss), roles=roles, known=describe(group < 2),
            native_known_by_service=services, native_known_by_capture=captures,
            counting='Unique source/pool indices within each role, not unique feature patterns; multiplicities count scheduled draws')


def extract_features(folder, prepared, initial, h_state, config):
    assert set(initial) == set(h_state)
    assert all(torch.equal(value, h_state[name]) for name, value in initial.items() if name not in HEAD)
    model = base.teacher.make_model(config)
    model.load_state_dict(initial, strict=True)
    model.requires_grad_(False)
    model.eval()
    before = base.state_digest(model.state_dict())
    x = prepared['X']
    assert x.dtype == torch.float32 and x.device.type == 'cpu' and x.ndim == 3 and x.shape[1:] == (3, 30)
    captures = []
    hook = model.backbone.classifier.register_forward_pre_hook(lambda module, args: captures.append(args[0].detach().clone()))
    blocks, maximum_error, batches = [], 0., 0
    started = time.monotonic()
    try:
        with torch.inference_mode():
            for begin in range(0, len(x), 64):
                captures.clear()
                logits = model(x[begin:begin + 64])
                assert len(captures) == 1
                features = captures[0]
                assert features.shape == (len(logits), 448) and torch.isfinite(features).all()
                reconstructed = F.linear(features, initial['backbone.classifier.weight'], initial['backbone.classifier.bias'])
                error = float((logits - reconstructed).abs().max())
                assert error <= 1e-6, f'Classifier-input reconstruction error {error}'
                maximum_error = max(maximum_error, error)
                blocks.append(features.cpu().numpy().copy())
                batches += 1
    finally:
        hook.remove()
    assert base.state_digest(model.state_dict()) == before == base.state_digest(initial)
    cached = np.concatenate(blocks).astype(np.float32)
    np.savez_compressed(folder / 'inputs.npz', X=x.numpy(), y=prepared['y'],
                        multiplicity=prepared['multiplicity'], group=prepared['group'])
    np.savez_compressed(folder / 'features.npz', features=cached, y=prepared['y'],
                        multiplicity=prepared['multiplicity'], group=prepared['group'])
    base.write(folder / 'input_manifest.json', dict(rows=prepared['rows'], receipt=prepared['receipt']))
    receipt = dict(input_file_sha256=base.SHA(folder / 'inputs.npz'), feature_file_sha256=base.SHA(folder / 'features.npz'),
        input_manifest_sha256=base.SHA(folder / 'input_manifest.json'), input_array_sha256=base.ARRAY_SHA(x.numpy(), '<f4'),
        feature_array_sha256=base.ARRAY_SHA(cached, '<f4'), labels_sha256=base.ARRAY_SHA(prepared['y'], '<i8'),
        multiplicity_sha256=base.ARRAY_SHA(prepared['multiplicity'], '<i8'), group_sha256=base.ARRAY_SHA(prepared['group'], '<i8'),
        shape=list(cached.shape), feature_forward_batches=batches, feature_forward_rows=len(cached),
        seconds=time.monotonic() - started, classifier_input_reconstruction_max_abs_error=maximum_error,
        A_H_nonclassifier_tensors_exact=True, extractor_state_unchanged=True, extractor_state_sha256=before,
        extractor_mode='eval, CPU1, FP32, NNPack disabled, all parameters frozen', development_forward_rows=0)
    base.write(folder / 'feature_receipt.json', receipt)
    # Materialize outside inference_mode: head backward must be able to save X.
    return torch.from_numpy(cached.copy()).to(torch.float64), receipt


def stop_evidence(optimizer, parameter, history, final_gradient, final_loss, settings, failure):
    state = optimizer.state[parameter]
    iterations, evaluations = int(state.get('n_iter', 0)), int(state.get('func_evals', 0))
    if failure is None:
        assert evaluations == len(history), 'Optimizer closure accounting mismatch'
    direction = state.get('d')
    previous_gradient = state.get('prev_flat_grad')
    directional = float(previous_gradient.dot(direction)) if direction is not None and previous_gradient is not None else None
    step_size = float((direction * state['t']).abs().max()) if direction is not None and state.get('t') is not None else None
    objective_change = abs(final_loss - float(state['prev_loss'])) if final_loss is not None and state.get('prev_loss') is not None else None
    # Numerical failure is evidence to save, including when optimizer state is nonfinite.
    directional, step_size, objective_change = [value if value is not None and np.isfinite(value) else None
                                                for value in [directional, step_size, objective_change]]
    flags = dict(iteration_cap_reached=iterations >= settings['max_iter'], evaluation_cap_reached=evaluations >= settings['max_eval'],
        gradient_tolerance_met=final_gradient is not None and final_gradient <= settings['tolerance_grad'],
        step_tolerance_met=step_size is not None and step_size <= settings['tolerance_change'],
        objective_change_tolerance_met=objective_change is not None and objective_change < settings['tolerance_change'],
        directional_tolerance_met=directional is not None and directional > -settings['tolerance_change'])
    last_closure_iteration = history[-1]['iteration'] if history else None
    if failure:
        reason = 'numerical_or_optimizer_failure'
    elif iterations == 0 and flags['gradient_tolerance_met']:
        reason = 'initial_gradient_tolerance'
    elif last_closure_iteration is not None and last_closure_iteration < iterations and flags['directional_tolerance_met']:
        reason = 'directional_tolerance_before_new_line_search'
    elif flags['iteration_cap_reached']:
        reason = 'iteration_cap'
    elif flags['evaluation_cap_reached']:
        reason = 'evaluation_cap'
    elif flags['gradient_tolerance_met']:
        reason = 'gradient_tolerance'
    elif flags['step_tolerance_met']:
        reason = 'step_tolerance'
    elif flags['objective_change_tolerance_met']:
        reason = 'objective_change_tolerance'
    else:
        reason = 'optimizer_stopped_unresolved'
    return dict(reason_inferred_from_recorded_state=reason, flags=flags, optimizer_iterations=iterations,
        optimizer_function_evaluations=evaluations, closure_evaluations=len(history), last_closure_iteration=last_closure_iteration,
        final_gradient_infinity_norm=final_gradient, last_recorded_directional_derivative=directional,
        last_recorded_step_infinity_norm=step_size, objective_change_from_optimizer_previous_loss=objective_change,
        final_gradient_evaluations_excluded_from_optimizer_count=1 if final_gradient is not None else 0,
        convergence='First-order tolerance satisfied' if flags['gradient_tolerance_met'] and not failure else 'Convergence not established',
        caution='Stop branch inferred conservatively from installed LBFGS state; a cap or small-step/objective stop is not a global-optimum claim')


def solve(folder, features, prepared, initial, h_state, settings, seed):
    y = torch.as_tensor(prepared['y'], dtype=torch.int64)
    multiplicity = torch.as_tensor(prepared['multiplicity'], dtype=torch.float64)
    group = torch.as_tensor(prepared['group'], dtype=torch.int64)
    assert features.dtype == torch.float64 and not torch.is_inference(features)
    assert [int(multiplicity[group == i].sum()) for i in range(4)] == [4800, 1600, 4800, 1600]
    assert torch.equal(y >= 0, group < 2) and (multiplicity > 0).all()
    a_weight = initial['backbone.classifier.weight'].double()
    a_bias = initial['backbone.classifier.bias'].double()
    h_weight = h_state['backbone.classifier.weight'].double()
    h_bias = h_state['backbone.classifier.bias'].double()
    comparisons = {name: readout(features, y, multiplicity, group, prepared['rows'], weight, bias)
                   for name, weight, bias in [('A', a_weight, a_bias), ('H', h_weight, h_bias)]}
    weight, bias = torch.nn.Parameter(a_weight.clone()), torch.nn.Parameter(a_bias.clone())
    optimizer = torch.optim.LBFGS([weight, bias], **settings)
    history, failure = [], None
    started = time.monotonic()

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss, components, _ = objective(features, y, multiplicity, group, weight, bias)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite objective')
        loss.backward()
        gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs().max()))
        if not np.isfinite(gradient):
            raise FloatingPointError('Nonfinite gradient')
        history.append(dict(closure_evaluation=len(history) + 1, iteration=int(optimizer.state[weight].get('n_iter', 0)),
            objective=float(loss.detach()), objective_components={name: float(components[i].detach()) for i, name in enumerate(GROUPS)},
            gradient_infinity_norm=gradient, elapsed_seconds=time.monotonic() - started))
        if len(history) == 1 or len(history) % 50 == 0:
            base.write(folder / 'history.json', history)
            print('FROZEN_HEAD_CLOSURE', json.dumps(dict(seed=seed, **history[-1])), flush=True)
        return loss

    try:
        optimizer.step(closure)  # Return value is initial loss, never the final readout.
    except (RuntimeError, FloatingPointError) as error:
        failure = dict(type=type(error).__name__, message=str(error))
    final_loss, final_gradient = None, None
    finite_state = bool(torch.isfinite(weight).all() and torch.isfinite(bias).all())
    if finite_state:
        try:
            optimizer.zero_grad(set_to_none=True)
            terminal_loss, _, _ = objective(features, y, multiplicity, group, weight, bias)
            terminal_loss.backward()
            final_loss = float(terminal_loss.detach())
            final_gradient = max(float(weight.grad.abs().max()), float(bias.grad.abs().max()))
            if not np.isfinite(final_loss) or not np.isfinite(final_gradient):
                raise FloatingPointError('Nonfinite terminal objective/gradient')
            comparisons['I'] = readout(features, y, multiplicity, group, prepared['rows'], weight, bias)
            assert comparisons['I']['objective'] == final_loss
        except (RuntimeError, FloatingPointError) as error:
            failure = dict(type=type(error).__name__, message=str(error))
            final_loss, final_gradient = None, None
    else:
        failure = failure or dict(type='FloatingPointError', message='Nonfinite terminal head parameters')
    stop = stop_evidence(optimizer, weight, history, final_gradient, final_loss, settings, failure)
    torch.save(dict(weight=weight.detach().clone(), bias=bias.detach().clone()), folder / 'terminal_head.pt')
    torch.save(optimizer.state_dict(), folder / 'optimizer_state.pt')
    base.write(folder / 'history.json', history)
    parameter_changes = {}
    for name, w, b in [('A', a_weight, a_bias), ('H', h_weight, h_bias), ('I', weight.detach(), bias.detach())]:
        if torch.isfinite(w).all() and torch.isfinite(b).all():
            parameter_changes[name] = dict(weight_changed_elements=int(torch.count_nonzero(w != a_weight)),
                bias_changed_elements=int(torch.count_nonzero(b != a_bias)),
                weight_delta_l2=float((w - a_weight).norm()), bias_delta_l2=float((b - a_bias).norm()))
    result = dict(status='terminal_iterate_recorded' if failure is None else 'failed_terminal_state_recorded', seed=seed,
        subtype='training_only_linear_head_diagnostic', comparisons=comparisons, stop=stop, failure=failure,
        finite_state=finite_state, head_parameters=8980, precision='float64', regularization='none', settings=settings,
        parameter_changes_from_A=parameter_changes, new_head_fits=1, new_parameter_fits=1, new_neural_fits=1,
        optimizer_step_calls=1, elapsed_fit_seconds=time.monotonic() - started,
        terminal_head_sha256=base.SHA(folder / 'terminal_head.pt'), optimizer_state_sha256=base.SHA(folder / 'optimizer_state.pt'),
        history_sha256=base.SHA(folder / 'history.json'), final_objective_recomputed=True,
        history_semantics='Closure evaluations include line-search trials; they are not a sequence of accepted iterates',
        evaluations_performed_on_development=0, calibration_fits=0, model_selection='Sole terminal LBFGS iterate',
        interpretation='Empirical training fit only; eval features and unregularized optimizer differ from H training recipe')
    base.write(folder / 'result.json', result)
    return result


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = base.READ(plan_path)
    assert plan['status'] == 'registered_before_execution' and plan['seeds'] == [42, 43, 44]
    path = lambda name: ROOT / plan['paths'][name]
    assert path('fitter').resolve() == Path(__file__).resolve()
    verify_sources(plan)
    base.verified(path('design'), DESIGN_SHA)
    design = base.READ(path('design'))
    settings = {key: value for key, value in design['optimizer'].items() if key not in ['name', 'policy']}
    assert plan['optimizer'] == settings
    assert plan['lbfgs_step_source_sha256'] == hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location('frozen_head_training_inputs', path('input_preparation'))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    protocol = base.READ(path('protocol'))
    base.r.runner.legacy.CLASSES = protocol['class_order']
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'Existing results/process require inspection before recovery; no overwrites'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        entry = plan['per_seed'][str(seed)]
        assert entry['initial_model'] == protocol['seeds'][str(seed)]['models']['original']
        initial_path = ROOT / entry['initial_model']['checkpoint_path']
        base.verified(initial_path, entry['initial_model']['checkpoint_sha256'])
        h_metrics = base.READ(ROOT / entry['control_H_metrics'])
        assert h_metrics['status'] == 'complete' and h_metrics['trainable_parameters'] == 8980
        h_path = ROOT / h_metrics['checkpoint_path']
        base.verified(h_path, h_metrics['checkpoint_sha256'])
        assert entry['config'] == h_metrics['config']
        prepared = helper.prepare_seed(plan, seed)
        initial = torch.load(initial_path, map_location='cpu', weights_only=True)
        h_state = torch.load(h_path, map_location='cpu', weights_only=True)
        folder = output / f'seed{seed}'
        folder.mkdir()
        features, receipt = extract_features(folder, prepared, initial, h_state, entry['config'])
        identity = dict(plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)),
            input_preparation_sha256=base.SHA(path('input_preparation')), A_checkpoint_sha256=base.SHA(initial_path),
            H_checkpoint_sha256=base.SHA(h_path), feature_receipt_sha256=base.SHA(folder / 'feature_receipt.json'))
        base.write(folder / 'fit_register.json', dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(),
            seed=seed, identity=identity, settings=settings, feature_receipt=receipt, input_receipt=prepared['receipt'],
            mode='eval cached features, float64 head solve', role_draw_totals=[4800, 1600, 4800, 1600],
            known_draw_denominator=6400, outside_draw_denominator=6400, source_outside_multiplier=.1,
            stopping='Training objective and fixed LBFGS settings only', excluded='No development/ref/calibration inputs in cache/objective/stopping'))
        result = solve(folder, features, prepared, initial, h_state, settings, seed)
        assert base.state_digest(initial) == receipt['extractor_state_sha256']
        verify_sources(plan)
        summary = dict(status=result['status'], seed=seed, identity=identity, result_path=str((folder / 'result.json').relative_to(ROOT)),
            result_sha256=base.SHA(folder / 'result.json'), feature_receipt=receipt, stop=result['stop'],
            fit_register_sha256=base.SHA(folder / 'fit_register.json'),
            new_head_fits=1, new_parameter_fits=1, new_neural_fits=1, development_forward_rows=0, calibration_fits=0)
        base.write(folder / 'summary.json', summary)
        summaries[str(seed)] = summary
        base.write(output / 'progress.json', dict(status='running' if len(summaries) < 3 else 'terminal',
            completed_seeds=list(summaries), updated_utc=base.NOW()))
    verify_sources(plan)
    base.write(output / 'summary.json', dict(status='training_only_solves_terminal', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_head_fits=3, new_parameter_fits=3, new_neural_fits=3, subtype='training_only_linear_head_diagnostic',
        new_feature_forward_batches=sum(s['feature_receipt']['feature_forward_batches'] for s in summaries.values()),
        new_feature_forward_rows=sum(s['feature_receipt']['feature_forward_rows'] for s in summaries.values()),
        development_forward_rows=0, source_reference_forward_rows=0, calibration_fits=0,
        gate_readouts=0, policy_adopted=False, final_test_opened=False, sources_unchanged=True))
    print('FROZEN_FEATURE_FIT_TERMINAL', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'execution_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)

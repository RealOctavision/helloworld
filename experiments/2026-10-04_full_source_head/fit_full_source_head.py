"""L: full known-source frozen-feature solve with unchanged population weights."""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import inspect
import json
import resource
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
K_PATH = HERE.parent / '2026-10-04_frozen_head_consistency' / 'fit_anchored_head.py'
spec = importlib.util.spec_from_file_location('immutable_K_head_fit', K_PATH)
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)
original, base = control.original, control.base
DESIGN_SHA = 'f001c01dd3019548be12421785a321dcb7c6f7ba26ce05e7e13a9f993f024d31'
TEMPERATURE, COEFFICIENT = 2., .5
ROLE_WEIGHTS = [.75, .25, .075, .025]


def objective(features, y, multiplicity, group, weight, bias, target_logp):
    logits = F.linear(features, weight, bias)
    logp = F.log_softmax(logits, dim=1)
    point_loss = torch.where(group < 2, -logp.gather(1, y.clamp_min(0)[:, None]).squeeze(1), -logp.mean(1))
    components = torch.stack([(point_loss[group == role] * multiplicity[group == role]).sum()
                              / multiplicity[group == role].sum() * ROLE_WEIGHTS[role] for role in range(4)])
    source = group == 0
    source_logp = F.log_softmax(logits[source] / TEMPERATURE, dim=1)
    point_kl = (target_logp.exp() * (target_logp - source_logp)).sum(1)
    anchor = COEFFICIENT * TEMPERATURE ** 2 * (point_kl * multiplicity[source]).sum() / multiplicity[source].sum()
    base_loss = components.sum()
    return base_loss + anchor, base_loss, components, anchor


def readout(features, y, multiplicity, group, rows, weight, bias, target_logp):
    with torch.no_grad():
        total, base_loss, components, anchor = objective(features, y, multiplicity, group, weight, bias, target_logp)
        logits = F.linear(features, weight, bias)
        pred, logp = logits.argmax(1), F.log_softmax(logits, dim=1)
        point_loss = torch.where(group < 2, -logp.gather(1, y.clamp_min(0)[:, None]).squeeze(1), -logp.mean(1))

        def describe(mask):
            known = mask & (group < 2)
            n, nk = int(mask.sum()), int(known.sum())
            draws, known_draws = int(multiplicity[mask].sum()), int(multiplicity[known].sum())
            correct = (pred == y) & known
            return dict(unique_indices=n, draws=draws, known_unique_indices=nk, known_draws=known_draws,
                known_correct_unique_indices=int(correct.sum()), known_correct_draws=int(multiplicity[correct].sum()),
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
            counting='Unique source/pool indices, not feature patterns. Source-known weights are one per full-pool row; other role multiplicities reuse I.')


def peak_memory_bytes():
    value = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return value if sys.platform == 'darwin' else value * 1024


def solve(folder, data, settings, seed, target_logp, k_head):
    features, y, counts, group = [data[key] for key in ['features', 'y', 'multiplicity', 'group']]
    a = data['a_head']
    comparisons = {name: readout(features, y, counts, group, data['rows'], head['weight'], head['bias'], target_logp)
                   for name, head in [('A', a), ('K', k_head)]}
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
            print('FULL_SOURCE_HEAD_CLOSURE', json.dumps(dict(seed=seed, **history[-1])), flush=True)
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
            comparisons['L'] = readout(features, y, counts, group, data['rows'], weight, bias, target_logp)
            assert comparisons['L']['total_objective'] == final_loss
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
    for name, w, b in [('A', a['weight'], a['bias']), ('K', k_head['weight'], k_head['bias']), ('L', weight.detach(), bias.detach())]:
        if torch.isfinite(w).all() and torch.isfinite(b).all():
            changes[name] = dict(weight_changed_elements=int(torch.count_nonzero(w != a['weight'])),
                bias_changed_elements=int(torch.count_nonzero(b != a['bias'])),
                weight_delta_l2=float((w - a['weight']).norm()), bias_delta_l2=float((b - a['bias']).norm()))
    result = dict(status='terminal_iterate_recorded' if failure is None else 'failed_terminal_state_recorded', seed=seed,
        subtype='full_source_known_frozen_head', comparisons=comparisons, stop=stop, failure=failure,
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
        model_selection='Sole terminal LBFGS iterate', interpretation='L changes known-source support and weighting; same iteration cap does not mean equal compute or convergence')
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
    assert plan['role_weights'] == ROLE_WEIGHTS
    assert plan['consistency'] == dict(temperature=2., coefficient=.5, source_known_draw_denominator=100000, outside_anchor=False)
    assert plan['objective_equivalence']['status'] == 'passed_all_3_seeds_A_I_K_no_fit'
    assert plan['objective_equivalence']['fitter_sha256'] == base.SHA(Path(__file__))
    assert plan['lbfgs_step_source_sha256'] == hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location('L_full_training_features', ROOT / plan['paths']['feature_preparation'])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    k_plan = base.READ(ROOT / plan['paths']['K_plan'])
    k_summary = base.READ(ROOT / plan['paths']['K_summary'])
    assert k_plan['optimizer'] == plan['optimizer'] and k_summary['status'] == 'training_only_solves_terminal'
    assert k_summary['plan_sha256'] == base.SHA(ROOT / plan['paths']['K_plan'])
    assert k_summary['fitter_sha256'] == base.SHA(K_PATH)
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
        assert data['features'].dtype == torch.float64 and not torch.is_inference(data['features'])
        assert data['features'].shape == (len(data['rows']), 448) and torch.isfinite(data['features']).all()
        assert data['y'].dtype == data['group'].dtype == torch.int64 and data['multiplicity'].dtype == torch.float64
        assert torch.equal(data['y'] >= 0, data['group'] < 2)
        assert [int(data['multiplicity'][data['group'] == role].sum()) for role in range(4)] == [100000, 1600, 4800, 1600]
        mask = data['group'] == 0
        assert int(mask.sum()) == 100000 and torch.all(data['multiplicity'][mask] == 1)
        entry = plan['per_seed'][str(seed)]
        k_result = base.READ(ROOT / entry['K_result'])
        assert base.SHA(ROOT / entry['K_result']) == k_summary['seeds'][str(seed)]['result_sha256']
        base.verified(ROOT / entry['K_head'], k_result['terminal_head_sha256'])
        k_head = torch.load(ROOT / entry['K_head'], map_location='cpu', weights_only=True)
        with torch.no_grad():
            a_logits = F.linear(data['features'][mask], data['a_head']['weight'], data['a_head']['bias'])
            target_logp = F.log_softmax(a_logits / TEMPERATURE, dim=1).detach().clone()
        assert not target_logp.requires_grad and target_logp.dtype == torch.float64 and torch.isfinite(target_logp).all()
        np.savez_compressed(folder / 'source_targets.npz', A_logits=a_logits.numpy(), target_logp=target_logp.numpy())
        identity = dict(plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)),
            feature_preparation_sha256=base.SHA(ROOT / plan['paths']['feature_preparation']),
            I_plan_sha256=base.SHA(ROOT / plan['paths']['I_plan']), K_plan_sha256=base.SHA(ROOT / plan['paths']['K_plan']),
            K_summary_sha256=base.SHA(ROOT / plan['paths']['K_summary']),
            feature_file_sha256=base.SHA(folder / 'features.npz'), feature_receipt_sha256=base.SHA(folder / 'feature_receipt.json'),
            input_manifest_sha256=base.SHA(folder / 'input_manifest.json'),
            A_checkpoint_sha256=entry['initial_model']['checkpoint_sha256'],
            A_head_weight_float64_sha256=base.ARRAY_SHA(data['a_head']['weight'].numpy(), '<f8'),
            A_head_bias_float64_sha256=base.ARRAY_SHA(data['a_head']['bias'].numpy(), '<f8'),
            K_terminal_head_sha256=k_result['terminal_head_sha256'], source_targets_sha256=base.SHA(folder / 'source_targets.npz'))
        base.write(folder / 'fit_register.json', dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(),
            seed=seed, identity=identity, settings=plan['optimizer'], consistency=plan['consistency'],
            role_weights=ROLE_WEIGHTS, feature_receipt=data['receipt'],
            source_target_unique_rows=100000, source_target_draws=100000, targets_detached=True,
            new_head_fits_so_far=0, stopping='Training total objective and fixed LBFGS settings only; sole terminal iterate'))
        result = solve(folder, data, plan['optimizer'], seed, target_logp, k_head)
        original.verify_sources(plan)
        summary = dict(status=result['status'], seed=seed, identity=identity,
            result_path=str((folder / 'result.json').relative_to(ROOT)), result_sha256=base.SHA(folder / 'result.json'),
            fit_register_sha256=base.SHA(folder / 'fit_register.json'), feature_receipt=data['receipt'], stop=result['stop'],
            new_head_fits=1, new_parameter_fits=1, new_neural_fits=1, elapsed_seed_seconds=time.monotonic() - seed_started,
            new_feature_forward_rows=data['receipt']['new_feature_forward_rows'],
            new_feature_forward_batches=data['receipt']['new_feature_forward_batches'],
            development_forward_rows=0, calibration_fits=0)
        base.write(folder / 'summary.json', summary)
        summaries[str(seed)] = summary
        base.write(output / 'progress.json', dict(status='running' if len(summaries) < 3 else 'terminal',
            completed_seeds=list(summaries), updated_utc=base.NOW()))
        del data, target_logp, a_logits, mask, k_head
        gc.collect()
    original.verify_sources(plan)
    base.write(output / 'summary.json', dict(status='training_only_solves_terminal', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_head_fits=3, new_parameter_fits=3, new_neural_fits=3, subtype='full_source_known_frozen_head',
        new_feature_forward_rows=sum(s['new_feature_forward_rows'] for s in summaries.values()),
        new_feature_forward_batches=sum(s['new_feature_forward_batches'] for s in summaries.values()),
        process_peak_resident_memory_bytes=peak_memory_bytes(),
        development_forward_rows=0, source_reference_forward_rows=0, calibration_fits=0, gate_readouts=0,
        policy_adopted=False, final_test_opened=False, sources_unchanged=True))
    print('FULL_SOURCE_HEAD_FIT_TERMINAL', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'execution_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)

"""K: one fixed known-source consistency head solve on each immutable I cache."""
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
I_PATH = HERE.parent / '2026-10-04_frozen_feature_fit' / 'fit_frozen_head.py'
spec = importlib.util.spec_from_file_location('immutable_I_frozen_fit', I_PATH)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
base = original.base
DESIGN_SHA = 'e948d0d3d7f944927ffd3d9e613d0f0d17da5c1e904503a6c93b35514f346c8c'
TEMPERATURE, COEFFICIENT = 2., .5


def known_source_anchor(logits, target_logp, multiplicity, group):
    """KL(A || K), weighted by source-known draws only, without a .75 factor."""
    mask = group == 0
    logp = F.log_softmax(logits[mask] / TEMPERATURE, dim=1)
    point_kl = (target_logp.exp() * (target_logp - logp)).sum(1)
    return COEFFICIENT * TEMPERATURE ** 2 * (point_kl * multiplicity[mask]).sum() / 4800


def objective(features, y, multiplicity, group, weight, bias, target_logp):
    base_loss, components, logits = original.objective(features, y, multiplicity, group, weight, bias)
    anchor = known_source_anchor(logits, target_logp, multiplicity, group)
    return base_loss + anchor, base_loss, components, anchor


def readout(features, y, multiplicity, group, rows, weight, bias, target_logp):
    result = original.readout(features, y, multiplicity, group, rows, weight, bias)
    with torch.no_grad():
        total, base_loss, _, anchor = objective(features, y, multiplicity, group, weight, bias, target_logp)
    assert result['objective'] == float(base_loss)
    result.update(base_objective=float(base_loss), known_source_anchor=float(anchor), total_objective=float(total),
                  objective_semantics='objective is the unchanged I base loss; total_objective adds K known-source consistency')
    return result


def load_cache(plan, seed, i_plan, i_summary):
    entry = plan['per_seed'][str(seed)]

    def verified(key):
        rel = entry[key]
        assert rel in plan['sources_sha256']
        base.verified(ROOT / rel, plan['sources_sha256'][rel])
        return ROOT / rel

    summary = base.READ(verified('I_summary'))
    assert summary == i_summary['seeds'][str(seed)] and summary['status'] == 'terminal_iterate_recorded'
    assert summary['identity']['plan_sha256'] == base.SHA(ROOT / plan['paths']['I_plan'])
    assert summary['identity']['fitter_sha256'] == base.SHA(I_PATH)
    assert entry['initial_model'] == i_plan['per_seed'][str(seed)]['initial_model']
    receipt = base.READ(verified('feature_receipt'))
    assert receipt == summary['feature_receipt']
    assert base.SHA(verified('feature_receipt')) == summary['identity']['feature_receipt_sha256']
    assert receipt['extractor_state_unchanged'] and receipt['A_H_nonclassifier_tensors_exact']
    assert receipt['classifier_input_reconstruction_max_abs_error'] <= 1e-6
    register = base.READ(verified('I_register'))
    assert base.SHA(verified('I_register')) == summary['fit_register_sha256']
    assert register['feature_receipt'] == receipt and register['identity'] == summary['identity']
    result = base.READ(verified('I_result'))
    assert base.SHA(verified('I_result')) == summary['result_sha256']
    assert result['status'] == 'terminal_iterate_recorded' and result['finite_state']
    assert result['settings'] == plan['optimizer'] == register['settings']
    for key, digest_key in [('features', 'feature_file_sha256'), ('inputs', 'input_file_sha256'),
                            ('input_manifest', 'input_manifest_sha256')]:
        assert base.SHA(verified(key)) == receipt[digest_key]
    manifest = base.READ(verified('input_manifest'))
    assert manifest['receipt'] == register['input_receipt']
    rows = manifest['rows']
    with np.load(verified('features'), allow_pickle=False) as data:
        features, y, counts, group = [data[key].copy() for key in ['features', 'y', 'multiplicity', 'group']]
    with np.load(verified('inputs'), allow_pickle=False) as data:
        assert all(np.array_equal(data[key], value) for key, value in [('y', y), ('multiplicity', counts), ('group', group)])
        assert data['X'].dtype == np.float32 and data['X'].shape == (len(rows), 3, 30)
        assert base.ARRAY_SHA(data['X'], '<f4') == receipt['input_array_sha256']
    for value, dtype, key in [(features, '<f4', 'feature_array_sha256'), (y, '<i8', 'labels_sha256'),
                              (counts, '<i8', 'multiplicity_sha256'), (group, '<i8', 'group_sha256')]:
        assert base.ARRAY_SHA(value, dtype) == receipt[key]
    assert features.dtype == np.float32 and features.shape == (len(rows), 448) and np.isfinite(features).all()
    assert all(value.dtype == np.int64 for value in [y, counts, group])
    assert [int(counts[group == role].sum()) for role in range(4)] == [4800, 1600, 4800, 1600]
    assert np.array_equal(y >= 0, group < 2) and (counts > 0).all()
    assert all(row['split'] == 'train' and row['y'] == int(y[i]) and row['group'] == int(group[i])
               and row['multiplicity'] == int(counts[i]) for i, row in enumerate(rows))
    assert hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest() == manifest['receipt']['rows_sha256']
    checkpoint = ROOT / entry['initial_model']['checkpoint_path']
    assert entry['initial_model']['checkpoint_path'] in plan['sources_sha256']
    base.verified(checkpoint, entry['initial_model']['checkpoint_sha256'])
    initial = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert base.state_digest(initial) == receipt['extractor_state_sha256']
    assert base.SHA(checkpoint) == summary['identity']['A_checkpoint_sha256']
    i_head = torch.load(verified('I_head'), map_location='cpu', weights_only=True)
    assert base.SHA(verified('I_head')) == result['terminal_head_sha256']
    assert set(i_head) == {'weight', 'bias'} and all(t.dtype == torch.float64 and torch.isfinite(t).all() for t in i_head.values())
    a_head = {key: initial['backbone.classifier.' + key].double().clone() for key in ['weight', 'bias']}
    assert a_head['weight'].shape == i_head['weight'].shape == (20, 448)
    assert a_head['bias'].shape == i_head['bias'].shape == (20,)
    # Copies from cache become ordinary autograd-compatible tensors outside inference_mode.
    return dict(features=torch.from_numpy(features.copy()).double(), y=torch.from_numpy(y),
        multiplicity=torch.from_numpy(counts).double(), group=torch.from_numpy(group), rows=rows,
        a_head=a_head, i_head=i_head, I_result=result, receipt=receipt, I_identity=summary['identity'])


def solve(folder, data, settings, seed, target_logp):
    features, y, counts, group = [data[key] for key in ['features', 'y', 'multiplicity', 'group']]
    a, i = data['a_head'], data['i_head']
    comparisons = {name: readout(features, y, counts, group, data['rows'], head['weight'], head['bias'], target_logp)
                   for name, head in [('A', a), ('I', i)]}
    for name in ['A', 'I']:
        assert abs(comparisons[name]['base_objective'] - data['I_result']['comparisons'][name]['objective']) <= 1e-12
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
            print('ANCHORED_HEAD_CLOSURE', json.dumps(dict(seed=seed, **history[-1])), flush=True)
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
            comparisons['K'] = readout(features, y, counts, group, data['rows'], weight, bias, target_logp)
            assert comparisons['K']['total_objective'] == final_loss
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
    for name, w, b in [('A', a['weight'], a['bias']), ('I', i['weight'], i['bias']), ('K', weight.detach(), bias.detach())]:
        if torch.isfinite(w).all() and torch.isfinite(b).all():
            changes[name] = dict(weight_changed_elements=int(torch.count_nonzero(w != a['weight'])),
                bias_changed_elements=int(torch.count_nonzero(b != a['bias'])),
                weight_delta_l2=float((w - a['weight']).norm()), bias_delta_l2=float((b - a['bias']).norm()))
    result = dict(status='terminal_iterate_recorded' if failure is None else 'failed_terminal_state_recorded', seed=seed,
        subtype='frozen_head_known_source_consistency', comparisons=comparisons, stop=stop, failure=failure,
        finite_state=finite_state, head_parameters=8980, precision='float64',
        regularization='known_source_KL_only; no_parameter_L2_or_weight_decay', settings=settings,
        parameter_changes_from_A=changes, new_head_fits=1, new_parameter_fits=1, new_neural_fits=1,
        optimizer_step_calls=1, elapsed_fit_seconds=time.monotonic() - started,
        terminal_head_sha256=base.SHA(folder / 'terminal_head.pt'), optimizer_state_sha256=base.SHA(folder / 'optimizer_state.pt'),
        history_sha256=base.SHA(folder / 'history.json'), final_objective_recomputed=True,
        history_semantics='Closure evaluations include line-search trials, not only accepted iterates; history objective is base plus anchor',
        new_encoder_forwards=0, evaluations_performed_on_development=0, calibration_fits=0,
        model_selection='Sole terminal LBFGS iterate', interpretation='Fixed-budget training comparison, not proof of optimality or generalization')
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
    assert plan['optimizer'] == design['training']['settings']
    assert plan['consistency'] == dict(temperature=TEMPERATURE, coefficient=COEFFICIENT, source_known_draw_denominator=4800, outside_anchor=False)
    assert design['objective']['temperature'] == TEMPERATURE and design['objective']['coefficient'] == COEFFICIENT
    assert plan['lbfgs_step_source_sha256'] == hashlib.sha256(inspect.getsource(torch.optim.LBFGS.step).encode()).hexdigest()
    i_plan = base.READ(ROOT / plan['paths']['I_plan'])
    i_summary = base.READ(ROOT / plan['paths']['I_summary'])
    assert i_summary['status'] == 'training_only_solves_terminal'
    assert i_summary['plan_sha256'] == base.SHA(ROOT / plan['paths']['I_plan'])
    assert i_plan['optimizer'] == plan['optimizer'] and i_summary['fitter_sha256'] == base.SHA(I_PATH)
    assert plan['output_dir'] == 'runs'
    output = HERE / 'runs'
    assert not output.exists(), 'No overwrites; inspect existing run before any recovery'
    output.mkdir()
    summaries = {}
    for seed in plan['seeds']:
        data = load_cache(plan, seed, i_plan, i_summary)
        folder = output / f'seed{seed}'
        folder.mkdir()
        mask = data['group'] == 0
        with torch.no_grad():
            a_logits = F.linear(data['features'][mask], data['a_head']['weight'], data['a_head']['bias'])
            target_logp = F.log_softmax(a_logits / TEMPERATURE, dim=1).detach().clone()
        assert not target_logp.requires_grad and target_logp.dtype == torch.float64 and torch.isfinite(target_logp).all()
        np.savez_compressed(folder / 'source_targets.npz', A_logits=a_logits.numpy(), target_logp=target_logp.numpy(),
                            feature_row_indices=torch.nonzero(mask, as_tuple=True)[0].numpy(), multiplicity=data['multiplicity'][mask].long().numpy())
        identity = dict(plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)),
            I_plan_sha256=base.SHA(ROOT / plan['paths']['I_plan']), I_summary_sha256=base.SHA(ROOT / plan['paths']['I_summary']),
            feature_file_sha256=data['receipt']['feature_file_sha256'], input_file_sha256=data['receipt']['input_file_sha256'],
            A_checkpoint_sha256=data['I_identity']['A_checkpoint_sha256'],
            A_head_weight_float64_sha256=base.ARRAY_SHA(data['a_head']['weight'].numpy(), '<f8'),
            A_head_bias_float64_sha256=base.ARRAY_SHA(data['a_head']['bias'].numpy(), '<f8'),
            source_targets_sha256=base.SHA(folder / 'source_targets.npz'))
        base.write(folder / 'fit_register.json', dict(status='registered_before_optimizer_execution', registered_utc=base.NOW(),
            seed=seed, identity=identity, settings=plan['optimizer'], consistency=plan['consistency'],
            reused_feature_receipt=data['receipt'], reused_cache_paths=plan['per_seed'][str(seed)],
            source_target_unique_rows=int(mask.sum()), source_target_draws=4800, targets_detached=True,
            new_encoder_forwards=0, new_head_fits_so_far=0,
            stopping='Training total objective and fixed LBFGS settings only; no closure/seed/checkpoint selection'))
        result = solve(folder, data, plan['optimizer'], seed, target_logp)
        original.verify_sources(plan)
        summary = dict(status=result['status'], seed=seed, identity=identity,
            result_path=str((folder / 'result.json').relative_to(ROOT)), result_sha256=base.SHA(folder / 'result.json'),
            fit_register_sha256=base.SHA(folder / 'fit_register.json'), reused_feature_receipt=data['receipt'], stop=result['stop'],
            new_head_fits=1, new_parameter_fits=1, new_neural_fits=1, new_encoder_forwards=0,
            development_forward_rows=0, calibration_fits=0)
        base.write(folder / 'summary.json', summary)
        summaries[str(seed)] = summary
        base.write(output / 'progress.json', dict(status='running' if len(summaries) < 3 else 'terminal',
            completed_seeds=list(summaries), updated_utc=base.NOW()))
    original.verify_sources(plan)
    base.write(output / 'summary.json', dict(status='training_only_solves_terminal', completed_utc=base.NOW(),
        plan_sha256=base.SHA(plan_path), fitter_sha256=base.SHA(Path(__file__)), seeds=summaries,
        new_head_fits=3, new_parameter_fits=3, new_neural_fits=3, subtype='frozen_head_known_source_consistency',
        new_encoder_forwards=0, new_feature_forward_batches=0, new_feature_forward_rows=0,
        development_forward_rows=0, source_reference_forward_rows=0, calibration_fits=0, gate_readouts=0,
        policy_adopted=False, final_test_opened=False, sources_unchanged=True))
    print('ANCHORED_HEAD_FIT_TERMINAL', output / 'summary.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'execution_plan.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.backends.nnpack.flags(enabled=False):
        main(args.plan)

#!/usr/bin/env python3
"""One fixed TRAIN-only binary gate per seed, from immutable U feature caches."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEEDS = [42, 43, 44]
SETTINGS = dict(lr=1.0, max_iter=500, max_eval=1000, tolerance_grad=1e-6,
                tolerance_change=1e-10, history_size=20, line_search_fn='strong_wolfe')
L2 = .001
ROLE_NAMES = ['source_known', 'native_known', 'source_outside', 'native_outside']
READ = lambda p: json.loads(Path(p).read_text())
UTC = lambda: datetime.now(timezone.utc).isoformat()
REL = lambda p: str(Path(p).resolve().relative_to(ROOT))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def array_sha(value, dtype='<f8'):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return hashlib.sha256(np.ascontiguousarray(value, dtype=dtype).tobytes()).hexdigest()


def write(path, value):
    temp = Path(path).with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def verify_sources(plan):
    for path, expected in plan['sources_sha256'].items():
        assert sha(ROOT / path) == expected, f'Changed registered source: {path}'


def recipe_check(design):
    assert design['scope']['seeds'] == SEEDS
    assert design['gate']['L2_coefficient'] == L2 and design['gate']['gate_cut'] == .5
    assert all(design['gate']['optimizer'][key] == value for key, value in SETTINGS.items())
    assert design['training_data']['weighting']['role_total_weights'] == [.25] * 4


def weights_and_standardize(features, multiplicity, group):
    """Population moments and q use only the supplied TRAIN feature bank."""
    x = torch.as_tensor(features, dtype=torch.float64).clone()
    m = torch.as_tensor(multiplicity, dtype=torch.float64)
    g = torch.as_tensor(group, dtype=torch.int64)
    assert x.ndim == 2 and len(x) == len(m) == len(g)
    assert torch.isfinite(x).all() and torch.isfinite(m).all() and (m > 0).all()
    q = torch.zeros_like(m)
    for role in range(4):
        mask = g == role
        assert mask.any()
        q[mask] = .25 * m[mask] / m[mask].sum()
    assert abs(float(q.sum()) - 1) < 1e-12
    mu = x.T @ q
    x -= mu
    variance = x.square().T @ q
    assert torch.isfinite(variance).all() and (variance >= 0).all()
    zero = variance == 0
    std = variance.sqrt()
    std[zero] = 1
    x /= std
    domain = ((g == 1) | (g == 3)).to(torch.float64)
    assert torch.isfinite(x).all()
    return x, domain, q, mu, std, zero


def objective(weight, bias, x, domain, q):
    logits = x @ weight + bias
    bce = torch.dot(q, F.softplus(logits) - domain * logits)
    penalty = (L2 / 2) * weight.square().sum()
    return bce + penalty, bce, penalty


def loadtrain(plan, seed):
    """Load only one pinned U TRAIN cache; no encoder, checkpoint or DEV input load."""
    entry = plan['per_seed'][str(seed)]
    paths = entry['cache_paths']
    for path in paths.values():
        assert sha(ROOT / path) == plan['sources_sha256'][path]
    receipt, saved = READ(ROOT / paths['feature_receipt']), READ(ROOT / paths['summary'])
    rows = READ(ROOT / paths['manifest'])['rows']
    assert saved['status'] == 'terminal_iterate_recorded' and saved['seed'] == seed
    assert saved['feature_receipt'] == receipt
    assert saved['identity']['feature_receipt_sha256'] == sha(ROOT / paths['feature_receipt'])
    assert receipt['feature_file_sha256'] == sha(ROOT / paths['features'])
    assert receipt['input_manifest_sha256'] == sha(ROOT / paths['manifest'])
    assert receipt['extractor_state_unchanged'] is True
    assert receipt['extractor_state_sha256'] == entry['extractor_state_sha256']
    assert receipt['A_checkpoint_sha256'] == entry['original_A_checkpoint']['checkpoint_sha256']
    with np.load(ROOT / paths['features'], allow_pickle=False) as file:
        features, y, group, multiplicity = [file[key] for key in ['features', 'y', 'group', 'multiplicity']]
    assert list(features.shape) == entry['shape'] == receipt['shape'] and features.shape[1] == 448
    assert features.dtype == np.float32 and y.dtype == group.dtype == np.int64 and multiplicity.dtype == np.float64
    for value, dtype, field in [(features, '<f4', 'feature_array_sha256'), (y, '<i8', 'labels_sha256'),
            (group, '<i8', 'group_sha256'), (multiplicity, '<f8', 'multiplicity_float64_sha256')]:
        assert array_sha(value, dtype) == receipt[field]
    assert len(rows) == len(features) and len({r['id'] for r in rows}) == len(rows)
    assert np.array_equal(y >= 0, group < 2)
    assert all(r['split'] == 'train' and r['group'] == int(group[i]) and r['y'] == int(y[i])
        and r['multiplicity'] == float(multiplicity[i]) for i, r in enumerate(rows))
    for role, name in enumerate(ROLE_NAMES):
        expected = entry['roles'][str(role) + '_' + name]
        assert int((group == role).sum()) == expected['rows']
        assert abs(float(multiplicity[group == role].sum()) - expected['multiplicity_sum']) < 1e-9
    x, domain, q, mu, std, zero = weights_and_standardize(features, multiplicity, group)
    return dict(x=x, domain=domain, q=q, mu=mu, std=std, zero_std=zero,
                group=group, multiplicity=multiplicity, rows=rows, receipt=receipt)


def training_diagnostics(logits, data):
    probability = torch.sigmoid(logits).detach().numpy()
    predicted = logits.detach().numpy() >= 0
    target, q = data['domain'].numpy().astype(bool), data['q'].numpy()
    def count(indices):
        indices = np.asarray(indices, dtype=np.int64)
        p, t, w = predicted[indices], target[indices], q[indices]
        correct = p == t
        return dict(rows=len(indices), weight_sum=float(w.sum()), correct_rows=int(correct.sum()),
            unweighted_accuracy=float(correct.mean()), weighted_accuracy=float(w[correct].sum() / w.sum()),
            source_to_U_rows=int((~t & p).sum()), native_to_B_rows=int((t & ~p).sum()),
            source_to_U_weight=float(w[~t & p].sum()), native_to_B_weight=float(w[t & ~p].sum()),
            native_probability_quantiles=np.quantile(probability[indices], [0, .1, .5, .9, 1]).tolist())
    services, captures = {}, {}
    for i, row in enumerate(data['rows']):
        if row['group'] in [1, 3]:
            services.setdefault(row['service'], []).append(i)
            captures.setdefault(row['capture_id'], []).append(i)
    return dict(all=count(np.arange(len(q))),
        per_role={name:count(np.flatnonzero(data['group'] == role)) for role, name in enumerate(ROLE_NAMES)},
        native_per_service={key:count(ii) for key, ii in sorted(services.items())},
        native_per_capture={key:count(ii) for key, ii in sorted(captures.items())},
        native_rows=sum(len(ii) for ii in captures.values()), native_capture_sessions=len(captures),
        rows_and_draw_weights_are_not_independent_sessions=True,
        zero_std_dimensions=int(data['zero_std'].sum()))


def solve(plan, plan_sha, seed):
    started = time.perf_counter()
    folder = HERE / plan['output_dir'] / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    entry = plan['per_seed'][str(seed)]
    paths = entry['cache_paths']
    identity = dict(plan_sha256=plan_sha, fitter_sha256=sha(__file__),
        design_sha256=sha(ROOT / plan['paths']['design']), readiness_sha256=sha(ROOT / plan['paths']['readiness']),
        feature_file_sha256=sha(ROOT / paths['features']), feature_receipt_sha256=sha(ROOT / paths['feature_receipt']),
        input_manifest_sha256=sha(ROOT / paths['manifest']), source_summary_sha256=sha(ROOT / paths['summary']),
        A_checkpoint_sha256=entry['original_A_checkpoint']['checkpoint_sha256'],
        extractor_state_sha256=entry['extractor_state_sha256'])
    result = dict(status='registered_before_gate_optimizer', seed=seed, identity=identity,
        registered_utc=UTC(), fitted_parameters=449, gate_cut=.5, L2_coefficient=L2, optimizer=SETTINGS,
        new_encoder_forwards=0, development_forward_rows=0, calibration_fits=0, expert_fits=0)
    write(folder / 'result.json', result)
    history = []
    try:
        data = loadtrain(plan, seed)
        weight = torch.zeros(448, dtype=torch.float64, requires_grad=True)
        bias = torch.zeros((), dtype=torch.float64, requires_grad=True)
        optimizer = torch.optim.LBFGS([weight, bias], **SETTINGS)
        initial = objective(weight, bias, data['x'], data['domain'], data['q'])
        result['initial_objective'] = float(initial[0].detach())
        assert abs(result['initial_objective'] - np.log(2)) < 1e-12
        def closure():
            optimizer.zero_grad(set_to_none=True)
            total, bce, penalty = objective(weight, bias, data['x'], data['domain'], data['q'])
            assert torch.isfinite(total)
            total.backward()
            gradient = torch.cat([weight.grad.reshape(-1), bias.grad.reshape(-1)])
            assert torch.isfinite(gradient).all()
            history.append(dict(closure=len(history)+1, optimizer_iteration=int(optimizer.state[weight].get('n_iter', 0)),
                total=float(total.detach()), binary_cross_entropy=float(bce.detach()), L2=float(penalty.detach()),
                gradient_infinity_norm=float(gradient.abs().max()), elapsed_seconds=time.perf_counter()-started))
            return total
        optimizer.step(closure)  # Its return is the initial loss, not the terminal objective.
        optimizer.zero_grad(set_to_none=True)
        total, bce, penalty = objective(weight, bias, data['x'], data['domain'], data['q'])
        total.backward()
        gradient = torch.cat([weight.grad.reshape(-1), bias.grad.reshape(-1)])
        assert torch.isfinite(total) and torch.isfinite(gradient).all()
        assert all(torch.isfinite(value).all() for value in [weight, bias, data['mu'], data['std']])
        state = optimizer.state[weight]
        assert state['func_evals'] == len(history)
        direction, step = state.get('d'), state.get('t')
        previous = state.get('prev_flat_grad')
        max_step = float((direction * step).abs().max()) if direction is not None and step is not None else None
        directional = float(previous.dot(direction)) if previous is not None and direction is not None else None
        change = abs(float(total.detach()) - float(state['prev_loss'])) if 'prev_loss' in state else None
        stop = dict(optimizer_iterations=state['n_iter'], closure_evaluations=len(history),
            final_gradient_infinity_norm=float(gradient.abs().max()), final_step_infinity_norm=max_step,
            final_directional_derivative=directional, objective_change_from_previous_loss=change,
            flags=dict(iteration_cap_reached=state['n_iter'] >= SETTINGS['max_iter'],
                evaluation_cap_reached=state['func_evals'] >= SETTINGS['max_eval'],
                gradient_tolerance_met=float(gradient.abs().max()) <= SETTINGS['tolerance_grad'],
                step_tolerance_met=max_step is not None and max_step <= SETTINGS['tolerance_change'],
                objective_change_tolerance_met=change is not None and change < SETTINGS['tolerance_change'],
                directional_tolerance_met=directional is not None and directional > -SETTINGS['tolerance_change']),
            exact_stop_branch_not_claimed=True, final_gradient_evaluations_excluded_from_closure_count=1,
            convergence='Report numeric tolerance/cap evidence; no global-convergence claim')
        gate = dict(weight=weight.detach().clone(), bias=bias.detach().clone(), mu=data['mu'], std=data['std'],
            threshold=.5, seed=seed, feature_extractor_state_sha256=identity['extractor_state_sha256'],
            A_checkpoint_sha256=identity['A_checkpoint_sha256'], identity=identity)
        torch.save(gate, folder / 'gate.pt')
        logits = data['x'] @ weight.detach() + bias.detach()
        result.update(status='terminal_gate_recorded', completed_utc=UTC(), finite_state=True,
            model_selection='Sole terminal LBFGS iterate', new_gate_fits=1, gate_path=REL(folder/'gate.pt'),
            gate_sha256=sha(folder/'gate.pt'), gate_tensor_sha256={k:array_sha(gate[k]) for k in ['weight','bias','mu','std']},
            terminal_objective=dict(total=float(total.detach()), binary_cross_entropy=float(bce.detach()), L2=float(penalty.detach())),
            training_diagnostics=training_diagnostics(logits, data), stop=stop, history=history,
            sources_unchanged_at_end=True, elapsed_seconds=time.perf_counter()-started)
        verify_sources(plan)
        write(folder/'result.json', result)
        return {key:result[key] for key in ['status','seed','identity','gate_path','gate_sha256','gate_tensor_sha256',
            'terminal_objective','stop','finite_state','new_gate_fits','elapsed_seconds']} | dict(
                result_path=REL(folder/'result.json'), result_sha256=sha(folder/'result.json'))
    except Exception as exc:
        result.update(status='failed_no_retry', failed_utc=UTC(), failure=f'{type(exc).__name__}: {exc}',
            history=history, elapsed_seconds=time.perf_counter()-started)
        write(folder/'result.json', result)
        raise


def prepare_plan():
    design_path = HERE / ('design.json' if (HERE/'design.json').exists() else 'design.draft.json')
    design = READ(design_path); recipe_check(design)
    readiness = HERE / 'readiness.json'
    paths = dict(design=REL(design_path), fitter=REL(__file__), readiness=REL(readiness))
    files = {design_path, Path(__file__)}
    pending = []
    if readiness.exists():
        assert READ(readiness)['training_ready'] is True
        files.add(readiness)
    else: pending.append('readiness.json with training_ready=true and final hash')
    if design_path.name != 'design.json': pending.append('registered design.json and final hash')
    entries = design['training_data']['per_seed']
    for entry in entries.values(): files.update(ROOT / path for path in entry['cache_paths'].values())
    plan = dict(status='draft_before_training', created_utc=UTC(), paths=paths, seeds=SEEDS,
        output_dir='runs', per_seed=entries, optimizer=SETTINGS, L2_coefficient=L2, gate_cut=.5,
        role_total_weights=[.25]*4, source_arrays_are_TRAIN_only=True, pending=pending,
        sources_sha256={REL(path):sha(path) for path in sorted(files)})
    write(HERE/'training_plan.draft.json', plan)
    print(json.dumps(dict(path=REL(HERE/'training_plan.draft.json'), sha256=sha(HERE/'training_plan.draft.json'), pending=pending)))


def self_check():
    # A single no-fit check against explicitly repeated balanced-role draws.
    features = torch.tensor([[1.,2.,7.],[2.,4.,7.],[3.,1.,7.],[4.,5.,7.],
                             [-1.,2.,7.],[-2.,3.,7.],[-3.,4.,7.],[-4.,5.,7.]], dtype=torch.float64)
    multiplicity = torch.tensor([1.,3.,4.,4.,9.,3.,2.,6.], dtype=torch.float64)
    group = torch.tensor([0,0,1,1,2,2,3,3])
    x, domain, q, mu, std, zero = weights_and_standardize(features, multiplicity, group)
    # Unequal original role totals4/8/12/8, expanded to24 draws per role.
    repetitions = multiplicity.long() * torch.tensor([6,6,3,3,2,2,3,3])
    expanded = torch.repeat_interleave(features, repetitions, dim=0)
    expanded_domain = torch.repeat_interleave(((group==1)|(group==3)).double(), repetitions)
    expected_mu = expanded.mean(0)
    expected_std = expanded.std(0, correction=0); expected_std[expected_std==0] = 1
    assert torch.allclose(mu, expected_mu, atol=1e-14, rtol=0)
    assert torch.allclose(std, expected_std, atol=1e-14, rtol=0) and zero.tolist()==[False,False,True]
    weight = torch.tensor([.2,-.3,.1], dtype=torch.float64, requires_grad=True)
    bias = torch.tensor(.15, dtype=torch.float64, requires_grad=True)
    a = objective(weight,bias,x,domain,q)[0]
    z=(expanded-expected_mu)/expected_std@weight+bias
    b=F.binary_cross_entropy_with_logits(z,expanded_domain)+(L2/2)*weight.square().sum()
    ga=torch.autograd.grad(a,(weight,bias));gb=torch.autograd.grad(b,(weight,bias))
    assert abs(float(a.detach()-b.detach()))<1e-14
    assert all(torch.allclose(v,w,atol=1e-14,rtol=0) for v,w in zip(ga,gb))
    print(json.dumps(dict(status='synthetic_weighted_objective_and_population_normalization_passed',
        new_fits=0, new_encoder_forwards=0, objective_abs_error=float(abs(a.detach()-b.detach())))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-plan',action='store_true');parser.add_argument('--self-check',action='store_true')
    parser.add_argument('--plan',type=Path);parser.add_argument('--plan-sha');parser.add_argument('--all-seeds',action='store_true')
    args=parser.parse_args()
    if args.self_check: self_check(); return
    if args.prepare_plan: prepare_plan(); return
    assert args.plan and args.plan_sha and args.all_seeds
    assert sha(args.plan)==args.plan_sha
    plan=READ(args.plan)
    assert plan['status']=='registered_before_training' and plan['registered_utc'] and not plan['pending']
    assert plan['seeds']==SEEDS and plan['optimizer']==SETTINGS and plan['L2_coefficient']==L2
    assert plan['gate_cut']==.5 and plan['role_total_weights']==[.25]*4
    assert (ROOT/plan['paths']['fitter']).resolve()==Path(__file__).resolve()
    verify_sources(plan)
    design=READ(ROOT/plan['paths']['design']);recipe_check(design)
    assert Path(plan['paths']['design']).name=='design.json' and design['status'].startswith('registered_')
    readiness=READ(ROOT/plan['paths']['readiness'])
    assert readiness['status']=='TRAIN_cache_and_observed_development_readiness_complete' and readiness['training_ready'] is True
    for path, digest in readiness['selected_training_sources_sha256'].items():
        assert sha(ROOT/path)==digest
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    output=HERE/plan['output_dir'];output.mkdir(exist_ok=False)
    summary=dict(status='TRAIN_gate_fits_running',started_utc=UTC(),plan_sha256=args.plan_sha,
        fitter_sha256=sha(__file__),seeds={},new_gate_fits=0,new_encoder_forwards=0,development_forward_rows=0,calibration_fits=0)
    write(output/'summary.json',summary)
    try:
        for seed in SEEDS:
            result=solve(plan,args.plan_sha,seed);summary['seeds'][str(seed)]=result;summary['new_gate_fits']+=1
            write(output/'summary.json',summary)
            print(json.dumps(dict(seed=seed,status=result['status'],terminal_objective=result['terminal_objective'],stop=result['stop'])),flush=True)
        verify_sources(plan)
        summary.update(status='all_three_TRAIN_gates_terminal',completed_utc=UTC(),sources_unchanged_at_end=True)
        write(output/'summary.json',summary)
    except Exception as exc:
        summary.update(status='failed_no_retry',failure=f'{type(exc).__name__}: {exc}',failed_utc=UTC())
        write(output/'summary.json',summary)
        raise


if __name__=='__main__': main()

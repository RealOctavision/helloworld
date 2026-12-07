"""Registered, serial CPU cost of the fixed B/U selector on the 21 AC inputs.

This file is prepared before registration. Running it performs real forwards;
importing it does not import the evaluator or construct/load a model.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import math
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIXED_COST = dict(cohort='AC_profile', seeds=[42, 43, 44],
    methods=['B', 'U', 'selector'], warmup_passes=3, timed_passes=10, batch=1,
    method_order='cyclic_rotate_by_pass', logits_atol=1e-5, gate_logit_atol=1e-8)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def stats(values, np):
    values = np.asarray(values, dtype=np.float64)
    return dict(n=len(values), mean_ms=float(values.mean()) if len(values) else None,
        p50_ms=float(np.percentile(values, 50)) if len(values) else None,
        p95_ms=float(np.percentile(values, 95)) if len(values) else None,
        summed_latency_ms=float(values.sum()))


def load_reference(record, ids, labels, raw_sha, source_sha, np):
    path = ROOT / record['path']
    assert sha256(path) == record['sha256'], str(path)
    with np.load(path, allow_pickle=False) as saved:
        result = {key: saved[key].copy() for key in saved.files}
    assert result['id'].tolist() == ids
    assert np.array_equal(result['y'], labels)
    assert str(result['source_inputs_sha256'].item()) == source_sha
    assert str(result['raw500_array_sha256'].item()) == raw_sha
    return result


def main(plan_path, readout_path, output_dir):
    wall_started = time.perf_counter()
    plan_path, readout_path, output_dir = [Path(p).resolve() for p in
        (plan_path, readout_path, output_dir)]
    assert not (output_dir / 'benchmark.json').exists(), 'Do not overwrite a benchmark receipt'
    assert not (output_dir / 'timings.npz').exists(), 'Do not overwrite timing evidence'
    plan, readout = read(plan_path), read(readout_path)
    assert all(plan['cost'].get(key) == value for key, value in FIXED_COST.items())
    assert readout['status'].endswith('_complete'), readout['status']
    assert readout['evaluation_plan_sha256'] == sha256(plan_path)
    sources = plan['sources_sha256']
    assert sources[relative(__file__)] == sha256(__file__)
    evaluator_path = ROOT / plan['paths']['evaluator']
    assert sources[relative(evaluator_path)] == sha256(evaluator_path)
    # Source pinning precedes importing evaluator code or loading any model.
    for path, digest in sources.items():
        assert sha256(ROOT / path) == digest, path
    spec = importlib.util.spec_from_file_location('AD_registered_evaluator', evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    evaluator.verify_plan(plan)

    import numpy as np
    import torch
    import torch.nn.functional as functional

    evaluator.configure_runtime()
    assert torch.get_num_threads() == torch.get_num_interop_threads() == 1
    assert torch.are_deterministic_algorithms_enabled()
    loaded = evaluator.load_inputs(plan)['AC_profile']
    raw = loaded['raw']
    cohort = plan['cohorts']['AC_profile']
    ids, labels = cohort['ids'], np.asarray(cohort['labels'], dtype=np.int64)
    assert raw.dtype == np.int32 and raw.shape == (21, 3, 30)
    assert len(ids) == len(set(ids)) == len(labels) == 21
    ac_readout_path = ROOT / plan['paths']['AC_readout']
    assert sha256(ac_readout_path) == sources[relative(ac_readout_path)]
    ac_readout = read(ac_readout_path)
    references, pinned_outputs = {}, {}
    for seed in FIXED_COST['seeds']:
        records = {}
        for arm in ['A_features', 'B']:
            matches = [item for item in readout['inference']
                if item['seed'] == seed and item['cohort'] == 'AC_profile' and item['arm'] == arm]
            assert len(matches) == 1, (seed, arm)
            records[arm] = matches[0]
        matches = [item for item in ac_readout['inference'] if item['seed'] == seed and item['arm'] == 'U']
        assert len(matches) == 1
        records['U'] = matches[0]
        source_sha, raw_sha = records['U']['source_inputs_sha256'], records['U']['raw500_array_sha256']
        assert source_sha == cohort['input_sha256'] and raw_sha == cohort['raw500_array_sha256']
        data = {arm: load_reference(record, ids, labels, raw_sha, source_sha, np)
            for arm, record in records.items()}
        assert all(data[arm]['logits'].shape == (21, 20) and data[arm]['logits'].dtype == np.float32
            for arm in ['B', 'U'])
        features = data['A_features']
        assert features['features'].shape == (21, 448) and features['features'].dtype == np.float32
        assert features['gate_logit'].shape == features['route_U'].shape == (21,)
        assert features['gate_logit'].dtype == np.float64 and features['route_U'].dtype == np.bool_
        assert str(features['gate_sha256'].item()) == sha256(ROOT / plan['per_seed'][str(seed)]['gate'])
        assert np.array_equal(features['route_U'], features['gate_logit'] >= 0)
        rows = readout['seeds'][str(seed)]['cohorts']['AC_profile']['rows']
        assert [row['id'] for row in rows] == ids
        assert [row['y'] for row in rows] == labels.tolist()
        for index, row in enumerate(rows):
            assert row['route'] == ('U' if features['route_U'][index] else 'B')
            assert abs(row['gate_logit'] - float(features['gate_logit'][index])) <= FIXED_COST['gate_logit_atol']
        references[seed] = dict(data=data, rows=rows)
        pinned_outputs.update({record['path']: record['sha256'] for record in records.values()})

    receipt = dict(status='registered_benchmark_started', started_utc=datetime.now(timezone.utc).isoformat(),
        evaluation_plan_path=relative(plan_path), evaluation_plan_sha256=sha256(plan_path),
        readout_path=relative(readout_path), readout_sha256=sha256(readout_path),
        benchmark_sha256=sha256(__file__), cost_plan=plan['cost'], reference_outputs_sha256=pinned_outputs,
        runtime=dict(device='cpu', expert_dtype='float32', gate_dtype='float64', threads=1,
            interop_threads=1, deterministic=True, nnpack=False, batch=1),
        input_ids=ids, unique_input_sessions=21, repeated_timings_not_independent_sessions=True,
        latency_scope='Already raw500 row -> clip/copy -> tensor -> expert(s), selector gate when applicable -> entropy -> final prediction. No second crop.',
        timing_excludes='Model loading, source/cache checks, output parity checks, warmup, receipt serialization.',
        schedule='For each seed, warmup then timed full passes in input order; rotate B,U,selector by pass ordinal and interleave those methods for every input.',
        encoder_accounting_scope='Benchmark only, separate from the completed readout; each A feature extraction and full B forward counts once.',
        readout_encoder_passes_not_recounted=True, extra_parity_forwards=0,
        new_fits=0, new_captures=0, new_calibrations=0, policy_adopted=False,
        seeds={}, failure=None)
    output_dir.mkdir(parents=True, exist_ok=True)
    write(output_dir / 'benchmark.json', receipt)  # Pins completed readout and cache hashes before forwards.
    timings = []
    counters = {}

    def predict(raw_row, method, runtime, count):
        # All work in this function belongs to the measured request path.
        x = torch.from_numpy(evaluator.r.runner.clip(raw_row))
        route, gate_logit = method, None
        if method == 'B':
            count['B_encoder'] += 1
            logits = runtime['B'](x)
        else:
            count['A_encoder'] += 1
            feature = runtime['A'](x)
            assert feature.shape == (1, 448)
            if method == 'selector':
                gate = runtime['gate']
                standardized = (feature.double() - gate['mu']) / gate['std']
                gate_logit = float((standardized @ gate['weight'].reshape(448, 1) + gate['bias']).item())
                assert math.isfinite(gate_logit)
                route = 'U' if gate_logit >= 0.0 else 'B'
                count['gate'] += 1
            if route == 'B':
                count['B_encoder'] += 1
                logits = runtime['B'](x)
            else:
                head = runtime['U_head']
                logits = functional.linear(feature, head['weight'], head['bias'])
                count['U_head'] += 1
        probabilities = (logits / runtime['policy']['temperature']).softmax(1).double()
        entropy = (1 + (probabilities * probabilities.clamp_min(torch.finfo(torch.float64).tiny).log()).sum(1)
            / math.log(20)).clamp(0, 1)
        argmax = int(logits.argmax(1).item())
        score = float(entropy.item())
        prediction = argmax if score >= runtime['policy']['accept_threshold'] else -1
        count['requests'] += 1
        count['route_' + route] += 1
        return logits, route, gate_logit, argmax, score, prediction

    try:
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            for seed in FIXED_COST['seeds']:
                runtime = evaluator.load_runtime(plan, seed)
                assert runtime['identity'] == readout['seeds'][str(seed)]['model_identity']
                assert str(references[seed]['data']['A_features']['A_state_sha256'].item()) == runtime['identity']['A']
                assert len(runtime['classes']) == 20
                for name in ['A', 'B']:
                    model = runtime[name]
                    assert not model.training and all(not module.training for module in model.modules())
                    assert all(value.device.type == 'cpu' and (not value.is_floating_point() or value.dtype == torch.float32)
                        for value in model.state_dict().values())
                assert all(runtime['U_head'][key].dtype == torch.float32 and runtime['U_head'][key].device.type == 'cpu'
                    for key in ['weight', 'bias'])
                gate = runtime['gate']
                assert gate['threshold'] == 0.5
                assert all(gate[key].dtype == torch.float64 and gate[key].device.type == 'cpu'
                    for key in ['weight', 'bias', 'mu', 'std'])
                assert torch.isfinite(gate['std']).all() and (gate['std'] > 0).all()
                original_classifier = runtime['A'].backbone.classifier
                runtime['A'].backbone.classifier = torch.nn.Identity().eval()
                reference = references[seed]
                seed_counts = {phase: {method: dict(A_encoder=0, B_encoder=0, gate=0, U_head=0,
                    requests=0, route_B=0, route_U=0) for method in FIXED_COST['methods']}
                    for phase in ['warmup', 'timed']}
                counters[str(seed)] = seed_counts
                parity = dict(checked_requests=0, max_abs_logits_delta=0.0, max_abs_gate_logit_delta=0.0,
                    argmax_mismatches=0, prediction_mismatches=0, route_mismatches=0)
                seed_result = dict(identity=runtime['identity'], counts=seed_counts, parity=parity, phase_wall_seconds={})
                receipt['seeds'][str(seed)] = seed_result
                try:
                    for phase, passes in [('warmup', 3), ('timed', 10)]:
                        phase_started = time.perf_counter()
                        for pass_index in range(passes):
                            offset = pass_index % 3
                            methods = FIXED_COST['methods'][offset:] + FIXED_COST['methods'][:offset]
                            for index in range(21):
                                for method in methods:
                                    started = time.perf_counter_ns()
                                    result = predict(raw[index:index + 1], method, runtime, seed_counts[phase][method])
                                    elapsed_ns = time.perf_counter_ns() - started
                                    logits, route, gate_logit, argmax, score, prediction = result
                                    expected_arm = route if method == 'selector' else method
                                    expected_logits = reference['data'][expected_arm]['logits'][index:index + 1]
                                    delta = float(np.max(np.abs(logits.numpy().astype(np.float64) - expected_logits.astype(np.float64))))
                                    expected = reference['rows'][index]['models']['AD' if method == 'selector' else method]
                                    parity['checked_requests'] += 1
                                    parity['max_abs_logits_delta'] = max(parity['max_abs_logits_delta'], delta)
                                    parity['argmax_mismatches'] += int(argmax != expected['argmax_index'])
                                    parity['prediction_mismatches'] += int(prediction != expected['prediction_index'])
                                    if method == 'selector':
                                        gate_delta = abs(gate_logit - float(reference['data']['A_features']['gate_logit'][index]))
                                        parity['max_abs_gate_logit_delta'] = max(parity['max_abs_gate_logit_delta'], gate_delta)
                                        parity['route_mismatches'] += int(route != reference['rows'][index]['route'])
                                    if phase == 'timed':
                                        timings.append((seed, pass_index, index, method, route, elapsed_ns, argmax, prediction, score,
                                            gate_logit if gate_logit is not None else float('nan'), delta))
                                    assert math.isfinite(delta) and delta <= FIXED_COST['logits_atol'], (seed, phase, index, method, delta)
                                    assert not any(parity[key] for key in ['argmax_mismatches', 'prediction_mismatches', 'route_mismatches']), parity
                                    assert parity['max_abs_gate_logit_delta'] <= FIXED_COST['gate_logit_atol'], parity
                        seed_result['phase_wall_seconds'][phase] = time.perf_counter() - phase_started
                finally:
                    runtime['A'].backbone.classifier = original_classifier
                selected = [item for item in timings if item[0] == seed]
                seed_result['timed_latency'] = {method: stats([item[5] / 1e6 for item in selected if item[3] == method], np)
                    for method in FIXED_COST['methods']}
                seed_result['selector_conditional_latency'] = {route: dict(
                    unique_inputs=sum(row['route'] == route for row in reference['rows']),
                    **stats([item[5] / 1e6 for item in selected if item[3] == 'selector' and item[4] == route], np))
                    for route in ['B', 'U']}
                del runtime
        assert len(timings) == 3 * 21 * 10 * 3
        assert all(counts[phase][method]['requests'] == 21 * passes
            for counts in counters.values() for phase, passes in [('warmup', 3), ('timed', 10)]
            for method in FIXED_COST['methods'])
        receipt['status'] = 'domain_selector_benchmark_complete'
    except BaseException as error:
        receipt['status'] = 'domain_selector_benchmark_failed_no_automatic_retry'
        receipt['failure'] = dict(type=type(error).__name__, message=str(error))
        raise
    finally:
        columns = ['seed', 'pass_index', 'input_index', 'method', 'route', 'elapsed_ns', 'argmax', 'prediction', 'entropy', 'gate_logit', 'max_abs_logits_delta']
        dtypes = [np.int64, np.int64, np.int64, 'U8', 'U1', np.int64, np.int64, np.int64, np.float64, np.float64, np.float64]
        arrays = {name: np.asarray([item[index] for item in timings], dtype=dtype)
            for index, (name, dtype) in enumerate(zip(columns, dtypes))}
        arrays['input_ids'] = np.asarray(ids)
        np.savez_compressed(output_dir / 'timings.npz', **arrays)
        receipt['timings_sha256'] = sha256(output_dir / 'timings.npz')
        receipt['timed_requests'] = len(timings)
        receipt['counts_total'] = {phase: {key: sum(method[key] for seed in counters.values() for method in seed[phase].values())
            for key in ['A_encoder', 'B_encoder', 'gate', 'U_head', 'requests', 'route_B', 'route_U']}
            for phase in ['warmup', 'timed']}
        receipt['actual_encoder_passes'] = {phase: counts['A_encoder'] + counts['B_encoder']
            for phase, counts in receipt['counts_total'].items()}
        receipt['actual_encoder_passes']['total'] = sum(receipt['actual_encoder_passes'].values())
        receipt['timed_latency'] = {method: stats([item[5] / 1e6 for item in timings if item[3] == method], np)
            for method in FIXED_COST['methods']}
        receipt['selector_conditional_latency'] = {route: stats([item[5] / 1e6 for item in timings
            if item[3] == 'selector' and item[4] == route], np) for route in ['B', 'U']}
        receipt['total_wall_seconds_including_setup_warmup_and_checks'] = time.perf_counter() - wall_started
        receipt['completed_utc'] = datetime.now(timezone.utc).isoformat()
        write(output_dir / 'benchmark.json', receipt)
    print(json.dumps(dict(status=receipt['status'], timed_requests=receipt['timed_requests'], output_dir=str(output_dir))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=HERE / 'evaluation_plan.json')
    parser.add_argument('--readout', type=Path, default=HERE / 'readout.json')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'runs/cost')
    args = parser.parse_args()
    main(args.plan, args.readout, args.output_dir)

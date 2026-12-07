"""P: one February-only scalar calibration per fixed L, then cached-logit readouts."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import inspect
import json
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
L_EVALUATOR = HERE.parent / '2026-10-04_full_source_head' / 'evaluate_full_source_head.py'
spec = importlib.util.spec_from_file_location('P_immutable_L_evaluation_helpers', L_EVALUATOR)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
r, calibration, prior, head = previous.r, previous.calibration, previous.prior, previous.head
READ, SHA, write = r.READ, r.sha256, previous.write
NOW = lambda: datetime.now(timezone.utc).isoformat()
COHORTS = ['202505', 'QUIC22_Week47', 'fresh_native', 'O_cloud']


def verify_sources(plan):
    for relative, digest in plan['sources_sha256'].items():
        assert SHA(ROOT / relative) == digest, relative


def summarize(rows, cohort):
    controls = ['A_original', 'B_source_continuation'] if cohort == 'O_cloud' else ['B']
    arms = controls + ['L', 'P']
    groups = dict(all=rows, known=[row for row in rows if row['y'] >= 0],
                  outside=[row for row in rows if row['y'] < 0])
    for field in ['service', 'mode']:
        for value in sorted({row[field] for row in rows if field in row}):
            groups[field + '=' + value] = [row for row in rows if row.get(field) == value]
    result = {}
    for name, selected in groups.items():
        counts = {arm: prior.count(selected, arm) for arm in arms}
        result[name] = dict(counts=counts, paired_L_to_P=prior.paired(selected, 'L', 'P'),
            delta_L_to_P={key: counts['P'][key] - counts['L'][key] for key in counts['P']},
            outside_accept_delta_vs_controls={arm: counts['P']['unknown_accepts'] - counts[arm]['unknown_accepts'] for arm in controls},
            outside_accept_delta_vs_L=counts['P']['unknown_accepts'] - counts['L']['unknown_accepts'])
    return dict(rows=rows, summaries=result)


def diagnostics(cohorts):
    source = {}
    for name in ['202505', 'QUIC22_Week47']:
        counts = cohorts[name]['summaries']['all']['counts']
        source[name] = dict(correct_accept_delta_vs_B=counts['P']['correct_accepts'] - counts['B']['correct_accepts'],
            unknown_accept_delta_vs_B=counts['P']['unknown_accepts'] - counts['B']['unknown_accepts'])
        source[name]['checks'] = dict(correct_accept_loss_at_most_two=source[name]['correct_accept_delta_vs_B'] >= -2,
            unknown_no_increase=source[name]['unknown_accept_delta_vs_B'] <= 0)
    native = {}
    for name in ['fresh_native', 'O_cloud']:
        counts = cohorts[name]['summaries']['all']['counts']
        native[name] = dict(correct_accept_delta_vs_L=counts['P']['correct_accepts'] - counts['L']['correct_accepts'],
            raw_correct_delta_vs_L=counts['P']['argmax_correct'] - counts['L']['argmax_correct'],
            unknown_accept_delta_vs_L=counts['P']['unknown_accepts'] - counts['L']['unknown_accepts'])
        native[name]['checks'] = dict(correct_accept_loss_at_most_one=native[name]['correct_accept_delta_vs_L'] >= -1,
            raw_argmax_unchanged=native[name]['raw_correct_delta_vs_L'] == 0,
            unknown_no_increase=native[name]['unknown_accept_delta_vs_L'] <= 0)
    checks_pass = all(all(value['checks'].values()) for value in list(source.values()) + list(native.values()))
    return dict(source_vs_fixed_B=source, native_vs_L=native, all_declared_count_checks_pass=checks_pass,
        interpretation='Predeclared development count diagnostics only; no deployment-quality or full-O-cohort pass is defined')


def score_cached(plan, seed, entry, local, cloud, classes, fitted):
    old = entry['old_operating_point']
    outputs, parity = {}, []
    for name in COHORTS:
        cache = entry['evaluation_cohorts'][name]
        rows = copy.deepcopy(cloud['seeds'][str(seed)]['rows'] if name == 'O_cloud'
                             else local['seeds'][str(seed)]['cohorts'][name]['rows'])
        assert [row['id'] for row in rows] == cache['input_ids']
        assert [row['y'] for row in rows] == cache['labels']
        with np.load(ROOT / cache['logits_path'], allow_pickle=False) as data:
            assert np.array_equal(data['id'], cache['input_ids']) and np.array_equal(data['y'], cache['labels'])
            assert str(data['source_inputs_sha256']) == cache['source_inputs_sha256']
            assert str(data['raw500_array_sha256']) == cache['raw500_array_sha256']
            if 'selected_indices' in cache:
                assert np.array_equal(data['selected_indices'], cache['selected_indices'])
            logits = torch.from_numpy(data['logits'].copy())
        assert logits.dtype == torch.float32 and logits.shape == (len(rows), 20) and torch.isfinite(logits).all()
        # Reproduce the old policy from the exact stored logits before adding P.
        replay = copy.deepcopy(rows)
        calibration.score_rows(replay, 'L_replay', logits, old['temperature'], old['accept_threshold'], classes)
        errors = []
        for row, check in zip(rows, replay):
            original, verified = row['models']['L'], check['models']['L_replay']
            assert all(original[field] == verified[field] for field in ['argmax_index', 'accepted', 'prediction_index'])
            errors.append(abs(original['entropy_score'] - verified['entropy_score']))
        assert max(errors) <= plan['old_score_atol']
        calibration.score_rows(rows, 'P', logits, fitted['temperature'], fitted['accept_threshold'], classes)
        assert all(row['models']['P']['argmax_index'] == row['models']['L']['argmax_index'] for row in rows)
        outputs[name] = summarize(rows, name)
        parity.append(dict(cohort=name, n=len(rows), logits_sha256=SHA(ROOT / cache['logits_path']),
            ID_label_order_exact=True, old_argmax_acceptance_prediction_exact=True,
            old_score_max_abs_error=max(errors), P_argmax_unchanged=True, new_model_forwards=0))
    return outputs, parity


def main(design_path):
    started = time.monotonic()
    design_path = design_path.resolve()
    plan = READ(design_path)
    assert plan['status'] == 'registered_before_P_model_or_temperature_fitting'
    assert plan['seeds'] == [42, 43, 44] and plan['primary_seed'] == 42
    assert (ROOT / plan['paths']['executor']).resolve() == Path(__file__).resolve()
    verify_sources(plan)
    assert plan['recipe']['temperature_function_sha256'] == hashlib.sha256(inspect.getsource(r.g.temperature_fit).encode()).hexdigest()
    assert plan['recipe']['score_function_sha256'] == hashlib.sha256(inspect.getsource(prior.ranking_scores).encode()).hexdigest()
    assert plan['recipe']['gate_quantile'] == .1 and plan['recipe']['quantile_method'] == 'lower'
    assert plan['recipe']['acceptance_operator'] == '>=' and plan['runtime']['fit_batch'] == 64
    protocol = READ(ROOT / plan['paths']['protocol'])
    local, cloud = READ(ROOT / plan['paths']['L_readout']), READ(ROOT / plan['paths']['O_readout'])
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    head.expanded.teacher_lab.legacy.CLASSES = classes
    assert len(classes) == 20 and head.expanded.teacher_lab.legacy.CLASSES == r.runner.legacy.CLASSES
    assert cloud['class_order'] == classes and cloud['admitted_sessions'] == plan['O_admission']['admitted_sessions']
    assert not local['aggregate_decision']['diagnostic_success'] and cloud['prior_L_guard_failure_preserved']
    with np.load(ROOT / plan['paths']['February_validation'], allow_pickle=False) as data:
        raw, labels, ids, dates = [data[key].copy() for key in ['X', 'y', 'id', 'date']]
    assert raw.dtype == np.int32 and raw.shape == (4000, 3, 30)
    assert len(np.unique(ids)) == 4000 and np.array_equal(np.bincount(labels, minlength=20), [200] * 20)
    assert np.char.startswith(dates, '202502').all()
    assert ids.tolist() == plan['calibration_population']['input_ids'] and labels.tolist() == plan['calibration_population']['labels']
    cropped = r.cropped(raw, 500)
    assert hashlib.sha256(np.ascontiguousarray(cropped, dtype='<i4').tobytes()).hexdigest() == plan['calibration_population']['raw500_sha256']
    x = torch.from_numpy(r.runner.clip(cropped))
    output = HERE / 'runs'
    assert not output.exists(), 'Existing P run requires inspection; no overwrite/repeat'
    output.mkdir()
    fits, inference = {}, []
    # All three February-only calibrations are completed and frozen before any
    # source/native/cloud stored logits receive the new operating point.
    for seed in plan['seeds']:
        key, entry = str(seed), plan['per_seed'][str(seed)]
        info = protocol['seeds'][key]['models']['original']
        assert info == entry['initial_model'] and entry['old_operating_point'] == protocol['seeds'][key]['calibration']
        initial = torch.load(ROOT / info['checkpoint_path'], map_location='cpu', weights_only=True)
        terminal = torch.load(ROOT / entry['L_terminal_head'], map_location='cpu', weights_only=True)
        assert set(terminal) == {'weight', 'bias'}
        assembled = {name: value.clone() for name, value in initial.items()}
        rounding = {}
        for short, shape in [('weight', (20, 448)), ('bias', (20,))]:
            value = terminal[short]
            assert value.dtype == torch.float64 and tuple(value.shape) == shape and torch.isfinite(value).all()
            rounded = value.float()
            error = rounded.double() - value
            rounding[short] = dict(max_abs_error=float(error.abs().max()), l2_error=float(error.norm()),
                changed_elements=int(torch.count_nonzero(error)), elements=value.numel())
            assembled['backbone.classifier.' + short] = rounded
        assert rounding == local['seeds'][key]['head_rounding_float64_to_float32']
        assert head.state_digest(assembled) == entry['L_state_sha256'] == local['seeds'][key]['assembled_terminal_state_sha256']
        model = head.expanded.teacher_lab.make_model(entry['config'])
        model.load_state_dict(assembled, strict=True)
        model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules()) and all(p.dtype == torch.float32 for p in model.parameters())
        before = head.state_digest(model.state_dict())
        began = time.monotonic()
        logits = torch.cat([model(x[start:start + 64]) for start in range(0, 4000, 64)])
        assert logits.shape == (4000, 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
        assert head.state_digest(model.state_dict()) == before == entry['L_state_sha256']
        path = output / f'seed{seed}_L_February_logits.npz'
        np.savez_compressed(path, id=ids, y=labels, logits=logits.numpy(), raw500_array_sha256=np.asarray(plan['calibration_population']['raw500_sha256']))
        temperature, fit = r.g.temperature_fit(logits, labels)
        score = np.asarray(prior.ranking_scores(logits, temperature)['entropy'])
        gate = float(np.quantile(score, .1, method='lower'))
        accepted = int((score >= gate).sum())
        assert 3601 <= accepted <= 4000  # lower quantile + inclusive acceptance; ties may retain more.
        assert np.isfinite(temperature) and .05 <= temperature <= 20 and np.isfinite(gate)
        assert fit['after_nll'] <= fit['before_nll'] + 1e-9
        fits[key] = dict(temperature=temperature, accept_threshold=gate, target_known_retention=.9,
            score='one_minus_normalized_entropy', gate_quantile=.1, quantile_method='lower', acceptance_operator='>=',
            fit=fit, calibration_rows=4000, calibration_known_accepted=accepted,
            calibration_known_retention=accepted / 4000, ties_at_gate=int((score == gate).sum()),
            calibration_argmax_correct=int((logits.argmax(1).numpy() == labels).sum()),
            calibration_logits_path=str(path.relative_to(ROOT)), calibration_logits_sha256=SHA(path),
            calibration_data_sha256=plan['sources_sha256'][plan['paths']['February_validation']],
            L_terminal_head_sha256=SHA(ROOT / entry['L_terminal_head']), L_state_sha256=before,
            all_model_weights_and_buffers_unchanged=True, scalar_temperature_fits=1,
            neural_forward_rows=4000, neural_forward_batches=63, seconds=time.monotonic() - began)
        inference.append(dict(seed=seed, cohort='February_calibration_only', rows=4000, batch=64, batches=63,
            logits_path=str(path.relative_to(ROOT)), sha256=SHA(path)))
        write(output / 'progress.json', dict(status='calibrating', completed_seeds=list(fits),
            development_logits_rescored=False, new_scalar_temperature_fits=len(fits)))
        print('P_CALIBRATION', json.dumps(dict(seed=seed, temperature=temperature, gate=gate, accepted=accepted)), flush=True)
        del model, initial, terminal, assembled, logits
    frozen_path = output / 'frozen_calibration.json'
    frozen = dict(status='all_three_calibrations_frozen_before_cached_development_rescore', frozen_utc=NOW(),
        design_sha256=SHA(design_path), executor_sha256=SHA(Path(__file__)), seeds=fits,
        new_neural_fits=0, new_scalar_temperature_fits=3, calibration_forward_rows=12000,
        calibration_forward_batches=189, development_logits_rescored=False, repeated_A_fit=False)
    write(frozen_path, frozen)
    frozen_sha = SHA(frozen_path)
    outputs, checks = {}, {}
    for seed in plan['seeds']:
        key = str(seed)
        cohorts, parity = score_cached(plan, seed, plan['per_seed'][key], local, cloud, classes, fits[key])
        check = diagnostics(cohorts)
        outputs[key] = dict(role='primary' if seed == 42 else 'sensitivity', old_L_operating_point=plan['per_seed'][key]['old_operating_point'],
            P_operating_point=fits[key], cohorts=cohorts, cache_parity=parity, diagnostics=check)
        checks[key] = check
    assert SHA(frozen_path) == frozen_sha
    verify_sources(plan)
    result = dict(status='frozen_L_recalibration_development_complete', completed_utc=NOW(),
        design_sha256=SHA(design_path), executor_sha256=SHA(Path(__file__)), frozen_calibration_sha256=frozen_sha,
        class_order=classes, seeds=outputs, calibration_inference=inference, new_neural_fits=0,
        new_head_fits=0, new_scalar_temperature_fits=3, calibration_forward_rows=12000, calibration_forward_batches=189,
        evaluation_model_forwards=0, rescored_rows_per_seed=sum(len(plan['per_seed']['42']['evaluation_cohorts'][name]['input_ids']) for name in COHORTS),
        new_capture_sessions=0, O_admission=plan['O_admission'], all_weights_and_buffers_unchanged=True,
        fixed_A_B_controls_unchanged=True, original_L_policy_unchanged=True, prior_failures_preserved=True,
        model_quality_pass_not_defined=True, policy_adopted=False, final_test_opened=False,
        sources_sha256=plan['sources_sha256'], sources_unchanged_at_end=True,
        limitations=plan['limitations'], total_seconds=time.monotonic() - started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='separate_L_policy_recalibration_diagnostic_complete',
        readout_sha256=SHA(HERE / 'readout.json'), frozen_calibration_sha256=frozen_sha, per_seed=checks,
        all_declared_count_checks_pass=all(value['all_declared_count_checks_pass'] for value in checks.values()),
        O_cohort_status=plan['O_admission']['cohort_status'], model_quality_pass_not_defined=True,
        candidate_selected=False, policy_adopted=False, final_test_opened=False, prior_L_K_M_and_recalibration_failures_preserved=True))
    print('P_RECALIBRATION_COMPLETE', HERE / 'readout.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', required=True, help='Execute only after the registered design/code review')
    parser.add_argument('--design', type=Path, default=HERE / 'design.json')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main(args.design)

"""Evaluate sole terminal L heads on K's unchanged development/reference inputs."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-04_frozen_head_consistency'))
import evaluate_anchored_head as previous

r, calibration, prior, head = previous.r, previous.calibration, previous.prior, previous.head
write, relative = calibration.write, calibration.relative
BASE_ARMS = ['B', 'D', 'G', 'H', 'I', 'K']
NATIVE = previous.NATIVE
array_sha = previous.previous.array_sha


def decide_seed(outputs):
    # Reuse K's fixed guards on isolated copies; retain real K and L in output.
    guard_inputs = {name: dict(rows=copy.deepcopy(value['rows'])) for name, value in outputs.items()}
    for value in guard_inputs.values():
        for row in value['rows']:
            row['models']['K'] = copy.deepcopy(row['models']['L'])
    result = previous.decide_seed(guard_inputs)
    for section in ['source_preservation', 'native_preservation_vs_G', 'I_known_retention']:
        result[section]['after'] = 'L'
    for name, value in result['source_preservation']['groups'].items():
        assert value['after'] == prior.count(outputs[name]['rows'], 'L')
    for section, groups in [('native_preservation_vs_G', 'known_groups'), ('I_known_retention', 'groups')]:
        for name, value in result[section][groups].items():
            rows = [row for row in outputs[name]['rows'] if row['split'] == 'development' and row['y'] >= 0]
            assert value['after'] == prior.count(rows, 'L')
    return result


def summarize(rows):
    out = previous.summarize(rows)
    for name, counts in out['summaries'].items():
        if name == 'all':
            selected = rows
        elif '=' in name:
            field, value = name.split('=', 1)
            selected = [row for row in rows if row.get(field) == value]
        else:
            split, service = name.split('/', 1)
            selected = [row for row in rows if row['split'] == split and row['service'] == service]
        counts['L'] = prior.count(selected, 'L')
        out['paired'][name].update({arm + '_to_L': prior.paired(selected, arm, 'L') for arm in ['B', 'G', 'I', 'K']})
    for sid, value in out['session_groups'].items():
        value['counts']['L'] = prior.count([row for row in rows if row['capture_id'] == sid], 'L')
    return out


def verify_fit_identity(fit, fitted, fit_summary, fit_plan, original_fit, info, paths, seed, verify):
    identity = fit['identity']
    assert identity['plan_sha256'] == fit_summary['plan_sha256']
    assert identity['fitter_sha256'] == fit_summary['fitter_sha256']
    assert identity['I_plan_sha256'] == verify(paths['original_fit_plan'])
    assert identity['K_plan_sha256'] == verify(paths['baseline_fit_plan'])
    assert identity['K_summary_sha256'] == verify(paths['baseline_fit_summary'])
    assert identity['A_checkpoint_sha256'] == original_fit['identity']['A_checkpoint_sha256'] == info['checkpoint_sha256']
    assert identity['feature_preparation_sha256'] == verify(paths['feature_preparation'])
    folder = HERE / f'runs/seed{seed}'
    receipt = r.READ(folder / 'feature_receipt.json')
    verify(folder / 'feature_receipt.json', identity['feature_receipt_sha256'])
    assert receipt == fit['feature_receipt']
    assert receipt['extractor_state_sha256'] == original_fit['feature_receipt']['extractor_state_sha256']
    assert receipt['A_checkpoint_sha256'] == info['checkpoint_sha256'] and receipt['extractor_state_unchanged']
    expected_new = {42: 95325, 43: 95306, 44: 95338}[seed]
    assert receipt['new_feature_forward_rows'] == expected_new
    assert receipt['reused_known_feature_rows'] + expected_new == 100000
    assert receipt['new_feature_forward_batches'] == (expected_new + 63) // 64
    assert receipt['classifier_input_reconstruction_max_abs_error'] <= 1e-6
    assert not any(receipt[field] for field in ['development_forward_rows', 'validation_inputs_loaded',
        'source_reference_inputs_loaded', 'native_development_inputs_loaded', 'native_or_OE_inputs_retransformed'])
    ir = receipt['input_receipt']
    assert ir['full_known_source_rows'] == 100000 and ir['source_classes'] == 20
    assert ir['cached_known_index_id_normalized_input_join_exact'] and ir['cached_known_feature_assignments_exact']
    assert ir['other_role_values_and_order_exact']
    verify(folder / 'features.npz', receipt['feature_file_sha256'])
    verify(folder / 'input_manifest.json', receipt['input_manifest_sha256'])
    assert identity['feature_file_sha256'] == receipt['feature_file_sha256']
    assert identity['input_manifest_sha256'] == receipt['input_manifest_sha256']
    verify(folder / 'fit_register.json', fit['fit_register_sha256'])
    register = r.READ(folder / 'fit_register.json')
    assert register['identity'] == identity and register['feature_receipt'] == receipt
    assert register['settings'] == fit_plan['optimizer'] and register['consistency'] == fit_plan['consistency']
    assert register['role_weights'] == fit_plan['role_weights'] == [.75, .25, .075, .025]
    assert register['source_target_unique_rows'] == register['source_target_draws'] == 100000
    assert register['targets_detached']
    verify(folder / 'source_targets.npz', identity['source_targets_sha256'])
    control = r.READ(paths['baseline_fit_summary'])['seeds'][str(seed)]
    control_result_path = ROOT / control['result_path']
    verify(control_result_path, control['result_sha256'])
    assert identity['K_terminal_head_sha256'] == r.READ(control_result_path)['terminal_head_sha256']


def main():
    started = time.perf_counter()
    plan_path = HERE / 'evaluation_plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_model_readout' and plan['seeds'] == [42, 43, 44]
    assert not plan['pending_paths'] and not plan['inference_performed_before_registration']
    paths = {key: ROOT / value for key, value in plan['paths'].items()}
    sources = plan['sources_sha256']

    def verify(path, expected=None):
        actual = r.sha256(path)
        assert sources[relative(path)] == actual and (expected is None or actual == expected), path
        return actual

    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    assert all(relative(path) in sources for path in paths.values())
    assert paths['evaluator'].resolve() == Path(__file__).resolve()
    design, protocol, baseline, fit_summary, fit_plan, original_fit_summary, original_fit_plan = [r.READ(paths[key]) for key in
        ['design', 'protocol', 'baseline_readout', 'fit_summary', 'fit_plan', 'original_fit_summary', 'original_fit_plan']]
    assert verify(paths['design']) == 'f001c01dd3019548be12421785a321dcb7c6f7ba26ce05e7e13a9f993f024d31'
    assert design['evaluation'] == plan['evaluation']
    assert design['evaluation']['guards'] == baseline['guards']
    assert baseline['status'] == 'anchored_frozen_head_development_evaluation_complete' and baseline['evaluated_arm'] == 'K'
    assert not baseline['aggregate_decision']['diagnostic_success'] and not baseline['test_readout_performed']
    assert fit_summary['status'] == 'training_only_solves_terminal' and set(fit_summary['seeds']) == {'42', '43', '44'}
    assert fit_summary['plan_sha256'] == verify(paths['fit_plan']) and fit_summary['fitter_sha256'] == verify(paths['fitter'])
    assert fit_summary['development_forward_rows'] == fit_summary['source_reference_forward_rows'] == 0
    assert fit_summary['calibration_fits'] == 0 and not fit_summary['final_test_opened']
    assert fit_plan['optimizer'] == original_fit_plan['optimizer'] == design['fit']['optimizer']
    assert fit_plan['consistency'] == dict(temperature=2.0, coefficient=0.5,
        source_known_draw_denominator=100000, outside_anchor=False)
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    cohorts = {}
    for name, prefix, total, n in [('native', 'old', 33, 15), ('new_native', 'new', 29, 17), ('fresh_native', 'fresh', 48, 48)]:
        manifest, data = r.READ(paths[prefix + '_manifest']), calibration.load_npz(paths[prefix + '_inputs'])
        verify(paths[prefix + '_inputs'], manifest['inputs_sha256'])
        assert manifest['class_order'] == classes and data['X'].dtype == np.int32 and data['X'].shape == (total, 3, 30)
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        full = head.expanded.fresh_metadata(manifest, r.READ(paths['fresh_capture_plan']), classes) if name == 'fresh_native' else manifest['rows']
        indices = [i for i, row in enumerate(full) if row['split'] == 'development']
        assert indices == plan['selected_indices'][name] and len(indices) == n
        cohorts[name] = dict(X=data['X'][indices], rows=[full[i] for i in indices], indices=indices, batch=1,
            inputs_sha256=r.sha256(paths[prefix + '_inputs']))
    for name in ['202505', 'QUIC22_Week47']:
        path = paths[name + '_inputs']
        data = calibration.load_npz(path)
        assert len(data['y']) == 512 and (data['y'] < 0).sum() == 256
        rows = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference') for i, y in zip(data['id'], data['y'])]
        assert plan['selected_indices'][name] == list(range(512))
        cohorts[name] = dict(X=r.cropped(data['X'], 500), rows=rows, indices=list(range(512)), batch=64, inputs_sha256=r.sha256(path))
    assert sum(len(c['rows']) for c in cohorts.values()) == 1104
    assert all(row['split'] == 'development' for name in NATIVE for row in cohorts[name]['rows'])
    for name, c in cohorts.items():
        c['raw500_sha256'] = array_sha(c['X'])
        for key in ['42', '43', '44']:
            saved = baseline['seeds'][key]['cohorts'][name]['rows']
            assert c['rows'] == [{k: v for k, v in row.items() if k != 'models'} for row in saved]
            assert all(set(row['models']) == set(BASE_ARMS) for row in saved)
    cache_identity = []
    for entry in baseline['inference']:
        assert entry['arm'] == 'K'
        c = cohorts[entry['cohort']]
        verify(ROOT / entry['path'], entry['sha256'])
        cache = calibration.load_npz(ROOT / entry['path'])
        assert np.array_equal(cache['id'], [row['id'] for row in c['rows']])
        assert np.array_equal(cache['y'], [row['y'] for row in c['rows']])
        assert np.array_equal(cache['selected_indices'], c['indices']) and entry['selected_indices'] == c['indices']
        assert str(cache['source_inputs_sha256']) == c['inputs_sha256']
        assert str(cache['raw500_array_sha256']) == c['raw500_sha256']
        cache_identity.append(dict(seed=entry['seed'], cohort=entry['cohort'], n=len(c['rows']),
            source_inputs_and_selected_indices_exact=True, cached_scores_reused_without_forward=True))
    assert len(cache_identity) == 15
    output = HERE / plan['output_dir']
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    results, inference = {}, []
    for seed in plan['seeds']:
        key, entry = str(seed), plan['per_seed'][str(seed)]
        fit = fit_summary['seeds'][key]
        assert fit == r.READ(ROOT / entry['fit_seed_summary']) and fit['status'] == 'terminal_iterate_recorded'
        fitted = r.READ(ROOT / fit['result_path'])
        verify(ROOT / fit['result_path'], fit['result_sha256'])
        assert fitted['finite_state'] and fitted['failure'] is None and fitted['precision'] == 'float64'
        assert fitted['settings'] == design['fit']['optimizer'] and fitted['head_parameters'] == 8980
        assert fitted['model_selection'] == 'Sole terminal LBFGS iterate'
        assert fit['stop'] == fitted['stop'] and 0 <= fit['stop']['optimizer_iterations'] <= 500
        assert fitted['evaluations_performed_on_development'] == fitted['calibration_fits'] == 0
        assert (ROOT / entry['terminal_head']).resolve() == (HERE / f'runs/seed{seed}/terminal_head.pt').resolve()
        verify(ROOT / entry['terminal_head'], fitted['terminal_head_sha256'])
        info = protocol['seeds'][key]['models']['original']
        verify(ROOT / info['checkpoint_path'], info['checkpoint_sha256'])
        original_fit = original_fit_summary['seeds'][key]
        verify_fit_identity(fit, fitted, fit_summary, fit_plan, original_fit, info, paths, seed, verify)
        initial = torch.load(ROOT / info['checkpoint_path'], map_location='cpu', weights_only=True)
        assert head.state_digest(initial) == original_fit['feature_receipt']['extractor_state_sha256']
        assert original_fit['feature_receipt']['A_H_nonclassifier_tensors_exact'] and original_fit['feature_receipt']['extractor_state_unchanged']
        terminal = torch.load(ROOT / entry['terminal_head'], map_location='cpu', weights_only=True)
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
        model = head.expanded.teacher_lab.make_model(original_fit_plan['per_seed'][key]['config'])
        model.load_state_dict(assembled, strict=True)
        model.eval().requires_grad_(False)
        assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items() if name not in head.HEAD)
        assert all(value.dtype == torch.float32 for value in model.parameters())
        assert not any(module.training for module in model.modules())
        before = head.state_digest(model.state_dict())
        policy = protocol['seeds'][key]['calibration']
        assert policy == entry['operating_point'] == baseline['seeds'][key]['operating_point']
        outputs = {}
        for name, c in cohorts.items():
            rows = copy.deepcopy(baseline['seeds'][key]['cohorts'][name]['rows'])
            x = torch.from_numpy(r.runner.clip(c['X']))
            logits = torch.cat([model(x[i:i + c['batch']]) for i in range(0, len(x), c['batch'])])
            assert logits.shape == (len(x), 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            path = output / f'seed{seed}_L_{name}_logits.npz'
            np.savez_compressed(path, id=np.asarray([row['id'] for row in rows]), y=np.asarray([row['y'] for row in rows]),
                logits=logits.numpy(), selected_indices=np.asarray(c['indices']), source_inputs_sha256=np.asarray(c['inputs_sha256']),
                raw500_array_sha256=np.asarray(c['raw500_sha256']))
            inference.append(dict(seed=seed, arm='L', cohort=name, n=len(rows), batch=c['batch'], path=relative(path), sha256=r.sha256(path),
                selected_indices=c['indices'], source_inputs_sha256=c['inputs_sha256'], raw500_array_sha256=c['raw500_sha256']))
            calibration.score_rows(rows, 'L', logits, policy['temperature'], policy['accept_threshold'], classes)
            outputs[name] = summarize(rows)
            for row, saved in zip(rows, baseline['seeds'][key]['cohorts'][name]['rows']):
                assert {arm: row['models'][arm] for arm in BASE_ARMS} == saved['models']
        after = head.state_digest(model.state_dict())
        assert after == before
        assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items() if name not in head.HEAD)
        decision = decide_seed(outputs)
        results[key] = dict(cohorts=outputs, decision=decision, operating_point=policy,
            head_rounding_float64_to_float32=rounding, terminal_head_sha256=fitted['terminal_head_sha256'],
            initial_encoder_state_sha256=head.state_digest(initial), assembled_initial_state_sha256=before,
            assembled_terminal_state_sha256=after, nonclassifier_exact_A=True, L_fit_stop=fit['stop'])
        print(json.dumps(dict(seed=seed, decision=decision, head_rounding=rounding)), flush=True)
        del model, initial, terminal, assembled
    assert len(inference) == 15 and sum(entry['n'] for entry in inference) == 3312
    decision = head.aggregate({key: value['decision'] for key, value in results.items()})
    decision['all_I_known_retention_passed'] = all(value['decision']['I_known_retention']['passed'] for value in results.values())
    assert decision['diagnostic_success'] == (decision['all_source_guards_pass'] and decision['all_native_preservation_guards_pass'] and decision['all_I_known_retention_passed'])
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    result = dict(status='full_source_frozen_head_development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        evaluated_arm='L', seeds=results, aggregate_decision=decision, new_neural_fits=0, new_head_fits=0,
        training_stage_head_fits=3, new_calibrations=0, new_capture_sessions=0, new_model_cohort_forwards=15,
        scored_rows_per_seed=1104, scored_rows_total=3312, native_development_rows_per_seed=80, native_training_rows_scored=0,
        source_reference_rows_per_seed=1024, baseline_neural_forwards_repeated=False,
        test_readout_performed=False, policy_adopted=False, candidate_frozen=False,
        original_K_failure_preserved=True, original_K_decision=baseline['aggregate_decision'],
        original_K_seed_decisions={key: value['decision'] for key, value in baseline['seeds'].items()},
        original_J_failure_preserved=baseline['original_J_failure_preserved'], original_J_decision=baseline['original_J_decision'],
        original_H_failure_preserved=baseline['original_H_failure_preserved'], original_H_decision=baseline['original_H_decision'],
        original_G_failure_preserved=baseline['original_G_failure_preserved'], original_G_decision=baseline['original_G_decision'],
        original_D_failures_preserved=baseline['original_D_failures_preserved'], original_D_decisions=baseline['original_D_decisions'],
        prior_I_training_only_stops=baseline['prior_I_training_only_stops'], prior_E_F_failures_unchanged=baseline['prior_E_F_failures_unchanged'],
        baseline_cache_identity=cache_identity, inference=inference, guards=design['evaluation'],
        guard_scope='Inherited count conditions; L tests known-source support and empirical weighting, not a trainable-mask contrast',
        evaluation_plan_sha256=r.sha256(plan_path), baseline_readout_sha256=r.sha256(paths['baseline_readout']),
        sources_sha256=sources, sources_unchanged_at_end=True, weights_and_buffers_unchanged_during_evaluation=True,
        limitations=design['limitations'], total_seconds=time.perf_counter() - started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='full_source_frozen_head_development_decision_complete', completed_utc=result['completed_utc'],
        per_seed={key: value['decision'] for key, value in results.items()}, **decision,
        original_K_failure_preserved=True, readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

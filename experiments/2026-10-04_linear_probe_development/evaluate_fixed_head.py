"""Evaluate the fixed I terminal heads; never fit, recalibrate, or score native train rows."""
from datetime import datetime, timezone
from pathlib import Path
import copy
import hashlib
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-04_head_only_adaptation'))
import evaluate_head as head

r, calibration, prior = head.r, head.calibration, head.prior
write, relative = calibration.write, calibration.relative
ARMS = ['B', 'D', 'G', 'H', 'I']
NATIVE = ['native', 'new_native', 'fresh_native']
array_sha = lambda a: hashlib.sha256(np.ascontiguousarray(a, dtype='<i4').tobytes()).hexdigest()


def decide_seed(outputs):
    # H's checked count guards are unchanged. Alias only their evaluated model;
    # the output rows retain the real, separate H and I predictions.
    guard_inputs = {name: dict(rows=copy.deepcopy(value['rows'])) for name, value in outputs.items()}
    for value in guard_inputs.values():
        for row in value['rows']:
            row['models']['H'] = copy.deepcopy(row['models']['I'])
    result = head.decide_seed(guard_inputs)
    result['source_preservation']['after'] = 'I'
    result['native_preservation_vs_G']['after'] = 'I'
    for name, value in result['source_preservation']['groups'].items():
        assert value['after'] == prior.count(outputs[name]['rows'], 'I')
    native = {name: [row for row in outputs[name]['rows'] if row['split'] == 'development'] for name in NATIVE}
    for name, value in result['native_preservation_vs_G']['known_groups'].items():
        assert value['after'] == prior.count([row for row in native[name] if row['y'] >= 0], 'I')
    fresh = [row for row in native['fresh_native'] if row['y'] < 0]
    groups = dict(fresh_training_services=[row for row in fresh if row['service'] != 'bing'],
        fresh_Bing=[row for row in fresh if row['service'] == 'bing'],
        fresh_fullpage=[row for row in fresh if row['mode'] == 'fullpage'],
        fresh_document_only=[row for row in fresh if row['mode'] == 'document_only'],
        old6=[row for row in native['native'] if row['y'] < 0],
        new_OE6=[row for row in native['new_native'] if row['y'] < 0 and row['service'] != 'bing'],
        Bing2=[row for row in native['new_native'] if row['y'] < 0 and row['service'] == 'bing'])
    for name, value in result['native_preservation_vs_G']['unknown_groups'].items():
        assert value['after'] == prior.count(groups[name], 'I')
    assert result['source_preservation']['after'] == result['native_preservation_vs_G']['after'] == 'I'
    return result


def summarize(rows):
    groups = {'all': rows}
    for field in ['split', 'service', 'role', 'workload', 'mode']:
        for value in sorted({row[field] for row in rows if field in row}):
            groups[field + '=' + value] = [row for row in rows if row.get(field) == value]
    for split in sorted({row['split'] for row in rows}):
        for service in sorted({row['service'] for row in rows}):
            groups[split + '/' + service] = [row for row in rows if row['split'] == split and row['service'] == service]
    sessions = {}
    for sid in sorted({row['capture_id'] for row in rows if 'capture_id' in row}):
        selected = [row for row in rows if row.get('capture_id') == sid]
        sessions[sid] = dict(split=selected[0]['split'], service=selected[0]['service'], n=len(selected),
            counts={arm: prior.count(selected, arm) for arm in ARMS})
    return dict(rows=rows, session_groups=sessions,
        summaries={name: {arm: prior.count(xs, arm) for arm in ARMS} for name, xs in groups.items()},
        paired={name: {a + '_to_' + b: prior.paired(xs, a, b) for a, b in
            [('B', 'G'), ('G', 'H'), ('B', 'I'), ('D', 'I'), ('G', 'I'), ('H', 'I')]}
            for name, xs in groups.items()})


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
    design, protocol, baseline, fit_summary, fit_plan = [r.READ(paths[key]) for key in
        ['design', 'protocol', 'baseline_readout', 'fit_summary', 'fit_plan']]
    assert verify(paths['design']) == '02531720e733f1c042273f6d636ed96760496d80c609fcb033e6ffe0ee233a4c'
    assert design['guards'] == plan['guards'] == baseline['diagnostic_guards']
    assert baseline['status'] == 'head_only_development_evaluation_complete'
    assert not baseline['aggregate_decision']['diagnostic_success'] and not baseline['test_readout_performed']
    assert fit_summary['status'] == 'training_only_solves_terminal' and set(fit_summary['seeds']) == {'42', '43', '44'}
    assert fit_summary['plan_sha256'] == verify(paths['fit_plan'])
    assert fit_summary['fitter_sha256'] == verify(paths['fitter'])
    assert fit_summary['development_forward_rows'] == fit_summary['source_reference_forward_rows'] == 0
    assert fit_summary['calibration_fits'] == 0 and not fit_summary['final_test_opened']
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    cohorts = {}
    for name, prefix, total, n in [('native', 'old', 33, 15), ('new_native', 'new', 29, 17), ('fresh_native', 'fresh', 48, 48)]:
        manifest, data = r.READ(paths[prefix + '_manifest']), calibration.load_npz(paths[prefix + '_inputs'])
        verify(paths[prefix + '_inputs'], manifest['inputs_sha256'])
        assert manifest['class_order'] == classes and data['X'].shape == (total, 3, 30) and data['X'].dtype == np.int32
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        full_rows = head.expanded.fresh_metadata(manifest, r.READ(paths['fresh_capture_plan']), classes) if name == 'fresh_native' else manifest['rows']
        indices = [i for i, row in enumerate(full_rows) if row['split'] == 'development']
        assert indices == plan['selected_indices'][name] and len(indices) == n
        cohorts[name] = dict(X=data['X'][indices], full_rows=full_rows, full_raw500_sha256=array_sha(data['X']),
            indices=indices, rows=[full_rows[i] for i in indices], batch=1, inputs_sha256=r.sha256(paths[prefix + '_inputs']))
    for name in ['202505', 'QUIC22_Week47']:
        path = paths[name + '_inputs']
        data = calibration.load_npz(path)
        assert len(data['y']) == 512 and (data['y'] < 0).sum() == 256
        rows = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference') for i, y in zip(data['id'], data['y'])]
        x = r.cropped(data['X'], 500)
        indices = list(range(512))
        assert indices == plan['selected_indices'][name]
        cohorts[name] = dict(X=x, full_rows=rows, full_raw500_sha256=array_sha(x), indices=indices,
            rows=rows, batch=64, inputs_sha256=r.sha256(path))
    assert [len(cohorts[name]['rows']) for name in NATIVE] == [15, 17, 48]
    assert sum(len(c['rows']) for c in cohorts.values()) == 1104
    assert all(row['split'] == 'development' for name in NATIVE for row in cohorts[name]['rows'])
    for name, c in cohorts.items():
        c['raw500_sha256'] = array_sha(c['X'])
        for seed in ['42', '43', '44']:
            saved = baseline['seeds'][seed]['cohorts'][name]['rows']
            assert c['full_rows'] == [{k: v for k, v in row.items() if k != 'models'} for row in saved]
            assert c['rows'] == [{k: v for k, v in saved[i].items() if k != 'models'} for i in c['indices']]
            assert all(set(row['models']) == {'B', 'D', 'G', 'H'} for row in saved)
    cache_identity = []
    for entry in baseline['inference']:
        assert entry['arm'] == 'H'
        name, key = entry['cohort'], str(entry['seed'])
        c = cohorts[name]
        verify(ROOT / entry['path'], entry['sha256'])
        cache = calibration.load_npz(ROOT / entry['path'])
        assert np.array_equal(cache['id'], [row['id'] for row in c['full_rows']])
        assert np.array_equal(cache['y'], [row['y'] for row in c['full_rows']])
        assert str(cache['source_inputs_sha256']) == c['inputs_sha256']
        assert str(cache['raw500_array_sha256']) == c['full_raw500_sha256']
        assert np.array_equal(cache['id'][c['indices']], [row['id'] for row in c['rows']])
        cache_identity.append(dict(seed=int(key), cohort=name, indices=c['indices'], n=len(c['rows']),
            full_input_identity_exact=True, selected_id_label_order_exact=True, cached_scores_reused_without_forward=True))
    assert len(cache_identity) == 15
    output = HERE / plan['output_dir']
    output.mkdir(exist_ok=False)
    results, inference = {}, []
    for seed in plan['seeds']:
        key, entry = str(seed), plan['per_seed'][str(seed)]
        fit = fit_summary['seeds'][key]
        assert fit == r.READ(ROOT / entry['fit_seed_summary']) and fit['status'] == 'terminal_iterate_recorded'
        fitted = r.READ(ROOT / fit['result_path'])
        verify(ROOT / fit['result_path'], fit['result_sha256'])
        assert fitted['finite_state'] and fitted['failure'] is None and fitted['precision'] == 'float64'
        assert fit['stop'] == fitted['stop'] and fit['stop']['optimizer_iterations'] == 500
        assert fit['stop']['reason_inferred_from_recorded_state'] == 'iteration_cap'
        assert fitted['evaluations_performed_on_development'] == fitted['calibration_fits'] == 0
        verify(ROOT / entry['terminal_head'], fitted['terminal_head_sha256'])
        info = protocol['seeds'][key]['models']['original']
        verify(ROOT / info['checkpoint_path'], info['checkpoint_sha256'])
        assert fit['identity']['A_checkpoint_sha256'] == info['checkpoint_sha256']
        initial = torch.load(ROOT / info['checkpoint_path'], map_location='cpu', weights_only=True)
        assert head.state_digest(initial) == fit['feature_receipt']['extractor_state_sha256']
        assert fit['feature_receipt']['A_H_nonclassifier_tensors_exact'] and fit['feature_receipt']['extractor_state_unchanged']
        Hmetrics = r.READ(ROOT / entry['H_metrics'])
        verify(ROOT / Hmetrics['checkpoint_path'], fit['identity']['H_checkpoint_sha256'])
        assert Hmetrics['final_state_sha256'] == baseline['seeds'][key]['terminal_state_sha256']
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
        model = head.expanded.teacher_lab.make_model(fit_plan['per_seed'][key]['config'])
        model.load_state_dict(assembled, strict=True)
        model.eval().requires_grad_(False)
        assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items() if name not in head.HEAD)
        assert all(value.dtype == torch.float32 for value in model.parameters())
        assert not any(module.training for module in model.modules())
        before = head.state_digest(model.state_dict())
        policy = protocol['seeds'][key]['calibration']
        assert policy == entry['operating_point'] == baseline['seeds'][key]['operating_point'] == fit_plan['per_seed'][key]['operating_point']
        outputs = {}
        for name, c in cohorts.items():
            rows = [copy.deepcopy(baseline['seeds'][key]['cohorts'][name]['rows'][i]) for i in c['indices']]
            x = torch.from_numpy(r.runner.clip(c['X']))
            logits = torch.cat([model(x[i:i + c['batch']]) for i in range(0, len(x), c['batch'])])
            assert logits.shape == (len(x), 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            path = output / f'seed{seed}_I_{name}_logits.npz'
            np.savez_compressed(path, id=np.asarray([row['id'] for row in rows]), y=np.asarray([row['y'] for row in rows]),
                logits=logits.numpy(), selected_indices=np.asarray(c['indices']), source_inputs_sha256=np.asarray(c['inputs_sha256']),
                raw500_array_sha256=np.asarray(c['raw500_sha256']))
            inference.append(dict(seed=seed, arm='I', cohort=name, n=len(rows), batch=c['batch'],
                path=relative(path), sha256=r.sha256(path), selected_indices=c['indices'],
                source_inputs_sha256=c['inputs_sha256'], raw500_array_sha256=c['raw500_sha256']))
            calibration.score_rows(rows, 'I', logits, policy['temperature'], policy['accept_threshold'], classes)
            outputs[name] = summarize(rows)
            for row, index in zip(rows, c['indices']):
                assert {arm: row['models'][arm] for arm in ['B', 'D', 'G', 'H']} == baseline['seeds'][key]['cohorts'][name]['rows'][index]['models']
        after = head.state_digest(model.state_dict())
        assert after == before
        assert all(torch.equal(value, initial[name]) for name, value in model.state_dict().items() if name not in head.HEAD)
        decision = decide_seed(outputs)
        results[key] = dict(cohorts=outputs, decision=decision, operating_point=policy,
            head_rounding_float64_to_float32=rounding, terminal_head_sha256=fitted['terminal_head_sha256'],
            initial_encoder_state_sha256=head.state_digest(initial), assembled_initial_state_sha256=before,
            assembled_terminal_state_sha256=after, nonclassifier_exact_A=True, prior_I_stop=fit['stop'])
        print(json.dumps(dict(seed=seed, decision=decision, head_rounding=rounding)), flush=True)
        del model, initial, terminal, assembled
    assert len(inference) == 15 and sum(entry['n'] for entry in inference) == 3312
    decision = head.aggregate({key: value['decision'] for key, value in results.items()})
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    result = dict(status='fixed_linear_head_development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        stage='J', evaluated_arm='I', seeds=results, aggregate_decision=decision,
        new_neural_fits=0, new_head_fits=0, new_calibrations=0, new_capture_sessions=0,
        new_model_cohort_forwards=15, scored_rows_per_seed=1104, scored_rows_total=3312,
        native_development_rows_per_seed=80, native_training_rows_scored=0, source_reference_rows_per_seed=1024,
        baseline_neural_forwards_repeated=False, test_readout_performed=False, policy_adopted=False, candidate_frozen=False,
        original_H_failure_preserved=True, original_H_decision=baseline['aggregate_decision'],
        original_H_seed_decisions={key: value['decision'] for key, value in baseline['seeds'].items()},
        original_G_failure_preserved=baseline['original_G_failure_preserved'], original_G_decision=baseline['original_G_decision'],
        original_D_failures_preserved=baseline['original_D_failures_preserved'], original_D_decisions=baseline['original_D_decisions'],
        prior_I_training_only_stops={key: value['stop'] for key, value in fit_summary['seeds'].items()},
        prior_E_F_failures_unchanged=True, baseline_cache_identity=cache_identity, inference=inference,
        guards=design['guards'], evaluation_plan_sha256=r.sha256(plan_path), baseline_readout_sha256=r.sha256(paths['baseline_readout']),
        sources_sha256=sources, sources_unchanged_at_end=True, weights_and_buffers_unchanged_during_evaluation=True,
        limitations=design['interpretation_limits'], total_seconds=time.perf_counter() - started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='fixed_linear_head_development_decision_complete', completed_utc=result['completed_utc'],
        per_seed={key: value['decision'] for key, value in results.items()}, **decision,
        original_H_failure_preserved=True, original_G_failure_preserved=True, readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

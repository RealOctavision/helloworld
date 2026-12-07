"""Evaluate only H on the five fixed cohorts; reuse hash-verified B/D/G outputs."""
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
sys.path.insert(0, str(HERE.parent / '2026-10-04_native_diversity'))
import evaluate_expanded as expanded

r, calibration, prior = expanded.r, expanded.calibration, expanded.prior
write, relative = calibration.write, calibration.relative
ARMS = ['B', 'D', 'G', 'H']
HEAD = {'backbone.classifier.weight', 'backbone.classifier.bias'}


def delta(rows, before, after):
    a, b = [prior.count(rows, arm) for arm in [before, after]]
    return dict(n=len(rows), before=a, after=b,
        delta={key: b[key] - a[key] for key in ['argmax_correct', 'correct_accepts', 'wrong_accepts', 'unknown_accepts']})


def source_guard(outputs, after):
    groups = {name: delta(outputs[name]['rows'], 'B', after) for name in ['202505', 'QUIC22_Week47']}
    assert all(group['before']['known'] == group['before']['unknown'] == 256 for group in groups.values())
    checks = dict(correct_accept_loss_at_most_two=all(group['delta']['correct_accepts'] >= -2 for group in groups.values()),
        unknown_no_increase=all(group['delta']['unknown_accepts'] <= 0 for group in groups.values()))
    return dict(before='B', after=after, groups=groups, checks=checks, passed=all(checks.values()))


def decide_seed(outputs):
    native = {name: [row for row in outputs[name]['rows'] if row['split'] == 'development']
        for name in ['fresh_native', 'native', 'new_native']}
    known = {name: delta([row for row in rows if row['y'] >= 0], 'G', 'H') for name, rows in native.items()}
    assert [group['n'] for group in known.values()] == [24, 9, 9]
    fresh = [row for row in native['fresh_native'] if row['y'] < 0]
    groups = dict(fresh_training_services=[row for row in fresh if row['service'] != 'bing'],
        fresh_Bing=[row for row in fresh if row['service'] == 'bing'],
        fresh_fullpage=[row for row in fresh if row['mode'] == 'fullpage'],
        fresh_document_only=[row for row in fresh if row['mode'] == 'document_only'],
        old6=[row for row in native['native'] if row['y'] < 0],
        new_OE6=[row for row in native['new_native'] if row['y'] < 0 and row['service'] != 'bing'],
        Bing2=[row for row in native['new_native'] if row['y'] < 0 and row['service'] == 'bing'])
    assert [len(rows) for rows in groups.values()] == [18, 6, 12, 12, 6, 6, 2]
    unknown = {name: delta(rows, 'G', 'H') for name, rows in groups.items()}
    checks = dict(known_correct_accept_loss_at_most_one=all(value['delta']['correct_accepts'] >= -1 for value in known.values()),
        known_raw_loss_at_most_one=all(value['delta']['argmax_correct'] >= -1 for value in known.values()),
        unknown_no_increase_in_each_group=all(value['delta']['unknown_accepts'] <= 0 for value in unknown.values()))
    preserve = dict(before='G', after='H', known_groups=known, unknown_groups=unknown, checks=checks, passed=all(checks.values()))
    old_source, new_source = source_guard(outputs, 'G'), source_guard(outputs, 'H')
    return dict(source_preservation=new_source, native_preservation_vs_G=preserve,
        original_G_source_guard=old_source,
        failed_G_source_guard_recovered=not old_source['passed'] and new_source['passed'],
        passed=new_source['passed'] and preserve['passed'])


def aggregate(decisions):
    assert set(decisions) == {'42', '43', '44'}
    return dict(diagnostic_success=all(value['passed'] for value in decisions.values()),
        all_source_guards_pass=all(value['source_preservation']['passed'] for value in decisions.values()),
        all_native_preservation_guards_pass=all(value['native_preservation_vs_G']['passed'] for value in decisions.values()),
        recovered_G_source_seeds=[key for key, value in decisions.items() if value['failed_G_source_guard_recovered']],
        candidate_frozen=False, policy_adopted=False, test_readout_performed=False)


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
        paired={name: {a + '_to_' + b: prior.paired(xs, a, b)
            for a, b in [('B', 'D'), ('B', 'G'), ('D', 'G'), ('B', 'H'), ('G', 'H')]}
            for name, xs in groups.items()})


def state_digest(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    started = time.perf_counter()
    plan_path = HERE / 'evaluation_plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_model_readout' and plan['seeds'] == [42, 43, 44]
    assert not plan['pending_paths'] and not plan['inference_performed_before_registration']
    paths = {key: ROOT / value for key, value in plan['paths'].items()}
    sources = dict(plan['sources_sha256'])

    def verify(path, expected=None):
        actual = r.sha256(path)
        assert sources[relative(path)] == actual and (expected is None or expected == actual), path
        return actual

    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    assert all(relative(path) in sources for path in paths.values())
    assert paths['evaluator'].resolve() == Path(__file__).resolve()
    design, protocol, baseline, training = [r.READ(paths[key]) for key in ['design', 'protocol', 'baseline_readout', 'training_summary']]
    assert verify(paths['design']) == 'c195908544c3f2822fde4258e90c54038a82be83f025eacbe05eeba9a2b05832'
    assert design['diagnostic_guards'] == plan['diagnostic_guards']
    assert baseline['status'] == 'native_diversity_development_evaluation_complete'
    assert not baseline['aggregate_decision']['progression_eligible'] and not baseline['test_readout_performed']
    assert training['status'] == 'complete' and set(training['seeds']) == {'42', '43', '44'}
    assert training['plan_sha256'] == verify(paths['training_plan']) and training['trainer_sha256'] == verify(paths['trainer'])
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    cohorts = {}
    for name, prefix, n in [('native', 'old', 33), ('new_native', 'new', 29), ('fresh_native', 'fresh', 48)]:
        manifest, data = r.READ(paths[prefix + '_manifest']), calibration.load_npz(paths[prefix + '_inputs'])
        verify(paths[prefix + '_inputs'], manifest['inputs_sha256'])
        assert manifest['class_order'] == classes and data['X'].dtype == np.int32 and data['X'].shape == (n, 3, 30)
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        rows = expanded.fresh_metadata(manifest, r.READ(paths['fresh_capture_plan']), classes) if name == 'fresh_native' else manifest['rows']
        cohorts[name] = dict(X=data['X'], rows=rows, batch=1, inputs_sha256=r.sha256(paths[prefix + '_inputs']))
    for name in ['202505', 'QUIC22_Week47']:
        path = paths[name + '_inputs']
        data = calibration.load_npz(path)
        assert len(data['y']) == 512 and (data['y'] < 0).sum() == 256
        rows = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference') for i, y in zip(data['id'], data['y'])]
        cohorts[name] = dict(X=r.cropped(data['X'], 500), rows=rows, batch=64, inputs_sha256=r.sha256(path))
    for name, cohort in cohorts.items():
        assert len({row['id'] for row in cohort['rows']}) == len(cohort['rows'])
        cohort['raw500_sha256'] = hashlib.sha256(np.ascontiguousarray(cohort['X'], dtype='<i4').tobytes()).hexdigest()
        for seed in ['42', '43', '44']:
            previous_rows = baseline['seeds'][seed]['cohorts'][name]['rows']
            assert cohort['rows'] == [{k: v for k, v in row.items() if k != 'models'} for row in previous_rows]
            assert all(set(row['models']) == {'B', 'D', 'G'} for row in previous_rows)
    # The G logit caches are bound to the same input file, metadata order and
    # class labels before rescoring. No cached baseline model is forwarded.
    parity = []
    for entry in baseline['inference']:
        key, arm, name = str(entry['seed']), entry['arm'], entry['cohort']
        assert arm in ['B', 'D', 'G'] and name in cohorts
        verify(ROOT / entry['path'], entry['sha256'])
        cache = calibration.load_npz(ROOT / entry['path'])
        c = cohorts[name]
        assert np.array_equal(cache['id'], [row['id'] for row in c['rows']])
        assert np.array_equal(cache['y'], [row['y'] for row in c['rows']])
        assert cache['logits'].shape == (len(c['rows']), 20) and np.isfinite(cache['logits']).all()
        rows = [dict(row, models={}) for row in c['rows']]
        policy = protocol['seeds'][key]['calibration']
        calibration.score_rows(rows, arm, torch.from_numpy(cache['logits']), policy['temperature'], policy['accept_threshold'], classes)
        error = 0.0
        for row, saved in zip(rows, baseline['seeds'][key]['cohorts'][name]['rows']):
            actual, expected = row['models'][arm], saved['models'][arm]
            error = max(error, abs(actual['entropy_score'] - expected['entropy_score']))
            assert {k: v for k, v in actual.items() if k != 'entropy_score'} == {k: v for k, v in expected.items() if k != 'entropy_score'}
        assert error <= 1e-6
        parity.append(dict(seed=int(key), arm=arm, cohort=name, exact_id_label_order=True,
            source_inputs_sha256=c['inputs_sha256'], raw500_array_sha256=c['raw500_sha256'],
            predictions_and_gates_exact=True, max_entropy_abs_error=error))
    assert len(parity) == 21 and sum(entry['arm'] == 'G' for entry in parity) == 15
    output = HERE / plan['output_dir']
    output.mkdir(exist_ok=False)
    results, inference = {}, []
    for seed in plan['seeds']:
        key, seed_dir = str(seed), HERE / f'runs/seed{seed}'
        saved = training['seeds'][key]
        assert saved == r.READ(seed_dir / 'summary.json') and saved['status'] == 'complete'
        verify(seed_dir / 'summary.json')
        assert set(saved['arms']) == {'H'}
        metric = saved['arms']['H']
        assert metric == r.READ(seed_dir / 'metrics.json')
        verify(seed_dir / 'metrics.json')
        assert metric['status'] == 'complete' and metric['steps'] == 100 and metric['trainable_parameters'] == 8980
        assert all(metric[field] for field in ['frozen_nonclassifier_state_exact', 'bn_buffers_unchanged', 'finite_state',
            'first_step_known_loss_exact', 'first_step_outside_loss_exact', 'paired_known_rng_exact'])
        assert metric['identity']['plan_sha256'] == r.sha256(paths['training_plan'])
        assert metric['identity']['trainer_sha256'] == r.sha256(paths['trainer'])
        verify(seed_dir / 'training_register.json', metric['identity']['training_register_sha256'])
        verify(seed_dir / 'history.json', metric['history_sha256'])
        checkpoint = ROOT / metric['checkpoint_path']
        assert checkpoint.resolve() == (seed_dir / 'last.pt').resolve()
        verify(checkpoint, metric['checkpoint_sha256'])
        Gmetric = r.READ(ROOT / plan['per_seed'][key]['G_metrics'])
        assert metric['config'] == Gmetric['config'] and metric['config']['freeze'] == 'none'
        assert metric['initial_state_sha256'] == Gmetric['initial_state_sha256']
        info = protocol['seeds'][key]['models']['original']
        verify(ROOT / info['checkpoint_path'], info['checkpoint_sha256'])
        initial = torch.load(ROOT / info['checkpoint_path'], map_location='cpu', weights_only=True)
        assert state_digest(initial) == metric['initial_state_sha256']
        model = expanded.teacher_lab.make_model(metric['config'])
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        state = model.state_dict()
        assert set(state) == set(initial)
        assert all(torch.equal(value, initial[name]) for name, value in state.items() if name not in HEAD)
        assert any(not torch.equal(state[name], initial[name]) for name in HEAD)
        assert sum(value.numel() for name, value in model.named_parameters() if name in HEAD) == 8980
        assert sum(value.numel() for value in model.parameters()) == 897641
        model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules())
        before = state_digest(model.state_dict())
        assert before == metric['final_state_sha256']
        policy = protocol['seeds'][key]['calibration']
        assert policy == plan['per_seed'][key]['operating_point'] == baseline['seeds'][key]['operating_point']
        outputs = {}
        for name, c in cohorts.items():
            rows = copy.deepcopy(baseline['seeds'][key]['cohorts'][name]['rows'])
            x = torch.from_numpy(r.runner.clip(c['X']))
            logits = torch.cat([model(x[i:i + c['batch']]) for i in range(0, len(x), c['batch'])])
            assert logits.shape == (len(x), 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            path = output / f'seed{seed}_H_{name}_logits.npz'
            np.savez_compressed(path, id=np.asarray([row['id'] for row in rows]), y=np.asarray([row['y'] for row in rows]),
                logits=logits.numpy(), source_inputs_sha256=np.asarray(c['inputs_sha256']), raw500_array_sha256=np.asarray(c['raw500_sha256']))
            inference.append(dict(seed=seed, arm='H', cohort=name, n=len(rows), batch=c['batch'],
                path=relative(path), sha256=r.sha256(path), source_inputs_sha256=c['inputs_sha256'], raw500_array_sha256=c['raw500_sha256']))
            calibration.score_rows(rows, 'H', logits, policy['temperature'], policy['accept_threshold'], classes)
            outputs[name] = summarize(rows)
            for group, counts in baseline['seeds'][key]['cohorts'][name]['summaries'].items():
                assert all(outputs[name]['summaries'][group][arm] == counts[arm] for arm in ['B', 'D', 'G'])
        after = state_digest(model.state_dict())
        assert after == before == metric['final_state_sha256']
        decision = decide_seed(outputs)
        results[key] = dict(cohorts=outputs, decision=decision, operating_point=policy,
            initial_state_sha256=state_digest(initial), terminal_state_sha256=after,
            frozen_nonclassifier_state_exact=True, classifier_changed=True)
        print(json.dumps(dict(seed=seed, decision=decision)), flush=True)
        del model, initial
    assert len(inference) == 15 and all(entry['arm'] == 'H' for entry in inference)
    decision = aggregate({key: value['decision'] for key, value in results.items()})
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    result = dict(status='head_only_development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results, aggregate_decision=decision, new_neural_fits=3, new_calibrations=0,
        new_model_cohort_forwards=15, new_development_sessions=0, baseline_neural_forwards_repeated=False,
        native_decisions_use_development_only=True, test_readout_performed=False, policy_adopted=False, candidate_frozen=False,
        original_G_failure_preserved=True, original_G_decision=baseline['aggregate_decision'],
        original_G_seed_decisions={key: value['decision'] for key, value in baseline['seeds'].items()},
        original_D_failures_preserved=baseline['original_D_failures_preserved'],
        original_D_decisions=baseline['original_D_decisions'], baseline_cache_parity=parity,
        inference=inference, diagnostic_guards=design['diagnostic_guards'], evaluation_plan_sha256=r.sha256(plan_path),
        baseline_readout_sha256=r.sha256(paths['baseline_readout']), sources_sha256=sources,
        sources_unchanged_at_end=True, weights_and_buffers_unchanged_during_evaluation=True,
        limitations=design['interpretation_limits'] + ['No new independent samples: reuse observed32 old plus48 newer development connections.',
            'Native train rows in existing62 are fit diagnostics only; new28 training rows are not scored.',
            'Unknown source y=-1 remains an aggregate group; do not describe it as named-only FAR.'],
        total_seconds=time.perf_counter() - started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='head_only_decision_complete', completed_utc=result['completed_utc'],
        per_seed={key: value['decision'] for key, value in results.items()}, **decision,
        original_G_failure_preserved=True, readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

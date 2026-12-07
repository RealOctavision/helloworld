"""Read G against frozen B/D after fresh DEVELOPMENT admission and registration.

No training, calibration, capture, or new-training-input scoring. Old B/D values
are reused on exact ordered inputs; only the fresh48 requires B/D forwards.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import hashlib
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-04_native_oe_confirmation'))
import evaluate_confirmation as previous
import teacher_lab

r, calibration, prior = previous.r, previous.calibration, previous.prior
write, relative = calibration.write, calibration.relative
ARMS = ['B', 'D', 'G']
KNOWN = ['youtube', 'instagram', 'spotify', 'snapchat']
OUTSIDE = ['cloudflare', 'discord', 'python', 'bing']
MODES = ['fullpage', 'document_only']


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
        paired={name: {a + '_to_' + b: prior.paired(xs, a, b) for a, b in [('B', 'D'), ('B', 'G'), ('D', 'G')]}
            for name, xs in groups.items()})


def count_delta(rows, before='D', after='G'):
    a, b = [prior.count(rows, arm) for arm in [before, after]]
    return dict(n=len(rows), before=a, after=b,
        delta={key: b[key] - a[key] for key in
            ['argmax_correct', 'correct_accepts', 'wrong_accepts', 'unknown_accepts']})


def decide_seed(outputs):
    fresh = outputs['fresh_native']['rows']
    known = [row for row in fresh if row['y'] >= 0]
    outside = [row for row in fresh if row['y'] < 0]
    assert len(known) == len(outside) == 24
    value = count_delta(known)
    class_gains = {service: count_delta([row for row in known if row['service'] == service])['delta']['correct_accepts']
        for service in KNOWN}
    fresh_known = dict(**value, class_correct_accept_deltas=class_gains,
        gain_seed=value['delta']['correct_accepts'] >= 3 and sum(v > 0 for v in class_gains.values()) >= 2,
        no_correct_accept_decrease=value['delta']['correct_accepts'] >= 0,
        raw_not_lower=value['delta']['argmax_correct'] >= 0,
        wrong_known_not_higher=value['delta']['wrong_accepts'] <= 0)
    groups = dict(training_services=[row for row in outside if row['service'] != 'bing'],
        bing=[row for row in outside if row['service'] == 'bing'],
        fullpage=[row for row in outside if row['mode'] == 'fullpage'],
        document_only=[row for row in outside if row['mode'] == 'document_only'])
    assert [len(xs) for xs in groups.values()] == [18, 6, 12, 12]
    fresh_unknown = {name: count_delta(xs) for name, xs in groups.items()}
    source = {name: count_delta(outputs[name]['rows'], 'B', 'G') for name in ['202505', 'QUIC22_Week47']}
    assert all(x['before']['known'] == x['before']['unknown'] == 256 for x in source.values())
    old = {name: [row for row in outputs[name]['rows'] if row['split'] == 'development']
        for name in ['native', 'new_native']}
    existing_known = {name: count_delta([row for row in rows if row['y'] >= 0]) for name, rows in old.items()}
    assert [x['n'] for x in existing_known.values()] == [9, 9]
    existing_unknown = dict(
        old6=count_delta([row for row in old['native'] if row['y'] < 0]),
        new_OE6=count_delta([row for row in old['new_native'] if row['y'] < 0 and row['service'] != 'bing']),
        bing2=count_delta([row for row in old['new_native'] if row['y'] < 0 and row['service'] == 'bing']))
    assert [x['n'] for x in existing_unknown.values()] == [6, 6, 2]
    checks = dict(
        fresh_correct_accepts_not_lower=fresh_known['no_correct_accept_decrease'],
        fresh_raw_not_lower=fresh_known['raw_not_lower'],
        fresh_wrong_known_not_higher=fresh_known['wrong_known_not_higher'],
        fresh_unknown_no_increase=all(x['delta']['unknown_accepts'] <= 0 for x in fresh_unknown.values()),
        source_B_relative_correct_accept_loss_at_most_two=all(x['delta']['correct_accepts'] >= -2 for x in source.values()),
        source_B_relative_unknown_no_increase=all(x['delta']['unknown_accepts'] <= 0 for x in source.values()),
        existing_native_correct_accept_loss_at_most_one=all(x['delta']['correct_accepts'] >= -1 for x in existing_known.values()),
        existing_native_raw_loss_at_most_one=all(x['delta']['argmax_correct'] >= -1 for x in existing_known.values()),
        existing_native_unknown_no_increase=all(x['delta']['unknown_accepts'] <= 0 for x in existing_unknown.values()))
    return dict(fresh_known=fresh_known, fresh_unknown=fresh_unknown, source=source,
        existing_known=existing_known, existing_unknown=existing_unknown, checks=checks, passed=all(checks.values()))


def aggregate(decisions):
    assert set(decisions) == {'42', '43', '44'}
    gain_seeds = [seed for seed, value in decisions.items() if value['fresh_known']['gain_seed']]
    checks = dict(at_least_two_gain_seeds=len(gain_seeds) >= 2,
        every_seed_individual_guards_pass=all(value['passed'] for value in decisions.values()))
    return dict(gain_seeds=gain_seeds, checks=checks, progression_eligible=all(checks.values()),
        candidate_frozen=False, policy_adopted=False, test_readout_performed=False)


def fresh_metadata(manifest, plan, classes):
    assert manifest['status'] == 'complete' and manifest['input_count'] == 48
    assert manifest['all_registered_sessions_captured'] and manifest['registered_sessions'] == 49
    expected = {case['id']: case for case in plan['sessions']}
    assert len(expected) == len(plan['sessions']) == 49
    assert plan['expected_admitted_sessions'] == 48 and plan['decision_guards_unchanged']
    excluded = set(plan['excluded_capture_ids'])
    assert excluded == {'diversity_development_instagram_document_only_2'}
    assert {x['capture_id'] for x in manifest['excluded']} == excluded
    assert all(x['role'] == 'main_document' and x['reasons'] == ['no_unambiguous_successful_main_document'] for x in manifest['excluded'])
    rows = copy.deepcopy(manifest['rows'])
    assert len(rows) == len({row['id'] for row in rows}) == len({row['capture_id'] for row in rows}) == 48
    assert {row['capture_id'] for row in rows} == set(expected) - excluded
    for row in rows:
        case = expected[row['capture_id']]
        assert row['split'] == case['split'] == 'development'
        assert row['service'] == case['service'] and row['known'] == case['known']
        assert row['role'] == 'main_document' and row['workload'] == case['workload']
        assert case['mode'] in MODES and case['workload'] != 'video'
        assert row['native_exporter_prefix_exact'] and row['label_proof']['certificate_verified']
        assert row['y'] == (classes.index(row['service']) if row['known'] else -1)
        assert row['known'] == (row['service'] in KNOWN)
        row['mode'] = case['mode']
    counts = Counter((row['service'], row['mode']) for row in rows)
    assert counts == Counter({(service, mode): 3 for service in KNOWN + OUTSIDE for mode in MODES})
    return rows


def check_fresh():
    """Create a readiness receipt from actual completed artifacts; no model load."""
    draft_path = HERE / 'evaluation_plan.draft.json'
    draft = r.READ(draft_path)
    assert draft['status'] == 'draft_pending_training_and_fresh_development'
    paths = {key: ROOT / value for key, value in draft['paths'].items()}
    sources = dict(draft['sources_sha256'])
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path

    def read(path):
        digest = r.sha256(path)
        key = relative(path)
        assert key not in sources or sources[key] == digest, path
        sources[key] = digest
        return r.READ(path) if path.suffix == '.json' else calibration.load_npz(path)

    sources[relative(draft_path)] = r.sha256(draft_path)
    training, training_plan = read(paths['training_summary']), read(paths['training_plan'])
    assert training['status'] == 'complete' and set(training['seeds']) == {'42', '43', '44'}
    assert training['plan_sha256'] == r.sha256(paths['training_plan'])
    assert training['trainer_sha256'] == r.sha256(paths['trainer'])
    assert training_plan['sources_sha256'][relative(paths['design'])] == r.sha256(paths['design'])
    sources[relative(paths['trainer'])] = r.sha256(paths['trainer'])
    for seed in [42, 43, 44]:
        metric_path = ROOT / draft['per_seed'][str(seed)]['G_metrics']
        metric = read(metric_path)
        assert metric == training['seeds'][str(seed)]['arms']['G'] and metric['status'] == 'complete'
        assert metric['steps'] == 100 and metric['identity']['plan_sha256'] == training['plan_sha256']
        path = ROOT / metric['checkpoint_path']
        assert r.sha256(path) == metric['checkpoint_sha256']
        sources[relative(path)] = metric['checkpoint_sha256']
    train_ready = read(paths['training_readiness'])
    assert train_ready['status'] == 'ready_for_execution_registration'
    assert not any(train_ready['native_split_check']['collisions'].values())
    assert not any(train_ready['contradictory_training_inputs'].values())
    cohort_plan = read(paths['fresh_capture_plan'])
    assert cohort_plan['G_training_summary_sha256'] == r.sha256(paths['training_summary'])
    assert not cohort_plan['model_outputs_opened'] and cohort_plan['decision_guards_unchanged']
    for manifest_key, plan_key in [('fresh_capture_manifest','original_fresh_capture_plan'),
                                  ('replacement_capture_manifest','replacement_capture_plan')]:
        capture = read(paths[manifest_key])
        assert capture['status'] == 'capture_complete'
        assert capture['plan_sha256'] == r.sha256(paths[plan_key])
        assert datetime.fromisoformat(capture['started_utc']) >= datetime.fromisoformat(training['completed_utc'])
    assert cohort_plan['original_capture_plan_sha256'] == r.sha256(paths['original_fresh_capture_plan'])
    assert cohort_plan['replacement_capture_plan_sha256'] == r.sha256(paths['replacement_capture_plan'])
    classes = read(paths['protocol'])['class_order']
    groups = {}
    for name, manifest_key, input_key in [('train', 'training_pool_manifest', 'training_pool_inputs'),
            ('old', 'old_manifest', 'old_inputs'), ('new', 'new_manifest', 'new_inputs'),
            ('preflight', 'preflight_manifest', 'preflight_inputs'), ('fresh', 'fresh_manifest', 'fresh_inputs')]:
        manifest, data = read(paths[manifest_key]), read(paths[input_key])
        digest = manifest.get('inputs_sha256', manifest.get('native_pool_sha256'))
        assert digest == r.sha256(paths[input_key])
        rows = manifest['rows']
        assert data['X'].dtype == np.int32 and data['X'].shape == (len(rows), 3, 30)
        assert np.array_equal(data['y'], [row['y'] for row in rows])
        if name == 'fresh':
            capture_plan = read(paths['fresh_capture_plan'])
            assert manifest['plan_sha256'] == r.sha256(paths['fresh_capture_plan'])
            assert capture_plan['design_sha256'] == r.sha256(paths['design'])
            rows = fresh_metadata(manifest, capture_plan, classes)
            assert len(manifest['capture_receipts']) == 2
            for rel, digest in manifest['source_sha256'].items():
                assert r.sha256(ROOT/rel) == digest, rel
                assert rel not in sources or sources[rel] == digest, rel
                sources[rel] = digest
        if name in ['old', 'new']:
            indices = [i for i, row in enumerate(rows) if row['split'] == 'development']
            rows, raw = [rows[i] for i in indices], data['X'][indices]
        else:
            raw = data['X']
        if name == 'train':
            assert len(rows) == 58 and all(row['split'] == 'train' for row in rows)
            for value in training['seeds'].values():
                assert value['arms']['G']['identity']['native_pool_sha256'] == digest
        groups[name] = dict(rows=rows, raw=raw)
    groups['old_development'] = dict(rows=groups['old']['rows'] + groups['new']['rows'],
        raw=np.concatenate([groups['old']['raw'], groups['new']['raw']]))
    assert len(groups['old_development']['rows']) == 32 and len(groups['preflight']['rows']) == 4
    for name in ['train', 'old_development', 'preflight', 'fresh']:
        group = groups[name]
        group['hashes'] = dict(raw=[hashlib.sha256(np.ascontiguousarray(x, dtype='<i4').tobytes()).hexdigest() for x in group['raw']],
            normalized=[hashlib.sha256(np.ascontiguousarray(x, dtype='<f4').tobytes()).hexdigest()
                for x in r.runner.clip(group['raw'])])
    for name, approved in [('train', [x for x in train_ready['rows'] if x['split'] == 'train']),
            ('old_development', [x for x in train_ready['rows'] if x['split'] == 'development']),
            ('preflight', train_ready['excluded_preflight_rows'])]:
        lookup = {row['id']: row for row in approved}
        assert {row['id'] for row in groups[name]['rows']} == set(lookup)
        for i, row in enumerate(groups[name]['rows']):
            assert row['y'] == lookup[row['id']]['y']
            for field in ['raw', 'normalized']:
                assert groups[name]['hashes'][field][i] == lookup[row['id']][field + '_sha256']

    def collisions(left):
        a, b = groups[left], groups['fresh']
        result = dict(session=sorted({row['capture_id'] for row in a['rows']} & {row['capture_id'] for row in b['rows']}), raw=[], normalized=[])
        for field in ['raw', 'normalized']:
            lookup = {}
            for row, value in zip(a['rows'], a['hashes'][field]):
                lookup.setdefault(value, []).append(row['id'])
            for row, value in zip(b['rows'], b['hashes'][field]):
                if value in lookup:
                    result[field].append(dict(fresh_id=row['id'], other_ids=lookup[value], sha256=value))
        return result

    checks = {name: collisions(name) for name in ['train', 'old_development', 'preflight']}
    contradictory = {}
    for field in ['raw', 'normalized']:
        labels = {}
        for row, value in zip(groups['train']['rows'], groups['train']['hashes'][field]):
            labels.setdefault(value, set()).add(row['y'])
        contradictory[field] = [dict(sha256=value, labels=sorted(ys)) for value, ys in labels.items() if len(ys) > 1]
    passed = not any(values for check in checks.values() for values in check.values()) and not any(contradictory.values())
    receipt = dict(status='ready_for_fresh_development_evaluation' if passed else 'fresh_development_leakage_failed',
        completed_utc=datetime.now(timezone.utc).isoformat(), fresh_development_complete=True,
        fresh_manifest_sha256=r.sha256(paths['fresh_manifest']), fresh_inputs_sha256=r.sha256(paths['fresh_inputs']),
        training_summary_sha256=r.sha256(paths['training_summary']),
        counts=dict(training=58, old_development=32, preflight=4, fresh_development=48, fresh_known=24, fresh_outside=24),
        fresh_unique_inputs={field: len(set(values)) for field, values in groups['fresh']['hashes'].items()},
        train_development_collisions=checks['train'], old_development_fresh_collisions=checks['old_development'],
        preflight_fresh_collisions=checks['preflight'], contradictory_training_inputs=contradictory,
        preflight_reused_count=len(checks['preflight']['session']), fresh_mode_service_cells_complete=True,
        input_hashes={name: groups[name]['hashes'] for name in ['train', 'old_development', 'preflight', 'fresh']},
        model_loading_performed=False, inference_performed=False, test_readout_performed=False, sources_sha256=sources)
    write(paths['fresh_readiness'], receipt)
    print(json.dumps(dict(status=receipt['status'], counts=receipt['counts'], path=relative(paths['fresh_readiness']))), flush=True)


def main():
    started = time.perf_counter()
    plan_path = HERE / 'evaluation_plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_model_readout' and plan['seeds'] == [42, 43, 44]
    assert not plan['pending_paths'] and not plan['inference_performed_before_registration']
    paths = {key: ROOT / value for key, value in plan['paths'].items()}
    sources = dict(plan['sources_sha256'])

    def verify(path, digest=None):
        key = relative(path)
        assert key in sources, f'Unregistered evaluation dependency: {key}'
        actual = r.sha256(path)
        assert actual == sources[key] and (digest is None or actual == digest), path
        return actual

    for name, digest in sources.items():
        assert r.sha256(ROOT / name) == digest, name
    assert all(relative(path) in sources for path in paths.values())
    assert paths['evaluator'].resolve() == Path(__file__).resolve()
    design, protocol, baseline, ready, training = [r.READ(paths[key]) for key in
        ['design', 'protocol', 'baseline_readout', 'fresh_readiness', 'training_summary']]
    assert design['decision_guards'] == plan['decision_guards']
    assert baseline['status'] == 'native_OE_seed_confirmation_complete'
    assert not baseline['test_readout_performed'] and not baseline['all_three_seeds_passed']
    assert training['status'] == 'complete' and set(training['seeds']) == {'42', '43', '44'}
    assert training['plan_sha256'] == verify(paths['training_plan'])
    assert training['trainer_sha256'] == verify(paths['trainer'])
    assert ready['status'] == 'ready_for_fresh_development_evaluation'
    assert ready['fresh_development_complete'] and not ready['test_readout_performed']
    assert ready['fresh_manifest_sha256'] == verify(paths['fresh_manifest'])
    assert ready['fresh_inputs_sha256'] == verify(paths['fresh_inputs'])
    assert ready['training_summary_sha256'] == verify(paths['training_summary'])
    assert not any(ready['train_development_collisions'].values())
    assert not any(ready['contradictory_training_inputs'].values())
    assert not any(ready['old_development_fresh_collisions'].values())
    assert not any(ready['preflight_fresh_collisions'].values())
    assert ready['preflight_reused_count'] == 0
    assert ready['fresh_mode_service_cells_complete'] and not ready['inference_performed']
    for path, digest in ready['sources_sha256'].items():
        verify(ROOT / path, digest)
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    cohorts = {}
    for name, prefix, n in [('native', 'old', 33), ('new_native', 'new', 29), ('fresh_native', 'fresh', 48)]:
        manifest = r.READ(paths[prefix + '_manifest'])
        data = calibration.load_npz(paths[prefix + '_inputs'])
        verify(paths[prefix + '_inputs'], manifest['inputs_sha256'])
        assert manifest['class_order'] == classes and data['X'].shape == (n, 3, 30) and data['X'].dtype == np.int32
        assert np.array_equal(data['y'], [row['y'] for row in manifest['rows']])
        rows = fresh_metadata(manifest, r.READ(paths['fresh_capture_plan']), classes) if name == 'fresh_native' else manifest['rows']
        cohorts[name] = dict(X=data['X'], rows=rows, batch=1)
    for name in ['202505', 'QUIC22_Week47']:
        data = calibration.load_npz(paths[name + '_inputs'])
        assert len(data['y']) == 512 and (data['y'] < 0).sum() == 256
        rows = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference') for i, y in zip(data['id'], data['y'])]
        cohorts[name] = dict(X=r.cropped(data['X'], 500), rows=rows, batch=64)
    metrics = {}
    for seed in plan['seeds']:
        key = str(seed)
        metrics[key] = {}
        for arm in ARMS:
            path = ROOT / plan['per_seed'][key][arm + '_metrics']
            verify(path)
            metric = r.READ(path)
            verify(ROOT / metric['checkpoint_path'], metric['checkpoint_sha256'])
            assert metric['status'] == 'complete' and metric['steps'] == 100
            assert metric['bn_buffers_unchanged'] and metric['finite_state'] and metric['trainable_parameters'] == 897641
            if arm == 'G':
                assert metric == training['seeds'][key]['arms']['G']
                assert metric['identity']['plan_sha256'] == r.sha256(paths['training_plan'])
                assert metric['identity']['trainer_sha256'] == r.sha256(paths['trainer'])
                assert (ROOT / metric['checkpoint_path']).resolve() == (HERE / f'runs/seed{seed}/last.pt').resolve()
            else:
                assert metric['checkpoint_sha256'] == baseline['sources_sha256'][metric['checkpoint_path']]
            metrics[key][arm] = metric
        assert metrics[key]['G']['initial_state_sha256'] == metrics[key]['D']['initial_state_sha256']
        policy = protocol['seeds'][key]['calibration']
        assert policy == baseline['seeds'][key]['operating_point'] == plan['per_seed'][key]['operating_point']
        for name, cohort in cohorts.items():
            if name == 'fresh_native':
                continue
            previous_rows = baseline['seeds'][key]['cohorts'][name]['rows']
            assert cohort['rows'] == [{k: v for k, v in row.items() if k != 'models'} for row in previous_rows]
    output = HERE / plan['output_dir']
    output.mkdir(exist_ok=False)
    results, inference = {}, []
    for seed in plan['seeds']:
        key = str(seed)
        policy = protocol['seeds'][key]['calibration']
        outputs = {}
        for name, c in cohorts.items():
            rows = copy.deepcopy(c['rows'])
            for i, row in enumerate(rows):
                row['models'] = {} if name == 'fresh_native' else {
                    arm: copy.deepcopy(baseline['seeds'][key]['cohorts'][name]['rows'][i]['models'][arm]) for arm in ['B', 'D']}
            outputs[name] = dict(rows=rows)
        for arm in ARMS:
            metric = metrics[key][arm]
            model = teacher_lab.make_model(metric['config'])
            model.load_state_dict(torch.load(ROOT / metric['checkpoint_path'], map_location='cpu', weights_only=True), strict=True)
            model.eval().requires_grad_(False)
            before = calibration.parameter_digest(model)
            for name in (list(cohorts) if arm == 'G' else ['fresh_native']):
                c = cohorts[name]
                x = torch.from_numpy(r.runner.clip(c['X']))
                logits = torch.cat([model(x[i:i + c['batch']]) for i in range(0, len(x), c['batch'])])
                assert logits.shape == (len(x), 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
                rows = outputs[name]['rows']
                target = output / f'seed{seed}_{arm}_{name}_logits.npz'
                np.savez_compressed(target, id=np.asarray([row['id'] for row in rows]), y=np.asarray([row['y'] for row in rows]), logits=logits.numpy())
                inference.append(dict(seed=seed, arm=arm, cohort=name, n=len(rows), batch=c['batch'],
                    path=relative(target), sha256=r.sha256(target)))
                calibration.score_rows(rows, arm, logits, policy['temperature'], policy['accept_threshold'], classes)
            assert calibration.parameter_digest(model) == before
            del model
        outputs = {name: summarize(value['rows']) for name, value in outputs.items()}
        for name in cohorts:
            if name == 'fresh_native':
                continue
            saved = baseline['seeds'][key]['cohorts'][name]
            for group, counts in saved['summaries'].items():
                assert all(outputs[name]['summaries'][group][arm] == counts[arm] for arm in ['B', 'D'])
        decision = decide_seed(outputs)
        results[key] = dict(cohorts=outputs, decision=decision, operating_point=policy)
        print(json.dumps(dict(seed=seed, decision=decision)), flush=True)
    decision = aggregate({key: value['decision'] for key, value in results.items()})
    for name, digest in sources.items():
        assert r.sha256(ROOT / name) == digest, name
    result = dict(status='native_diversity_development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results, aggregate_decision=decision, original_D_failures_preserved=True,
        original_D_decisions={key: value['decision'] for key, value in baseline['seeds'].items()},
        new_neural_fits=3, new_calibrations=0, new_development_sessions=48,
        fresh_known_sessions=24, fresh_outside_sessions=24, new_training_rows_scored=0,
        test_readout_performed=False, policy_adopted=False, candidate_frozen=False,
        old_baseline_neural_forwards_repeated=False, inference=inference,
        decision_guards=design['decision_guards'], evaluation_plan_sha256=r.sha256(plan_path),
        sources_sha256=sources, sources_unchanged_at_end=True, weights_and_buffers_unchanged_during_evaluation=True,
        limitations=design['limitations'] + ['Fresh DEVELOPMENT is used for progression; it is not the untouched final test.',
            'Unknown y=-1 source pools are aggregate outside groups, not named-only false-accept rates.',
            'Existing training rows appear only as fit diagnostics; all native decision guards use development rows.',
            'Fresh cohort used49 capture attempts: one migrating/ambiguous-tuple session excluded, one same-condition replacement registered before scoring;48admitted. Migration handling is not validated.'],
        total_seconds=time.perf_counter() - started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='native_diversity_decision_complete', completed_utc=result['completed_utc'],
        per_seed={key: value['decision'] for key, value in results.items()}, **decision,
        readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-fresh', action='store_true', help='Validate actual completed fresh inputs, without loading models')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        check_fresh() if args.check_fresh else main()

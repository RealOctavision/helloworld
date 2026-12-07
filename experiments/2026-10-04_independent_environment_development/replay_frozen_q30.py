"""Replay the existing q30 policy from completed O JSON outputs; no model code."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
READ = lambda path: json.loads(Path(path).read_text())
SHA = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
NOW = lambda: datetime.now(timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def replay_row(row, policy, classes):
    a, temporal = row['models']['A_original'], row['models']['T_temporal']
    score = a['entropy_score']
    assert math.isfinite(score) and 0 <= score <= 1
    assert policy['accept_operator'] == '>=' and policy['handoff_operator'] == '<='
    accepted = score >= policy['accept_threshold']
    route = accepted and score <= policy['handoff_threshold']
    assert a['accepted'] == accepted
    assert a['prediction_index'] == (a['argmax_index'] if accepted else -1)
    assert all(0 <= output['argmax_index'] < len(classes) for output in [a, temporal])
    chosen = temporal['argmax_index'] if route else a['argmax_index']
    final = chosen if accepted else -1
    result = {key: copy.deepcopy(value) for key, value in row.items() if key != 'models'}
    result['models'] = dict(A_original=copy.deepcopy(a), q30=dict(argmax_index=chosen,
        argmax=classes[chosen], accepted=accepted, prediction_index=final,
        prediction=classes[final] if accepted else 'REJECT', entropy_score=score,
        acceptance_score_owner='A_original', chosen_predictor='T_temporal' if route else 'A_original'))
    result['potential_T_route'] = route
    result['prediction_changed'] = a['prediction_index'] != final
    return result


def count(rows, arm):
    known = [row for row in rows if row['y'] >= 0]
    outside = [row for row in rows if row['y'] < 0]
    result = dict(n=len(rows), known=len(known), unknown=len(outside),
        argmax_correct=sum(row['models'][arm]['argmax_index'] == row['y'] for row in known),
        correct_accepts=sum(row['models'][arm]['prediction_index'] == row['y'] for row in known),
        wrong_accepts=sum(row['models'][arm]['prediction_index'] >= 0 and row['models'][arm]['prediction_index'] != row['y'] for row in known),
        known_rejections=sum(row['models'][arm]['prediction_index'] < 0 for row in known),
        unknown_accepts=sum(row['models'][arm]['prediction_index'] >= 0 for row in outside),
        unknown_rejections=sum(row['models'][arm]['prediction_index'] < 0 for row in outside))
    result['argmax_incorrect'] = result['known'] - result['argmax_correct']
    assert result['correct_accepts'] + result['wrong_accepts'] + result['known_rejections'] == result['known']
    return result


def summarize(rows):
    before, after = count(rows, 'A_original'), count(rows, 'q30')
    assert all(row['models']['A_original']['accepted'] == row['models']['q30']['accepted'] for row in rows)
    assert all(before[key] == after[key] for key in ['known_rejections', 'unknown_accepts', 'unknown_rejections'])
    ids = dict(correct_accept_gains=[], correct_accept_losses=[], changed_predictions=[], potential_T_routes=[])
    for row in rows:
        if row['potential_T_route']:
            ids['potential_T_routes'].append(row['id'])
        if row['prediction_changed']:
            ids['changed_predictions'].append(row['id'])
        if row['y'] >= 0:
            a = row['models']['A_original']['prediction_index'] == row['y']
            b = row['models']['q30']['prediction_index'] == row['y']
            if b and not a:
                ids['correct_accept_gains'].append(row['id'])
            if a and not b:
                ids['correct_accept_losses'].append(row['id'])
    accepted = before['correct_accepts'] + before['wrong_accepts'] + before['unknown_accepts']
    routes = len(ids['potential_T_routes'])
    return dict(A_original=before, q30=after, delta={key: after[key] - before[key] for key in before},
        paired_counts={key: len(value) for key, value in ids.items()}, paired_ids=ids,
        identical_acceptance_masks=True, potential_T_route_count=routes,
        potential_T_route_fraction_of_admitted=routes / len(rows) if rows else None,
        potential_T_route_fraction_of_accepted=routes / accepted if accepted else None,
        route_count_semantics='Counterfactual calls under the fixed policy, not actual runtime calls or a measured speedup')


def main(plan_path):
    plan = READ(plan_path)
    assert plan['status'] == 'registered_before_O_model_scores'
    assert plan['seeds'] == [42, 43, 44] and plan['primary_seed'] == 42 and plan['sensitivity_seeds'] == [43, 44]
    assert not plan['result_dependent_execution_condition'] and not plan['score_selection']
    for relative, digest in plan['sources_sha256'].items():
        assert SHA(ROOT / relative) == digest, relative
    assert (ROOT / plan['paths']['replayer']).resolve() == Path(__file__).resolve()
    protocol, design = READ(ROOT / plan['paths']['protocol']), READ(ROOT / plan['paths']['O_design'])
    dynamic_paths = {key: ROOT / plan['paths'][key] for key in ['O_readout', 'O_evaluation_plan', 'O_input_manifest', 'O_admission']}
    assert all(path.is_file() for path in dynamic_paths.values()), 'Wait for the complete O readout and frozen admission'
    pinned = {str(path.relative_to(ROOT)): SHA(path) for path in dynamic_paths.values()}
    source, evaluation, manifest, admission = [READ(dynamic_paths[key]) for key in
        ['O_readout', 'O_evaluation_plan', 'O_input_manifest', 'O_admission']]
    assert source['status'] == 'independent_environment_development_readout_complete'
    assert evaluation['status'] == 'registered_before_model_readout'
    assert datetime.fromisoformat(plan['registered_utc']) <= datetime.fromisoformat(evaluation['registered_utc'])
    assert datetime.fromisoformat(evaluation['registered_utc']) <= datetime.fromisoformat(source['completed_utc'])
    assert source['evaluation_plan_sha256'] == SHA(dynamic_paths['O_evaluation_plan'])
    assert source['admission_sha256'] == SHA(dynamic_paths['O_input_manifest'])
    assert evaluation['sources_sha256'][plan['paths']['O_evaluator']] == plan['sources_sha256'][plan['paths']['O_evaluator']]
    assert source['sources_unchanged_at_end'] and source['weights_and_buffers_unchanged']
    assert manifest == admission and manifest['status'] == 'cloud_development_admission_frozen'
    assert manifest['admission_frozen_before_model_scores'] and source['registered_sessions'] == manifest['registered_sessions'] == 48
    assert source['admitted_sessions'] == manifest['input_count'] and 0 < manifest['input_count'] <= 48
    assert source['cohort_status'] == manifest['cohort_status'] and source['full_cohort_complete'] == manifest['full_cohort_complete']
    assert source['cells'] == manifest['cells'] and source['missing_or_failed_sessions'] == manifest['missing_or_failed_sessions']
    classes = protocol['class_order']
    assert source['class_order'] == manifest['class_order'] == classes
    assert plan['policies'] == {str(seed): protocol['seeds'][str(seed)]['calibration'] for seed in plan['seeds']}
    assert plan['frozen_q30_definition'] == protocol['policies']['q30']
    output = HERE / 'q30_replay_readout.json'
    register_path = HERE / 'q30_replay_input_register.json'
    assert not output.exists() and not register_path.exists(), 'Replay outputs already exist; no overwrite or repeat'
    write(register_path, dict(status='registered_before_saved_output_replay', registered_utc=NOW(),
        plan_sha256=SHA(plan_path), replayer_sha256=SHA(Path(__file__)), dynamic_sources_sha256=pinned,
        admitted_input_ids=[row['id'] for row in manifest['rows']], admitted_sessions=manifest['input_count'],
        registered_sessions=48, cohort_status=manifest['cohort_status'], new_model_forwards=0))
    results = {}
    for seed in plan['seeds']:
        key, policy = str(seed), plan['policies'][str(seed)]
        candidate = source['seeds'][key]
        assert candidate['operating_point'] == policy
        for arm, original in [('A_original', 'original'), ('T_temporal', 'temporal')]:
            identity = candidate['model_identity'][arm]
            assert identity['candidate']['checkpoint_sha256'] == protocol['seeds'][key]['models'][original]['checkpoint_sha256']
            assert identity['weights_and_buffers_unchanged']
        assert [row['id'] for row in candidate['rows']] == [row['id'] for row in manifest['rows']]
        for row, admitted in zip(candidate['rows'], manifest['rows']):
            assert all(row[field] == admitted[field] for field in ['capture_id', 'y', 'service', 'mode', 'split', 'input_sha256'])
        rows = [replay_row(row, policy, classes) for row in candidate['rows']]
        assert count(rows, 'A_original') == candidate['summaries']['all']['A_original']
        groups = dict(all=rows, known=[row for row in rows if row['y'] >= 0], outside=[row for row in rows if row['y'] < 0])
        for field, values in [('service', design['allocation']['services']), ('mode', design['allocation']['modes'])]:
            for value in values:
                groups[field + '=' + value] = [row for row in rows if row[field] == value]
        for service in design['allocation']['services']:
            for mode in design['allocation']['modes']:
                groups[service + '/' + mode] = [row for row in rows if row['service'] == service and row['mode'] == mode]
        results[key] = dict(role='primary' if seed == 42 else 'sensitivity', policy=policy, rows=rows,
            summaries={name: summarize(selected) for name, selected in groups.items()})
    for relative, digest in {**plan['sources_sha256'], **pinned}.items():
        assert SHA(ROOT / relative) == digest, relative
    result = dict(status='frozen_q30_saved_output_replay_complete', completed_utc=NOW(),
        plan_sha256=SHA(plan_path), input_register_sha256=SHA(register_path), replayer_sha256=SHA(Path(__file__)),
        source_readout_sha256=SHA(dynamic_paths['O_readout']), seeds=results,
        registered_sessions=48, admitted_sessions=manifest['input_count'], cohort_status=manifest['cohort_status'],
        full_cohort_complete=manifest['full_cohort_complete'], cells=manifest['cells'],
        missing_or_failed_sessions=manifest['missing_or_failed_sessions'],
        new_model_forwards=0, new_fits=0, new_calibrations=0, new_capture_sessions=0,
        actual_runtime_T_calls=0, runtime_calls_measured=False, latency_measured=False, speedup_claim=False,
        quality_pass_not_defined=True, candidate_selected=False, policy_adopted=False, final_test_opened=False,
        student_comparison_performed=False, prior_K_L_M_failures_preserved=True,
        no_scores_selected_or_thresholds_swept=True, sources_unchanged=True,
        interpretation='Separate fixed-policy supplement to O. Unknown acceptance and rejection are identical to A by construction; only accepted-row predictions can change. Three model seeds do not multiply independent sessions.')
    write(output, result)
    print(json.dumps(dict(status=result['status'], output=str(output), sha256=SHA(output), new_model_forwards=0)))


def self_check():
    classes = ['a', 'b']
    policy = dict(accept_threshold=.4, handoff_threshold=.8, accept_operator='>=', handoff_operator='<=')
    cases = [(.39, 0, 0, 1), (.4, 0, 1, 0), (.8, 1, 1, 0), (.81, 0, 0, 1), (.5, -1, 0, 1)]
    rows = []
    for i, (score, y, a, t) in enumerate(cases):
        accepted = score >= .4
        row = dict(id=str(i), y=y, models=dict(A_original=dict(entropy_score=score, argmax_index=a,
            accepted=accepted, prediction_index=a if accepted else -1), T_temporal=dict(argmax_index=t)))
        rows.append(replay_row(row, policy, classes))
    result = summarize(rows)
    assert [row['potential_T_route'] for row in rows] == [False, True, True, False, True]
    assert result['paired_counts']['correct_accept_gains'] == result['paired_counts']['correct_accept_losses'] == 1
    assert result['A_original']['unknown_accepts'] == result['q30']['unknown_accepts'] == 1
    print('SELF_CHECK_PASS: inclusive gate/handoff, unchanged masks, paired gain/loss; synthetic JSON only.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--execute', action='store_true', help='Only after the complete O readout is authorized')
    action.add_argument('--self-check', action='store_true')
    parser.add_argument('--plan', type=Path, default=HERE / 'q30_replay_plan.json')
    args = parser.parse_args()
    self_check() if args.self_check else main(args.plan.resolve())

"""Frozen A/B/T/K/L/M known-retention readout on admitted R sessions; no fits."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / '2026-10-04_full_source_oe_head'))
import evaluate_full_source_oe_head as previous

r, calibration, prior, head = previous.r, previous.calibration, previous.prior, previous.head
write, relative, array_sha = previous.write, previous.relative, previous.array_sha
GROUPS = ['source_known_native_unadapted', 'native_adapted_control']
PRIOR_DECISIONS = {
    'K': 'experiments/2026-10-04_frozen_head_consistency/decision.json',
    'L': 'experiments/2026-10-04_full_source_head/decision.json',
    'M': 'experiments/2026-10-04_full_source_oe_head/decision.json',
    'P': 'experiments/2026-10-04_frozen_head_recalibration/decision.json',
}
ARMS = ['A_original', 'B_source_continuation', 'T_temporal', 'K', 'L', 'M']


def count(rows, arm):
    assert all(row['y'] >= 0 for row in rows), 'R is known-only'
    result = {key: value for key, value in prior.count(rows, arm).items()
              if key not in ['unknown', 'unknown_accepts', 'unknown_rejections']}
    result['argmax_incorrect'] = result['known'] - result['argmax_correct']
    result['correct_argmax_rejected'] = sum(row['models'][arm]['argmax_index'] == row['y']
        and row['models'][arm]['prediction_index'] < 0 for row in rows)
    return result


def paired_sessions(rows, before, after):
    transitions = {name: [] for name in ['correct_to_correct', 'correct_to_incorrect',
        'incorrect_to_correct', 'incorrect_to_incorrect']}
    final = {name: [] for name in ['correct_accept_gains', 'correct_accept_losses']}
    sessions = []
    for row in rows:
        a, b = row['models'][before], row['models'][after]
        old, new = a['argmax_index'] == row['y'], b['argmax_index'] == row['y']
        transition = ('correct' if old else 'incorrect') + '_to_' + ('correct' if new else 'incorrect')
        transitions[transition].append(row['capture_id'])
        old_final, new_final = a['prediction_index'] == row['y'], b['prediction_index'] == row['y']
        if new_final and not old_final:
            final['correct_accept_gains'].append(row['capture_id'])
        if old_final and not new_final:
            final['correct_accept_losses'].append(row['capture_id'])
        sessions.append(dict(id=row['id'], capture_id=row['capture_id'], y=row['y'],
            service=row['service'], mode=row['mode'], adaptation_group=row['adaptation_group'],
            raw_correct_transition=transition, before_argmax=a['argmax_index'], after_argmax=b['argmax_index'],
            before_prediction=a['prediction_index'], after_prediction=b['prediction_index'],
            before_accepted=a['accepted'], after_accepted=b['accepted']))
    return dict(raw_correct_transitions={name: dict(n=len(ids), capture_ids=ids) for name, ids in transitions.items()},
        final_accept_changes={name: dict(n=len(ids), capture_ids=ids) for name, ids in final.items()}, sessions=sessions)


def summarize(rows, design):
    selectors = {'all': lambda row: True, 'known': lambda row: row['known']}
    for field, values in [('service', design['allocation']['services']), ('mode', design['allocation']['modes']),
                          ('adaptation_group', GROUPS)]:
        for value in values:
            selectors[field + '=' + value] = lambda row, f=field, v=value: row[f] == v
    for service in design['allocation']['services']:
        for mode in design['allocation']['modes']:
            selectors[service + '/' + mode] = lambda row, s=service, m=mode: row['service'] == s and row['mode'] == m
    result = dict(summaries={}, paired={}, denominators={})
    for name, select in selectors.items():
        selected = [row for row in rows if select(row)]
        registered = [row for row in design['sessions'] if select(row)]
        admitted_ids = {row['capture_id'] for row in selected}
        result['denominators'][name] = dict(registered_sessions=len(registered), admitted_sessions=len(selected),
            missing_sessions=len(registered)-len(selected),
            missing_capture_ids=[row['id'] for row in registered if row['id'] not in admitted_ids])
        counts = {arm: count(selected, arm) for arm in ARMS}
        result['summaries'][name] = counts
        result['paired'][name] = {}
        for before in ['A_original', 'B_source_continuation']:
            for after in ARMS:
                if before == after:
                    continue
                a, b = counts[before], counts[after]
                result['paired'][name][before + '_to_' + after] = dict(before=a, after=b,
                    delta={key: b[key]-a[key] for key in a}, **paired_sessions(selected, before, after))
    return result


def read_design(design_sha):
    assert len(design_sha) == 64 and all(c in '0123456789abcdef' for c in design_sha)
    assert r.sha256(HERE / 'design.json') == design_sha
    design = r.READ(HERE / 'design.json')
    assert design['status'] == 'registered_before_any_R_capture_or_score'
    assert len(design['sessions']) == 24 and design['allocation']['known_sessions'] == 24
    assert design['allocation']['outside_sessions'] == 0
    assert {row['adaptation_group'] for row in design['sessions']} == set(GROUPS)
    assert all(row['known'] and row['split'] == 'development' for row in design['sessions'])
    assert design['fixed_comparison']['candidate_order'] == ARMS
    return design


def prepare_plan(design_sha):
    design = read_design(design_sha)
    paths = dict(design=relative(HERE / 'design.json'), evaluator=relative(Path(__file__)),
        preparer=relative(HERE / 'prepare_cloud_development.py'),
        input_manifest=relative(HERE / 'admitted_data/input_manifest.json'), inputs=relative(HERE / 'admitted_data/inputs.npz'),
        admission=relative(HERE / 'admission.json'), protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        original_fit_summary='experiments/2026-10-04_frozen_feature_fit/runs/summary.json')
    protocol = r.READ(ROOT / paths['protocol'])
    sources = dict(design['sources_sha256'])
    pending = []
    def add(path):
        if not (ROOT / path).is_file():
            pending.append(path)
            return
        digest = r.sha256(ROOT / path)
        assert path not in sources or sources[path] == digest, path
        sources[path] = digest
    for path in list(sources) + list(paths.values()) + list(PRIOR_DECISIONS.values()):
        add(path)
    configs = {}
    for seed in design['fixed_comparison']['seeds']:
        key = str(seed)
        model = protocol['seeds'][key]['models']
        b_checkpoint = ROOT / design['fixed_comparison']['candidates'][key]['B_source_continuation']['checkpoint_path']
        configs[key] = dict(A_original=dict(path=model['original']['config_source'], field=None),
            T_temporal=dict(path=model['temporal']['config_source'], field=None),
            B_source_continuation=dict(path=relative(b_checkpoint.parent / 'metrics.json'), field='config'))
        for value in configs[key].values():
            add(value['path'])
    manifest_path = ROOT / paths['input_manifest']
    input_count, ids, cohort_status = None, None, 'pending_admission'
    if manifest_path.is_file():
        manifest = r.READ(manifest_path)
        assert manifest['status'] == 'cloud_development_admission_frozen' and manifest['admission_frozen_before_model_scores']
        assert manifest['design_sha256'] == design_sha and manifest['registered_sessions'] == 24
        input_count, ids, cohort_status = manifest['input_count'], [row['id'] for row in manifest['rows']], manifest['cohort_status']
        assert input_count > 0, 'No admitted inputs: record collection outcome without model scoring'
        for path, digest in manifest['source_sha256'].items():
            assert r.sha256(ROOT / path) == digest, path
            sources[path] = digest
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_file() and path.suffix == '.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:
                add(relative(path))
    plan = dict(status='draft_ready_for_evaluation_registration' if not pending else 'draft_pending_admission',
        design_sha256=design_sha, created_utc=datetime.now(timezone.utc).isoformat(),
        prior_negative_context_paths=PRIOR_DECISIONS, stage=design['stage'], seeds=design['fixed_comparison']['seeds'], arms=ARMS,
        paths=paths, model_configs=configs, candidates=design['fixed_comparison']['candidates'],
        input_count=input_count, input_ids=ids, cohort_status=cohort_status, output_dir='runs/evaluation',
        pending_paths=sorted(set(pending)), sources_sha256=dict(sorted(sources.items())),
        runtime=dict(device='cpu', dtype='float32', terminal_head_storage_dtype='float64', threads=1,
            interop_threads=1, deterministic=True, nnpack=False, native_batch=1),
        inference_performed_before_registration=False, planned_candidate_seed_readouts=18,
        new_fits=0, new_calibrations=0, new_capture_sessions=0, final_test_opened=False, policy_adopted=False,
        registration_requirements=['Freeze all admitted inputs and failed-session denominators first; regenerate this draft after admission.',
            'Copy to evaluation_plan.json with status registered_before_model_readout and registered_utc before scoring.',
            'Run every declared candidate/seed on the identical admitted rows once; never score N/Q preflights or tune gates.',
            'Partial admission remains a partial-cohort diagnostic, regardless of model outcomes.'])
    write(HERE / 'evaluation_plan.draft.json', plan)
    print(json.dumps(dict(status=plan['status'], pending_paths=plan['pending_paths'], input_count=input_count,
        evaluator_sha256=r.sha256(Path(__file__)), draft_sha256=r.sha256(HERE / 'evaluation_plan.draft.json'))))


def main(design_sha):
    started = time.perf_counter()
    plan_path = HERE / 'evaluation_plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_model_readout' and not plan['pending_paths']
    assert plan['seeds'] == [42, 43, 44] and plan['arms'] == ARMS and not plan['inference_performed_before_registration']
    sources = plan['sources_sha256']
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    paths = {key: ROOT / value for key, value in plan['paths'].items()}
    assert all(relative(path) in sources for path in paths.values())
    assert paths['evaluator'].resolve() == Path(__file__).resolve()
    assert r.sha256(paths['design']) == design_sha == plan['design_sha256']
    design = read_design(design_sha)
    protocol, manifest, initial_fit = [r.READ(paths[key]) for key in
        ['protocol', 'input_manifest', 'original_fit_summary']]
    assert plan['prior_negative_context_paths'] == PRIOR_DECISIONS
    prior_context = {}
    for arm, path in PRIOR_DECISIONS.items():
        assert path in sources
        decision = r.READ(ROOT / path)
        negative_field = 'all_declared_count_checks_pass' if arm == 'P' else 'diagnostic_success'
        assert decision[negative_field] is False and decision['policy_adopted'] is False
        prior_context[arm] = dict(path=path, sha256=sources[path], negative_field=negative_field,
            negative_result_preserved=True, context_only_not_scored_in_R=True)
    assert design['fixed_comparison']['candidate_order'] == ARMS
    assert design['fixed_comparison']['candidates'] == plan['candidates']
    assert manifest == r.READ(paths['admission']) and manifest['status'] == 'cloud_development_admission_frozen'
    assert manifest['design_sha256'] == design_sha
    assert manifest['admission_frozen_before_model_scores'] and not manifest['model_inference_performed']
    assert manifest['new_model_forwards'] == 0 and manifest['registered_sessions'] == 24
    assert datetime.fromisoformat(design['registered_utc']) <= datetime.fromisoformat(manifest['completed_utc'])
    assert datetime.fromisoformat(manifest['completed_utc']) <= datetime.fromisoformat(plan['registered_utc']) <= datetime.now(timezone.utc)
    assert manifest['cohort_status'] == plan['cohort_status']
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    head.expanded.teacher_lab.legacy.CLASSES = classes
    assert len(classes) == 20
    assert manifest['class_order'] == classes and r.sha256(paths['inputs']) == manifest['inputs_sha256']
    for path, digest in manifest['source_sha256'].items():
        assert sources[path] == digest and r.sha256(ROOT / path) == digest
    data = calibration.load_npz(paths['inputs'])
    raw, labels, rows = data['X'], data['y'], manifest['rows']
    n = len(rows)
    assert 0 < n <= 24 and n == manifest['input_count'] == plan['input_count']
    assert raw.dtype == np.int32 and raw.shape == (n, 3, 30) and np.array_equal(labels, [row['y'] for row in rows])
    assert array_sha(raw) == manifest['raw500_array_sha256'] and [row['id'] for row in rows] == plan['input_ids']
    assert len({row['capture_id'] for row in rows}) == n and len(set(plan['input_ids'])) == n
    assert (labels >= 0).all() and all(row['known'] for row in rows)
    by_id = {row['id']: row for row in design['sessions']}
    for i, row in enumerate(rows):
        case = by_id[row['capture_id']]
        assert row['split'] == 'development' and row['capture_id'].startswith('R_development_')
        assert row['role'] == 'main_document' and all(row[key] == case[key] for key in ['service', 'known', 'mode', 'repetition', 'order', 'adaptation_group'])
        assert not row['model_scored'] and row['y'] == (classes.index(row['service']) if row['known'] else -1)
        assert r.sha256(ROOT / row['source_npy']) == row['input_sha256']
        assert np.array_equal(raw[i], np.load(ROOT / row['source_npy'], allow_pickle=False))
    assert manifest['full_cohort_complete'] == (n == 24 and all(cell['admitted'] == 3 for cell in manifest['cells'].values()))
    assert all(manifest['preflight_leakage_check'][field] for field in
        ['capture_session_ids_disjoint', 'original_pcaps_disjoint', 'no_preflight_substitution'])
    assert manifest['tensor_collision_diagnostic']['used_for_exclusion'] is False
    assert manifest['preflight_leakage_check']['N_sessions'] == 8 and manifest['preflight_leakage_check']['Q_sessions'] == 6
    assert manifest['admitted_outside_sessions'] == manifest['registered_outside_sessions'] == 0
    x = torch.from_numpy(r.runner.clip(raw))  # Native input is already cropped using raw timestamps.
    output = HERE / plan['output_dir']
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    identity_path = output / 'frozen_input_identity.json'
    write(identity_path, dict(status='frozen_before_any_R_model_load_or_forward', frozen_utc=datetime.now(timezone.utc).isoformat(),
        design_sha256=design_sha, evaluation_plan_sha256=r.sha256(plan_path), evaluator_sha256=r.sha256(Path(__file__)),
        admission_sha256=r.sha256(paths['admission']), inputs_sha256=manifest['inputs_sha256'],
        input_ids=plan['input_ids'], candidates=plan['candidates'], seeds=plan['seeds'], arms=ARMS, runtime=plan['runtime'],
        registered_sessions=24, admitted_sessions=n, sources_sha256=sources))
    frozen_identity_sha = r.sha256(identity_path)
    results, inference = {}, []
    for seed in plan['seeds']:
        key = str(seed)
        candidates = plan['candidates'][key]
        policy = candidates['operating_point']
        assert policy == protocol['seeds'][key]['calibration'] and policy['accept_operator'] == '>='
        assert candidates['A_original']['checkpoint_sha256'] == protocol['seeds'][key]['models']['original']['checkpoint_sha256']
        assert candidates['T_temporal']['checkpoint_sha256'] == protocol['seeds'][key]['models']['temporal']['checkpoint_sha256']
        initial = torch.load(ROOT / candidates['A_original']['checkpoint_path'], map_location='cpu', weights_only=True)
        assert head.state_digest(initial) == initial_fit['seeds'][key]['feature_receipt']['extractor_state_sha256']
        scored, proofs = [dict(copy.deepcopy(row), models={}) for row in rows], {}
        for arm in ARMS:
            candidate = candidates[arm]
            config_entry = plan['model_configs'][key]['A_original' if arm in ['K', 'L', 'M'] else arm]
            config = r.READ(ROOT / config_entry['path'])
            if config_entry['field']:
                config = config[config_entry['field']]
            assert config['seed'] == seed and config['drop'] is None
            rounding = None
            if arm in ['K', 'L', 'M']:
                assert r.sha256(ROOT / candidate['head_path']) == candidate['head_sha256']
                terminal = torch.load(ROOT / candidate['head_path'], map_location='cpu', weights_only=True)
                assert set(terminal) == {'weight', 'bias'}
                state = {name: value.clone() for name, value in initial.items()}
                rounding = {}
                for short, shape in [('weight', (20, 448)), ('bias', (20,))]:
                    value = terminal[short]
                    assert value.dtype == torch.float64 and tuple(value.shape) == shape and torch.isfinite(value).all()
                    rounded = value.float()
                    error = rounded.double() - value
                    rounding[short] = dict(max_abs_error=float(error.abs().max()), l2_error=float(error.norm()),
                        changed_elements=int(torch.count_nonzero(error)), elements=value.numel())
                    state['backbone.classifier.' + short] = rounded
                assert all(torch.equal(value, initial[name]) for name, value in state.items() if name not in head.HEAD)
            else:
                assert r.sha256(ROOT / candidate['checkpoint_path']) == candidate['checkpoint_sha256']
                state = torch.load(ROOT / candidate['checkpoint_path'], map_location='cpu', weights_only=True)
            model = head.expanded.teacher_lab.make_model(config)
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            assert not any(module.training for module in model.modules()) and all(p.dtype == torch.float32 for p in model.parameters())
            before = head.state_digest(model.state_dict())
            logits = torch.cat([model(x[i:i+1]) for i in range(n)])
            assert logits.shape == (n, 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            after = head.state_digest(model.state_dict())
            assert before == after
            calibration.score_rows(scored, arm, logits, policy['temperature'], policy['accept_threshold'], classes)
            path = output / f'seed{seed}_{arm}_logits.npz'
            np.savez_compressed(path, id=np.asarray(plan['input_ids']), y=labels, logits=logits.numpy(),
                source_inputs_sha256=np.asarray(manifest['inputs_sha256']), raw500_array_sha256=np.asarray(manifest['raw500_array_sha256']))
            inference.append(dict(seed=seed, arm=arm, n=n, batch=1, path=relative(path), sha256=r.sha256(path),
                source_inputs_sha256=manifest['inputs_sha256'], raw500_array_sha256=manifest['raw500_array_sha256']))
            proofs[arm] = dict(candidate=candidate, configuration=config_entry, state_before_sha256=before,
                state_after_sha256=after, weights_and_buffers_unchanged=True, head_rounding_float64_to_float32=rounding,
                nonclassifier_exact_A=True if arm in ['K', 'L', 'M'] else None)
            del model, state
        results[key] = dict(rows=scored, operating_point=policy, model_identity=proofs, **summarize(scored, design))
        print(json.dumps(dict(seed=seed, cohort_status=manifest['cohort_status'], counts=results[key]['summaries']['all'])), flush=True)
    assert len(inference) == 18 and sum(item['n'] for item in inference) == 18*n
    assert r.sha256(identity_path) == frozen_identity_sha
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    result = dict(status='known_retention_development_readout_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        cohort_status=manifest['cohort_status'], full_cohort_complete=manifest['full_cohort_complete'],
        registered_sessions=24, admitted_sessions=n, cells=manifest['cells'], missing_or_failed_sessions=manifest['missing_or_failed_sessions'],
        tensor_collision_diagnostic=manifest['tensor_collision_diagnostic'],
        class_order=classes, arms=ARMS, seeds=results, inference=inference, new_candidate_seed_readouts=18,
        new_model_forward_batches=18*n, scored_rows_total=18*n, unique_development_sessions=n,
        new_fits=0, new_calibrations=0, new_capture_sessions=0, preflight_rows_scored=0,
        final_test_opened=False, policy_adopted=False, best_candidate_selected=False,
        prior_negative_context=prior_context, prior_K_L_M_P_negative_results_preserved=True,
        outside_class_rows_scored=0, outside_rejection_assessed=False, q30_routing_evaluated=False,
        group_names=GROUPS, frozen_input_identity_sha256=frozen_identity_sha,
        design_sha256=design_sha, evaluator_sha256=r.sha256(Path(__file__)),
        admission_sha256=r.sha256(paths['input_manifest']), evaluation_plan_sha256=r.sha256(plan_path),
        sources_sha256=sources, sources_unchanged_at_end=True, weights_and_buffers_unchanged=True,
        limitations=design['interpretation_limits'], total_seconds=time.perf_counter()-started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='descriptive_frozen_candidate_comparison_complete',
        cohort_status=manifest['cohort_status'], full_cohort_complete=manifest['full_cohort_complete'],
        registered_sessions=24, admitted_sessions=n, model_quality_pass_not_preregistered=True,
        candidate_selected=False, policy_adopted=False, final_test_opened=False,
        prior_K_L_M_P_negative_results_preserved=True, outside_rejection_assessed=False, readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-plan', action='store_true', help='Write draft only; never load models or score')
    mode.add_argument('--execute', action='store_true', help='Run only after admission and evaluation-plan registration')
    parser.add_argument('--design-sha', required=True, help='Hash of the frozen design.json registered before R captures')
    args = parser.parse_args()
    if args.prepare_plan:
        prepare_plan(args.design_sha)
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            main(args.design_sha)

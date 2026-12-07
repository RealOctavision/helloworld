"""One frozen A/B/T/K/L/M readout on admitted O development sessions; no fits."""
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
DESIGN_SHA = '37395112d95d2552615a697f36ce53d1bce42f7e5fd58e3bef35b100148f4e87'
ARMS = ['A_original', 'B_source_continuation', 'T_temporal', 'K', 'L', 'M']


def count(rows, arm):
    result = prior.count(rows, arm)
    result['argmax_incorrect'] = result['known'] - result['argmax_correct']
    return result


def summarize(rows, design, arms=ARMS, paired=True):
    groups = {'all': rows, 'known': [row for row in rows if row['y'] >= 0], 'outside': [row for row in rows if row['y'] < 0]}
    for field, values in [('service', design['allocation']['services']), ('mode', design['allocation']['modes'])]:
        for value in values:
            groups[field + '=' + value] = [row for row in rows if row[field] == value]
    for service in design['allocation']['services']:
        for mode in design['allocation']['modes']:
            groups[service + '/' + mode] = [row for row in rows if row['service'] == service and row['mode'] == mode]
    result = dict(summaries={name: {arm: count(selected, arm) for arm in arms} for name, selected in groups.items()})
    if paired:
        result['paired'] = {}
        for name, selected in groups.items():
            pairs = {}
            for before in ['A_original', 'B_source_continuation']:
                for after in arms:
                    if after == before:
                        continue
                    a, b = count(selected, before), count(selected, after)
                    pairs[before + '_to_' + after] = dict(before=a, after=b,
                        delta={key: b[key] - a[key] for key in a}, **prior.paired(selected, before, after))
            result['paired'][name] = pairs
    return result


def prepare_plan():
    design = r.READ(HERE / 'design.json')
    assert r.sha256(HERE / 'design.json') == DESIGN_SHA
    paths = dict(design=relative(HERE / 'design.json'), evaluator=relative(Path(__file__)),
        preparer=relative(HERE / 'prepare_cloud_development.py'),
        input_manifest=relative(HERE / 'admitted_data/input_manifest.json'), inputs=relative(HERE / 'admitted_data/inputs.npz'),
        admission=relative(HERE / 'admission.json'), protocol='experiments/2026-10-03_input_contract/frozen_protocol.json',
        local_readout='experiments/2026-10-04_full_source_oe_head/readout.json',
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
    for path in list(sources) + list(paths.values()):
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
        stage=design['stage'], seeds=design['fixed_comparison']['seeds'], arms=ARMS,
        paths=paths, model_configs=configs, candidates=design['fixed_comparison']['candidates'],
        input_count=input_count, input_ids=ids, cohort_status=cohort_status, output_dir='runs/evaluation',
        pending_paths=sorted(set(pending)), sources_sha256=dict(sorted(sources.items())),
        runtime=dict(device='cpu', dtype='float32', terminal_head_storage_dtype='float64', threads=1,
            interop_threads=1, deterministic=True, nnpack=False, native_batch=1),
        inference_performed_before_registration=False, planned_candidate_seed_readouts=18,
        new_fits=0, new_calibrations=0, new_capture_sessions=0, final_test_opened=False, policy_adopted=False,
        registration_requirements=['Freeze all admitted inputs and failed-session denominators first; regenerate this draft after admission.',
            'Copy to evaluation_plan.json with status registered_before_model_readout and registered_utc before scoring.',
            'Run every declared candidate/seed on the identical admitted rows once; never score N preflights or tune gates.',
            'Partial admission remains a partial-cohort diagnostic, regardless of model outcomes.'])
    write(HERE / 'evaluation_plan.draft.json', plan)
    print(json.dumps(dict(status=plan['status'], pending_paths=plan['pending_paths'], input_count=input_count,
        evaluator_sha256=r.sha256(Path(__file__)), draft_sha256=r.sha256(HERE / 'evaluation_plan.draft.json'))))


def main():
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
    assert r.sha256(paths['design']) == DESIGN_SHA
    design, protocol, manifest, local, initial_fit = [r.READ(paths[key]) for key in
        ['design', 'protocol', 'input_manifest', 'local_readout', 'original_fit_summary']]
    assert design['fixed_comparison']['candidate_order'] == ARMS
    assert design['fixed_comparison']['candidates'] == plan['candidates']
    assert manifest == r.READ(paths['admission']) and manifest['status'] == 'cloud_development_admission_frozen'
    assert manifest['admission_frozen_before_model_scores'] and not manifest['model_inference_performed']
    assert manifest['new_model_forwards'] == 0 and manifest['registered_sessions'] == 48
    assert datetime.fromisoformat(manifest['completed_utc']) <= datetime.fromisoformat(plan['registered_utc'])
    assert manifest['cohort_status'] == plan['cohort_status']
    classes = protocol['class_order']
    r.runner.legacy.CLASSES = classes
    assert manifest['class_order'] == classes and r.sha256(paths['inputs']) == manifest['inputs_sha256']
    for path, digest in manifest['source_sha256'].items():
        assert sources[path] == digest and r.sha256(ROOT / path) == digest
    data = calibration.load_npz(paths['inputs'])
    raw, labels, rows = data['X'], data['y'], manifest['rows']
    n = len(rows)
    assert 0 < n <= 48 and n == manifest['input_count'] == plan['input_count']
    assert raw.dtype == np.int32 and raw.shape == (n, 3, 30) and np.array_equal(labels, [row['y'] for row in rows])
    assert array_sha(raw) == manifest['raw500_array_sha256'] and [row['id'] for row in rows] == plan['input_ids']
    assert len({row['capture_id'] for row in rows}) == n
    by_id = {row['id']: row for row in design['sessions']}
    for i, row in enumerate(rows):
        case = by_id[row['capture_id']]
        assert row['split'] == 'development' and row['capture_id'].startswith('O_development_')
        assert row['role'] == 'main_document' and all(row[key] == case[key] for key in ['service', 'known', 'mode', 'repetition', 'order'])
        assert not row['model_scored'] and row['y'] == (classes.index(row['service']) if row['known'] else -1)
        assert r.sha256(ROOT / row['source_npy']) == row['input_sha256']
        assert np.array_equal(raw[i], np.load(ROOT / row['source_npy'], allow_pickle=False))
    assert manifest['full_cohort_complete'] == (n == 48 and all(cell['admitted'] == 3 for cell in manifest['cells'].values()))
    assert all(manifest['preflight_leakage_check'][field] for field in
        ['capture_session_ids_disjoint', 'original_pcaps_disjoint', 'no_preflight_substitution'])
    assert manifest['tensor_collision_diagnostic']['used_for_exclusion'] is False
    x = torch.from_numpy(r.runner.clip(raw))  # Native input is already cropped using raw timestamps.
    output = HERE / plan['output_dir']
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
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
    local_context = {}
    assert not local['aggregate_decision']['diagnostic_success']
    for key in results:
        local_rows = copy.deepcopy(local['seeds'][key]['cohorts']['fresh_native']['rows'])
        assert len(local_rows) == 48 and all(row['split'] == 'development' for row in local_rows)
        for row in local_rows:
            row['models']['B_source_continuation'] = row['models']['B']
        local_context[key] = summarize(local_rows, design, arms=['B_source_continuation', 'K', 'L', 'M'], paired=False)
    for path, digest in sources.items():
        assert r.sha256(ROOT / path) == digest, path
    result = dict(status='independent_environment_development_readout_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        cohort_status=manifest['cohort_status'], full_cohort_complete=manifest['full_cohort_complete'],
        registered_sessions=48, admitted_sessions=n, cells=manifest['cells'], missing_or_failed_sessions=manifest['missing_or_failed_sessions'],
        tensor_collision_diagnostic=manifest['tensor_collision_diagnostic'],
        class_order=classes, arms=ARMS, seeds=results, inference=inference, new_candidate_seed_readouts=18,
        new_model_forward_batches=18*n, scored_rows_total=18*n, unique_development_sessions=n,
        new_fits=0, new_calibrations=0, new_capture_sessions=0, preflight_rows_scored=0,
        final_test_opened=False, policy_adopted=False, best_candidate_selected=False,
        local_development_context=local_context,
        local_context_scope='Saved local fresh48 B/K/L/M only, summarized by matching service/mode categories; no cross-environment session pairing or local re-forward. A/T local context unavailable here.',
        prior_M_guard_failure_preserved=True, prior_M_decision=local['aggregate_decision'],
        prior_L_guard_failure_preserved=local['original_L_failure_preserved'], prior_L_decision=local['original_L_decision'],
        prior_K_guard_failure_preserved=local['original_K_failure_preserved'], prior_K_decision=local['original_K_decision'],
        admission_sha256=r.sha256(paths['input_manifest']), evaluation_plan_sha256=r.sha256(plan_path),
        sources_sha256=sources, sources_unchanged_at_end=True, weights_and_buffers_unchanged=True,
        limitations=design['interpretation_limits'], total_seconds=time.perf_counter()-started)
    write(HERE / 'readout.json', result)
    write(HERE / 'decision.json', dict(status='descriptive_frozen_candidate_comparison_complete',
        cohort_status=manifest['cohort_status'], full_cohort_complete=manifest['full_cohort_complete'],
        registered_sessions=48, admitted_sessions=n, model_quality_pass_not_preregistered=True,
        candidate_selected=False, policy_adopted=False, final_test_opened=False,
        prior_K_L_M_failures_preserved=True, readout_sha256=r.sha256(HERE / 'readout.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-plan', action='store_true', help='Hash current artifacts and write draft; never load models or score')
    args = parser.parse_args()
    if args.prepare_plan:
        prepare_plan()
    else:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            main()

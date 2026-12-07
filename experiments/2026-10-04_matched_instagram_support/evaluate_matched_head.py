"""Evaluate terminal U heads against immutable S caches and inherited global guards."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import copy
import importlib.util
import json
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
S_EVALUATOR = HERE.parent/'2026-10-04_native_known_coverage/evaluate_coverage_head.py'
spec = importlib.util.spec_from_file_location('U_immutable_S_evaluation', S_EVALUATOR)
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
r, calibration, prior, head = S.r, S.calibration, S.prior, S.head
write, relative, array_sha = S.write, S.relative, S.array_sha
COHORTS, EXPECTED = S.COHORTS, S.EXPECTED
RUNTIME = dict(device='cpu', dtype='float32', threads=1, interop_threads=1,
               nnpack=False, native_batch=1, reference_batch=64)


def compare(rows, before='S'):
    a, b = prior.count(rows, before), prior.count(rows, 'U')
    return dict(before=a, after=b, delta={k: b[k]-a[k] for k in a}, paired=prior.paired(rows, before, 'U'))


def known_check(rows, gain=False):
    value = compare(rows)
    value['checks'] = dict(raw_gain_at_least_one=value['delta']['argmax_correct'] >= 1,
        correct_accept_gain_at_least_one=value['delta']['correct_accepts'] >= 1,
        wrong_accept_decrease=value['delta']['wrong_accepts'] < 0) if gain else dict(
        raw_no_loss=value['delta']['argmax_correct'] >= 0,
        correct_accept_no_loss=value['delta']['correct_accepts'] >= 0,
        wrong_accept_no_increase=value['delta']['wrong_accepts'] <= 0)
    value['passed'] = all(value['checks'].values())
    return value


def decide(cohorts):
    # The alias exists only in isolated guard inputs; saved S and real U remain separate.
    guard_inputs = {name: dict(rows=copy.deepcopy(value['rows'])) for name, value in cohorts.items()}
    for value in guard_inputs.values():
        for row in value['rows']:
            row['models']['S'] = copy.deepcopy(row['models']['U'])
    inherited = S.decide(guard_inputs)
    original = inherited.pop('inherited_L_guards_with_S')
    inherited['inherited_L_guards_with_U'] = original
    for section in ['source_preservation', 'native_preservation_vs_G', 'I_known_retention']:
        original[section]['after'] = 'U'
    for name, value in original['source_preservation']['groups'].items():
        assert value['after'] == prior.count(cohorts[name]['rows'], 'U')
    for section, group in [('native_preservation_vs_G', 'known_groups'), ('I_known_retention', 'groups')]:
        for name, value in original[section][group].items():
            selected = [row for row in cohorts[name]['rows'] if row['split'] == 'development' and row['y'] >= 0]
            assert value['after'] == prior.count(selected, 'U')
    for name, value in inherited['matched_L_native_preservation'].items():
        rows = cohorts[name]['rows']; outside = [row for row in rows if row['y'] < 0]
        assert value['known']['after'] == prior.count([row for row in rows if row['y'] >= 0], 'U')
        groups = dict(all=outside, training_services=[row for row in outside if row['service'] in ['cloudflare', 'discord', 'python']],
                      Bing=[row for row in outside if row['service'] == 'bing'])
        groups.update({mode: [row for row in outside if row['mode'] == mode] for mode in ['fullpage', 'document_only']})
        for group, selected in groups.items():
            assert value['outside_groups'][group]['after'] == prior.count(selected, 'U')
    for group, value in inherited['R_coverage'].items():
        selected = [row for row in cohorts['R_known']['rows'] if row['adaptation_group'] == group]
        assert value['after'] == prior.count(selected, 'U')
    inherited['evaluated_arm'] = 'U'
    inherited['interpretation'] = 'Original S guards applied to U with original B/G/I/L controls unchanged.'

    o = cohorts['O_cloud']['rows']; rr = cohorts['R_known']['rows']
    instagram = [row for row in o if row['service'] == 'instagram']; assert len(instagram) == 6
    target = known_check(instagram, gain=True)
    new_classes = {service: known_check([row for row in rr if row['service'] == service])
                   for service in ['google-www', 'facebook-web']}
    assert all(value['before']['n'] == 6 for value in new_classes.values())
    other_o = {service: known_check([row for row in o if row['service'] == service])
               for service in ['youtube', 'spotify', 'snapchat']}
    native = {name: known_check([row for row in cohorts[name]['rows'] if row['y'] >= 0])
              for name in ['native', 'new_native', 'fresh_native']}
    outside = {}
    for name in COHORTS:
        selected = [row for row in cohorts[name]['rows'] if row['y'] < 0]
        value = compare(selected); value['passed'] = value['delta']['unknown_accepts'] <= 0
        outside[name] = value
    hypothesis = target['passed'] and all(value['passed'] for group in [new_classes, other_o, native] for value in group.values())
    outside_passed = all(value['passed'] for value in outside.values())
    return dict(inherited_S_global_guards_with_U=inherited,
        paired_S_hypothesis=dict(before='S', after='U', O_instagram=target, R_new_classes=new_classes,
            other_O_known_services=other_o, existing_native_cohorts=native, passed=hypothesis),
        paired_S_outside=dict(before='S', after='U', cohorts=outside, passed=outside_passed),
        hypothesis_improved=hypothesis, global_guards_passed=inherited['passed'],
        paired_S_criteria_passed=hypothesis and outside_passed,
        passed=hypothesis and outside_passed and inherited['passed'],
        interpretation='Local support hypothesis and all global safeguards are separate development results; no adoption or final-test claim.')


def summary(rows):
    value = S.summary(rows)
    for group, counts in value['summaries'].items():
        if group == 'all': selected = rows
        elif group == 'known': selected = [row for row in rows if row['y'] >= 0]
        elif group == 'outside': selected = [row for row in rows if row['y'] < 0]
        else:
            field, key = group.split('=', 1); selected = [row for row in rows if row.get(field) == key]
        value['paired'][group].update({arm+'_to_U': prior.paired(selected, arm, 'U')
            for arm in ['B', 'B_source_continuation', 'L', 'S'] if arm in counts})
    return value


def prepare_plan():
    s_path = HERE.parent/'2026-10-04_native_known_coverage'
    s_plan = r.READ(s_path/'evaluation_plan.json'); baseline = r.READ(s_path/'readout.json')
    design = r.READ(HERE/'design.json'); training = r.READ(HERE/'training_plan.json')
    paths = dict(s_plan['paths'])
    paths.update(design=relative(HERE/'design.json'), evaluator=relative(Path(__file__)),
        fitter=relative(HERE/'train_matched_head.py'), fit_plan=relative(HERE/'training_plan.json'),
        fit_summary=relative(HERE/'runs/summary.json'), S_evaluator=relative(S_EVALUATOR),
        S_readout=relative(s_path/'readout.json'), S_evaluation_plan=relative(s_path/'evaluation_plan.json'),
        S_fit_plan=relative(s_path/'training_plan.json'), S_fit_summary=relative(s_path/'runs/summary.json'))
    files = set(paths.values()); cohorts = copy.deepcopy(s_plan['cohorts'])
    for name, entry in cohorts.items():
        entry.pop('L_cache_records')
        entry['S_cache_records'] = [copy.deepcopy(v) for v in baseline['inference'] if v['cohort'] == name]
        assert entry['n'] == EXPECTED[name] and len(entry['S_cache_records']) == 3
        files.add(entry['input_path'])
        files.update(record['path'] for record in entry['S_cache_records'])
    per_seed = {}
    for seed in [42, 43, 44]:
        folder = HERE/f'runs/seed{seed}'
        per_seed[str(seed)] = {field: relative(folder/name) for field, name in [
            ('head', 'terminal_head.pt'), ('summary', 'summary.json'), ('register', 'fit_register.json'),
            ('result', 'result.json'), ('feature_receipt', 'feature_receipt.json'), ('features', 'features.npz'),
            ('input_manifest', 'input_manifest.json'), ('targets', 'source_targets.npz')]}
        files.update(per_seed[str(seed)].values())
    for module in list(sys.modules.values())+[S]:
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_file() and path.suffix == '.py' and path.is_relative_to(ROOT) and '.venv' not in path.parts:
                files.add(relative(path))
    sources = dict(s_plan['sources_sha256'])
    for path, digest in training['sources_sha256'].items():
        assert path not in sources or sources[path] == digest; sources[path] = digest
    pending = []
    for path in sorted(files):
        if (ROOT/path).is_file():
            digest = r.sha256(ROOT/path); assert path not in sources or sources[path] == digest
            sources[path] = digest
        else: pending.append(path)
    plan = dict(status='draft_pending_all_terminal_fits' if pending else 'draft_ready_for_evaluation_registration',
        created_utc=datetime.now(timezone.utc).isoformat(), seeds=[42,43,44], arm='U', output_dir='runs/evaluation',
        paths=paths, cohorts=cohorts, per_seed=per_seed, evaluation=design['evaluation'], sources_sha256=sources,
        pending_paths=pending, runtime=RUNTIME, inference_performed_before_registration=False,
        new_fits=0, new_calibrations=0, expected_cohort_forwards=21, expected_forward_batches=498,
        expected_rows_per_seed=1174, expected_total_rows=3522, baseline_forwards_repeated=False,
        final_test_opened=False, policy_adopted=False,
        registration_instructions='After all three U terminal fits complete, register as evaluation_plan.json before one execution.')
    write(HERE/'evaluation_plan.draft.json', plan)
    print(json.dumps(dict(status=plan['status'], pending_paths=pending, evaluator_sha256=r.sha256(Path(__file__)))))


def main():
    started = time.monotonic(); plan_path = HERE/'evaluation_plan.json'; plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_model_readout' and not plan['pending_paths']
    assert plan['arm'] == 'U' and plan['seeds'] == [42,43,44] and plan['runtime'] == RUNTIME
    assert not plan['inference_performed_before_registration']
    sources = plan['sources_sha256']; paths = {key: ROOT/value for key, value in plan['paths'].items()}
    def verify(path, expected=None):
        digest = r.sha256(path)
        assert sources[relative(path)] == digest and (expected is None or expected == digest), path
        return digest
    for path in sources: verify(ROOT/path)
    assert paths['evaluator'].resolve() == Path(__file__).resolve()
    design, fit_plan, fit_summary, protocol, baseline, s_plan, s_fit = [r.READ(paths[key]) for key in
        ['design', 'fit_plan', 'fit_summary', 'protocol', 'S_readout', 'S_evaluation_plan', 'S_fit_summary']]
    assert design['status'] == 'registered_before_any_U_capture_or_fit' and design['evaluation'] == plan['evaluation']
    assert fit_summary['status'] == 'training_only_solves_terminal' and set(fit_summary['seeds']) == {'42','43','44'}
    assert fit_summary['plan_sha256'] == verify(paths['fit_plan']) and fit_summary['fitter_sha256'] == verify(paths['fitter'])
    assert fit_summary['new_head_fits'] == 3 and fit_summary['new_feature_forward_rows'] == 12
    assert fit_summary['development_forward_rows'] == fit_summary['calibration_fits'] == 0
    assert datetime.fromisoformat(fit_summary['completed_utc']) <= datetime.fromisoformat(plan['registered_utc']) <= datetime.now(timezone.utc)
    assert not baseline['aggregate_decision']['diagnostic_success'] and not baseline['policy_adopted'] and not baseline['final_test_opened']
    assert fit_plan['consistency'] == dict(temperature=2.0, coefficient=0.5, source_known_draw_denominator=100000, outside_anchor=False)
    assert fit_plan['role_weights'] == [.75,.25,.075,.025]
    classes = protocol['class_order']; r.runner.legacy.CLASSES = classes; head.expanded.teacher_lab.legacy.CLASSES = classes
    cohorts = {}; cache_identity = []
    for name, entry in plan['cohorts'].items():
        for field in ['input_path','input_sha256','indices','ids','labels','n','raw500_array_sha256','batch']:
            assert entry[field] == s_plan['cohorts'][name][field]
        data = calibration.load_npz(ROOT/entry['input_path']); verify(ROOT/entry['input_path'], entry['input_sha256'])
        raw = r.cropped(data['X'], 500) if name in ['202505','QUIC22_Week47'] else data['X'][entry['indices']]
        assert raw.dtype == np.int32 and raw.shape == (EXPECTED[name],3,30) and array_sha(raw) == entry['raw500_array_sha256']
        assert np.array_equal(data['y'][entry['indices']], entry['labels'])
        seed_rows = {key: copy.deepcopy(value['cohorts'][name]['rows']) for key, value in baseline['seeds'].items()}
        for key, rows in seed_rows.items():
            assert [row['id'] for row in rows] == entry['ids'] and [row['y'] for row in rows] == entry['labels']
            assert all(row['split'] == ('source_reference' if name in ['202505','QUIC22_Week47'] else 'development') for row in rows)
            assert all('S' in row['models'] and 'U' not in row['models'] for row in rows)
        for record in entry['S_cache_records']:
            assert record in baseline['inference'] and record['arm'] == 'S' and record['cohort'] == name and record['batch'] == entry['batch']
            verify(ROOT/record['path'], record['sha256']); cache = calibration.load_npz(ROOT/record['path'])
            assert np.array_equal(cache['id'], entry['ids']) and np.array_equal(cache['y'], entry['labels'])
            assert np.array_equal(cache['selected_indices'], entry['indices'])
            assert str(cache['source_inputs_sha256']) == entry['input_sha256'] and str(cache['raw500_array_sha256']) == entry['raw500_array_sha256']
            key = str(record['seed']); replay = copy.deepcopy(seed_rows[key]); policy = protocol['seeds'][key]['calibration']
            assert policy == baseline['seeds'][key]['operating_point']
            calibration.score_rows(replay, 'S_replay', torch.from_numpy(cache['logits']), policy['temperature'], policy['accept_threshold'], classes)
            assert all(a['models']['S'] == b['models']['S_replay'] for a,b in zip(seed_rows[key], replay))
            cache_identity.append(dict(seed=record['seed'], cohort=name, n=len(replay),
                S_cached_ID_label_policy_predictions_exact=True, new_model_forwards=0))
        cohorts[name] = dict(X=torch.from_numpy(r.runner.clip(raw)), rows=seed_rows, entry=entry)
    assert set(cohorts) == set(COHORTS) and len(cache_identity) == 21 and sum(len(c['X']) for c in cohorts.values()) == 1174
    output = HERE/plan['output_dir']; output.parent.mkdir(parents=True, exist_ok=True); output.mkdir(exist_ok=False)
    identity_path = output/'frozen_evaluation_identity.json'
    write(identity_path, dict(frozen_utc=datetime.now(timezone.utc).isoformat(), evaluation_plan_sha256=r.sha256(plan_path),
        design_sha256=verify(paths['design']), fit_summary_sha256=verify(paths['fit_summary']),
        S_readout_sha256=verify(paths['S_readout']), evaluator_sha256=verify(Path(__file__)),
        cohorts=plan['cohorts'], per_seed=plan['per_seed'], before_model_load=True))
    identity_sha = r.sha256(identity_path); results = {}; inference = []
    for seed in plan['seeds']:
        key = str(seed); entry = plan['per_seed'][key]; fit = fit_summary['seeds'][key]
        assert r.READ(ROOT/entry['summary']) == fit and fit['status'] == 'terminal_iterate_recorded'
        fitted = r.READ(ROOT/entry['result']); verify(ROOT/entry['result'], fit['result_sha256'])
        assert fitted['finite_state'] and fitted['failure'] is None and fitted['head_parameters'] == 8980 and fitted['precision'] == 'float64'
        assert fitted['settings'] == fit_plan['optimizer'] == design['training']['optimizer']
        assert fitted['model_selection'] == 'Sole terminal LBFGS iterate' and fitted['calibration_fits'] == fitted['evaluations_performed_on_development'] == 0
        verify(ROOT/entry['register'], fit['fit_register_sha256']); register = r.READ(ROOT/entry['register'])
        assert register['identity'] == fit['identity']
        assert fit['identity']['plan_sha256'] == verify(paths['fit_plan']) and fit['identity']['fitter_sha256'] == verify(paths['fitter'])
        assert fit['identity']['S_plan_sha256'] == verify(paths['S_fit_plan']) and fit['identity']['S_summary_sha256'] == verify(paths['S_fit_summary'])
        assert fit['identity']['S_terminal_head_sha256'] == baseline['seeds'][key]['terminal_head_sha256']
        receipt = r.READ(ROOT/entry['feature_receipt']); verify(ROOT/entry['feature_receipt'], fit['identity']['feature_receipt_sha256'])
        assert receipt == fit['feature_receipt'] == register['feature_receipt'] and receipt['extractor_state_unchanged']
        assert receipt['new_feature_forward_rows'] == 4 and receipt['new_feature_forward_batches'] == 1 and receipt['development_forward_rows'] == 0
        assert receipt['source_target_file_bytes_exact_S'] and receipt['unchanged_S_roles'] == [0,2,3]
        assert receipt['unchanged_non_instagram_row_weights'] and receipt['old_instagram_weight_scale'] == .5
        conservation = receipt['service_mode_weight_conservation']
        assert conservation['all_preserved'] and conservation['maximum_absolute_error'] <= 1e-10
        assert len(conservation['cells']) == 12
        assert all(abs(value['before']-value['after']) <= 1e-10 for value in conservation['cells'].values())
        assert receipt['extractor_state_sha256'] == s_fit['seeds'][key]['feature_receipt']['extractor_state_sha256']
        assert receipt['classifier_input_reconstruction_max_abs_error'] <= 1e-6
        verify(ROOT/entry['features'], receipt['feature_file_sha256']); verify(ROOT/entry['input_manifest'], receipt['input_manifest_sha256'])
        verify(ROOT/entry['targets'], receipt['source_targets_sha256']); verify(ROOT/entry['head'], fitted['terminal_head_sha256'])
        info = protocol['seeds'][key]['models']['original']; verify(ROOT/info['checkpoint_path'], info['checkpoint_sha256'])
        initial = torch.load(ROOT/info['checkpoint_path'], map_location='cpu', weights_only=True)
        assert head.state_digest(initial) == receipt['extractor_state_sha256'] and receipt['A_checkpoint_sha256'] == info['checkpoint_sha256']
        terminal = torch.load(ROOT/entry['head'], map_location='cpu', weights_only=True)
        assembled = {name:value.clone() for name,value in initial.items()}; rounding = {}
        for short, shape in [('weight',(20,448)), ('bias',(20,))]:
            value = terminal[short]; assert value.dtype == torch.float64 and tuple(value.shape) == shape and torch.isfinite(value).all()
            rounded = value.float(); error = rounded.double()-value
            rounding[short] = dict(max_abs_error=float(error.abs().max()), l2_error=float(error.norm()),
                changed_elements=int(torch.count_nonzero(error)), elements=value.numel())
            assembled['backbone.classifier.'+short] = rounded
        assert all(torch.equal(value, initial[name]) for name,value in assembled.items() if name not in head.HEAD)
        model = head.expanded.teacher_lab.make_model(fit_plan['per_seed'][key]['config'])
        model.load_state_dict(assembled, strict=True); model.eval().requires_grad_(False)
        assert not any(module.training for module in model.modules())
        before = head.state_digest(model.state_dict()); policy = protocol['seeds'][key]['calibration']; outputs = {}
        for name, c in cohorts.items():
            x, rows, batch = c['X'], copy.deepcopy(c['rows'][key]), c['entry']['batch']
            logits = torch.cat([model(x[i:i+batch]) for i in range(0,len(x),batch)])
            assert logits.shape == (len(rows),20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
            calibration.score_rows(rows, 'U', logits, policy['temperature'], policy['accept_threshold'], classes)
            assert all(row['models']['S'] == old['models']['S'] for row,old in zip(rows,c['rows'][key]))
            path = output/f'seed{seed}_U_{name}_logits.npz'
            np.savez_compressed(path, id=np.asarray(c['entry']['ids']), y=np.asarray(c['entry']['labels']), logits=logits.numpy(),
                selected_indices=np.asarray(c['entry']['indices']), source_inputs_sha256=np.asarray(c['entry']['input_sha256']),
                raw500_array_sha256=np.asarray(c['entry']['raw500_array_sha256']))
            inference.append(dict(seed=seed, arm='U', cohort=name, n=len(rows), batch=batch,
                batches=(len(rows)+batch-1)//batch, path=relative(path), sha256=r.sha256(path)))
            outputs[name] = dict(rows=rows, **summary(rows))
        assert head.state_digest(model.state_dict()) == before
        results[key] = dict(cohorts=outputs, decision=decide(outputs), operating_point=policy,
            U_fit_stop=fit['stop'], terminal_head_sha256=fitted['terminal_head_sha256'],
            head_rounding_float64_to_float32=rounding, nonclassifier_exact_A=True,
            weights_and_buffers_unchanged=True, assembled_state_sha256=before)
        print(json.dumps(dict(seed=seed, hypothesis_improved=results[key]['decision']['hypothesis_improved'],
            global_guards_passed=results[key]['decision']['global_guards_passed'], passed=results[key]['decision']['passed'])), flush=True)
        del model, initial, terminal, assembled
    assert len(inference) == 21 and sum(v['n'] for v in inference) == 3522 and sum(v['batches'] for v in inference) == 498
    assert r.sha256(identity_path) == identity_sha
    for path in sources: verify(ROOT/path)
    aggregate = {field: all(value['decision'][field] for value in results.values())
                 for field in ['hypothesis_improved', 'global_guards_passed', 'paired_S_criteria_passed']}
    aggregate.update(diagnostic_success=all(value['decision']['passed'] for value in results.values()),
                     all_seeds_required=True, policy_adopted=False, final_test_opened=False)
    result = dict(status='matched_instagram_support_development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        seeds=results, aggregate_decision=aggregate, inference=inference, baseline_cache_identity=cache_identity,
        new_model_cohort_forwards=21, new_model_forward_batches=498, scored_rows_per_seed=1174, scored_rows_total=3522,
        new_fits=0, training_stage_head_fits=3, new_calibrations=0, new_capture_sessions=0,
        training_rows_scored_during_evaluation=0, baseline_forwards_repeated=False, original_A_policy_unchanged=True,
        prior_S_decision=baseline['aggregate_decision'], prior_K_L_M_P_S_failures_preserved=True,
        O_admission=baseline['O_admission'], R_admission=baseline['R_admission'],
        evaluation_plan_sha256=r.sha256(plan_path), frozen_evaluation_identity_sha256=identity_sha,
        sources_sha256=sources, sources_unchanged_at_end=True, final_test_opened=False, policy_adopted=False, candidate_selected=False,
        limitations=['Repeated development readout; no fresh final-test claim.',
            'Four new Instagram sessions and fixed within-cell half-mass allocation form one narrow support diagnostic.',
            'A local hypothesis improvement cannot erase inherited source/outside failures.',
            'O remains partial46/48; three seeds do not triple independent sessions.'], total_seconds=time.monotonic()-started)
    write(HERE/'readout.json', result)
    write(HERE/'decision.json', dict(status='matched_instagram_support_diagnostic_complete', completed_utc=result['completed_utc'],
        per_seed={key:value['decision'] for key,value in results.items()}, **aggregate,
        prior_K_L_M_P_S_failures_preserved=True, candidate_selected=False, readout_sha256=r.sha256(HERE/'readout.json')))


def check_saved_control():
    baseline = r.READ(HERE.parent/'2026-10-04_native_known_coverage/readout.json')
    before = json.dumps(baseline, sort_keys=True)
    for seed, value in baseline['seeds'].items():
        cohorts = copy.deepcopy(value['cohorts'])
        for cohort in cohorts.values():
            for row in cohort['rows']: row['models']['U'] = copy.deepcopy(row['models']['S'])
        result = decide(cohorts)
        assert not result['hypothesis_improved'] and not result['passed']
        assert not any(result['paired_S_hypothesis']['O_instagram']['checks'].values())
        assert result['global_guards_passed'] == value['decision']['passed']
        assert all(v['passed'] for v in result['paired_S_outside']['cohorts'].values())
        assert all(row['models']['U'] == row['models']['S'] for c in cohorts.values() for row in c['rows'])
    assert json.dumps(baseline, sort_keys=True) == before
    print(json.dumps(dict(status='saved_S_as_U_control_passed', seeds=[42,43,44],
        IG_gain_rejected=True, source_rows_unchanged=True, new_predictions=0, new_model_forwards=0)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare-plan', action='store_true'); action.add_argument('--execute', action='store_true')
    action.add_argument('--check-saved-control', action='store_true'); args = parser.parse_args()
    if args.prepare_plan: prepare_plan()
    elif args.check_saved_control: check_saved_control()
    else:
        torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False): main()

"""Compare three preregistered fixed routes on saved inputs; no fitting."""
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
import json
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-10-03_input_contract'))
import replay as r
from run_deadline_score_probe import ranking_scores

RULES = ['q30', 'q30_temporal_rescue', 'q30_agreement_rescue']


def routes(old, new, old_score, new_score, calibration, temporal_calibration):
    accepted = old_score >= calibration['accept_threshold']
    handoff = accepted & (old_score <= calibration['handoff_threshold'])
    baseline = np.where(accepted, old, -1)
    baseline[handoff] = new[handoff]
    rescue = ~accepted & (new_score >= temporal_calibration['accept_threshold'])
    agreement = rescue & (old == new)
    values = [baseline, np.where(rescue, new, baseline), np.where(agreement, new, baseline)]
    assert all(np.array_equal(x[accepted], baseline[accepted]) for x in values)
    assert np.all(~agreement | rescue)
    return dict(zip(RULES, values)), handoff


def counts(y, pred, base):
    known = y >= 0
    accepted = pred >= 0
    added = (base < 0) & accepted
    return dict(n=len(y), known=int(known.sum()), unknown=int((~known).sum()),
        correct_known_accepts=int((known & accepted & (pred == y)).sum()),
        wrong_known_accepts=int((known & accepted & (pred != y)).sum()),
        known_rejections=int((known & ~accepted).sum()),
        unknown_accepts=int((~known & accepted).sum()), unknown_rejections=int((~known & ~accepted).sum()),
        added_correct_known=int((added & known & (pred == y)).sum()),
        added_wrong_known=int((added & known & (pred != y)).sum()),
        added_unknown_accepts=int((added & ~known).sum()),
        changed_baseline_accepts=int(((base >= 0) & (pred != base)).sum()))


def model_rows(logits, y, calibration, classes):
    scores = ranking_scores(logits, calibration['temperature'])
    pred = logits.argmax(1).numpy()
    prob = (logits / calibration['temperature']).softmax(1).numpy()
    z = logits.numpy()
    rows = []
    for i, label in enumerate(y):
        accepted = bool(scores['entropy'][i] >= calibration['accept_threshold'])
        rows.append(dict(argmax_index=int(pred[i]), argmax=classes[pred[i]],
            entropy_score=float(scores['entropy'][i]), accepted=accepted,
            prediction=classes[pred[i]] if accepted else 'REJECT',
            true_class_rank=int(1 + (z[i] > z[i, label]).sum()) if label >= 0 else None,
            true_class_probability=float(prob[i, label]) if label >= 0 else None,
            top1_top2_margin=float(scores['margin'][i])))
    return rows, pred, np.asarray(scores['entropy'])


def main():
    sources = set()
    def verify(path, digest=None):
        path = Path(path)
        actual = r.sha256(path)
        assert digest is None or actual == digest, f'Changed source: {path}'
        sources.add(path)
        return actual

    plan_path = HERE / 'plan.json'
    plan_hash = verify(plan_path)
    plan = r.READ(plan_path)
    verify(Path(__file__))
    protocol_path = r.HERE / 'frozen_protocol.json'
    verify(protocol_path, plan['model_protocol_sha256'])
    protocol = r.READ(protocol_path)
    classes = protocol['class_order']
    for path, digest in plan['source_sha256'].items():
        verify(r.ROOT / path, digest)
    for module in [r, r.g, r.runner, __import__('benchmark_deadline_temporal_gate'),
            __import__('run_deadline_score_probe'), __import__('run_deadline_latency_budget'),
            __import__('run_one_second_input'), __import__('teacher_lab'), r.runner.legacy]:
        p = Path(module.__file__)
        entry = protocol['sources'].get(str(p.relative_to(r.ROOT)))
        verify(p, entry['sha256'] if entry else None)
    manifest_path = HERE / 'input_manifest.json'
    verify(manifest_path)
    manifest = r.READ(manifest_path)
    assert manifest['status'] == 'complete' and manifest['plan_sha256'] == plan_hash
    assert manifest['class_order'] == classes and not manifest['excluded']
    # Preparation already checked capture admission; verify the recorded artifacts.
    for path, digest in manifest['source_sha256'].items():
        verify(r.ROOT / path, digest)
    verify(HERE / 'inputs.npz', manifest['inputs_sha256'])
    with np.load(HERE / 'inputs.npz', allow_pickle=False) as a:
        local = {k: a[k] for k in a.files}
    assert local['X'].shape == (35, 3, 30) and local['X'].dtype == np.int32
    assert np.array_equal(local['y'], [x['y'] for x in manifest['rows']])
    assert (local['y'] >= 0).sum() == 34 and (local['y'] == -1).sum() == 1
    datasets = {'local': dict(X=local['X'], y=local['y'], metadata=manifest['rows'], batch=1)}
    cache = r.ROOT / 'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost'
    verify(cache / 'plan.json')
    pool_plan = r.READ(cache / 'plan.json')
    for cohort in ['202505', 'QUIC22_Week47']:
        path = cache / f'{cohort}_half_pool.npz'
        digest = verify(path)
        case, = [c for c in pool_plan['cases'] if c['name'] == f'{cohort}_half']
        assert digest == case['pool_sha256']
        with np.load(path, allow_pickle=False) as a:
            pool = {k: a[k] for k in a.files}
        assert len(pool['y']) == 512 and (pool['y'] >= 0).sum() == 256 and (pool['y'] == -1).sum() == 256
        assert (pool['y'] < len(classes)).all()
        metadata = [dict(id=f'{cohort}/{str(i)}', source_index=int(ix), y=int(y),
            expected_endpoint_class=classes[y] if y >= 0 else 'cached_unknown',
            group='source_reference', role='cached_connection', playback_verified=None)
            for i, ix, y in zip(pool['id'], pool['source_indices'], pool['y'])]
        datasets[cohort] = dict(X=r.cropped(pool['X'], 500), y=pool['y'], metadata=metadata,
            batch=64, saved=pool, source=case)

    outputs, parity, models_verified = {}, [], {}
    for cohort, data in datasets.items():
        data['tensor'] = torch.from_numpy(r.runner.clip(data['X']))
        outputs[cohort] = dict(n=len(data['y']), rows=[dict(metadata=x, seeds={}) for x in data['metadata']], summaries={})
    for numeric_seed in plan['seeds']:
        seed = str(numeric_seed)
        ref = protocol['seeds'][seed]
        predictions = {name: {} for name in datasets}
        models_verified[seed] = {}
        for role in ['original', 'temporal']:
            info = ref['models'][role]
            for key in ['checkpoint_path', 'config_source', 'metrics_source', 'class_order_source']:
                relative = info[key]
                verify(r.ROOT / relative, protocol['sources'][relative]['sha256'])
            assert r.READ(r.ROOT / info['class_order_source'])['classes'] == classes
            run = r.ROOT / info['run_dir']
            model, config, record = r.g.load_run(run.parents[2], run, 'cpu')
            assert config['drop'] is None and r.runner.legacy.CLASSES == classes
            assert record['checkpoint_sha256'] == info['checkpoint_sha256']
            model.requires_grad_(False)
            calibration = ref['calibration' if role == 'original' else 'temporal_calibration']
            models_verified[seed][role] = dict(checkpoint_sha256=record['checkpoint_sha256'], calibration=calibration)
            for cohort, data in datasets.items():
                x, batch = data['tensor'], data['batch']
                logits = torch.cat([model(x[i:i+batch]) for i in range(0, len(x), batch)])
                assert logits.shape == (len(x), 20) and torch.isfinite(logits).all()
                rows, pred, scores = model_rows(logits, data['y'], calibration, classes)
                predictions[cohort][role] = dict(rows=rows, pred=pred, scores=scores)
                for output, row in zip(outputs[cohort]['rows'], rows):
                    output['seeds'].setdefault(seed, {})[role] = row
                if cohort == 'local':
                    errors = []
                    for meta, row in zip(data['metadata'], rows):
                        expected = meta['saved_policies'].get(seed, {}).get(role)
                        if expected is None:
                            continue
                        errors.append(abs(row['entropy_score'] - expected['entropy_score']))
                        assert errors[-1] <= 1e-6, (seed, role, meta['id'], errors[-1])
                        assert row['prediction'] == expected['prediction'] and row['accepted'] == expected['accepted']
                    parity.append(dict(cohort=cohort, seed=seed, policy=role, rows=len(errors),
                        max_entropy_abs_error=max(errors), labels_exact=True, acceptance_exact=True))
                elif seed == '42' and role == 'original':
                    pool = data['saved']
                    np.testing.assert_allclose(scores, pool['entropy'], atol=1e-6, rtol=0)
                    assert np.array_equal([x['accepted'] for x in rows], pool['accepted'])
                    assert np.array_equal(np.where(pool['accepted'], pred, -1), pool['original_pred'])
                    parity.append(dict(cohort=cohort, seed=seed, policy=role, rows=len(rows),
                        max_entropy_abs_error=float(np.max(np.abs(scores-pool['entropy']))),
                        labels_exact=True, acceptance_exact=True))
            del model

        for cohort, data in datasets.items():
            old, new = predictions[cohort]['original'], predictions[cohort]['temporal']
            policy, handoff = routes(old['pred'], new['pred'], old['scores'], new['scores'],
                                    ref['calibration'], ref['temporal_calibration'])
            checked = 0
            for i, (meta, output) in enumerate(zip(data['metadata'], outputs[cohort]['rows'])):
                values = {}
                for name, pred in policy.items():
                    label = int(pred[i])
                    values[name] = dict(prediction_index=label, prediction=classes[label] if label >= 0 else 'REJECT',
                        accepted=label >= 0, added_accept=bool(policy['q30'][i] < 0 and label >= 0),
                        baseline_handoff=bool(handoff[i]))
                output['seeds'][seed]['policies'] = values
                expected = meta.get('saved_policies', {}).get(seed, {}).get('q30')
                if expected is not None:
                    assert expected['prediction'] == values['q30']['prediction']
                    assert expected['accepted'] == values['q30']['accepted']
                    assert expected['handoff'] == bool(handoff[i])
                    assert abs(expected['entropy_score']-old['scores'][i]) <= 1e-6
                    checked += 1
            if cohort == 'local':
                parity.append(dict(cohort=cohort, seed=seed, policy='q30', rows=checked,
                    labels_exact=True, acceptance_exact=True, handoff_exact=True))
            elif seed == '42':
                pool = data['saved']
                stored_handoff = pool['accepted'] & (pool['entropy'] <= ref['calibration']['handoff_threshold'])
                assert np.array_equal(handoff, stored_handoff)
                assert np.array_equal(np.where(pool['accepted'], new['pred'], -1), pool['cascade_pred'])
                expected = np.where(stored_handoff, pool['cascade_pred'], pool['original_pred'])
                assert np.array_equal(policy['q30'], expected)
                parity.append(dict(cohort=cohort, seed=seed, policy='q30_and_cascade', rows=len(expected),
                    labels_exact=True, acceptance_exact=True, handoff_exact=True))
            masks = {'all': np.ones(len(data['y']), bool)}
            for field in ['expected_endpoint_class', 'role', 'group', 'experiment', 'condition', 'playback_verified']:
                for value in sorted({str(x.get(field)) for x in data['metadata']}):
                    masks[f'{field}={value}'] = np.array([str(x.get(field)) == value for x in data['metadata']])
            if cohort == 'local':
                for role in ['main_document', 'media_endpoint']:
                    masks[f'verified_playback_{role}'] = np.array([x['playback_verified'] is True and x['role'] == role for x in data['metadata']])
            summary = {group: {name: counts(data['y'][mask], pred[mask], policy['q30'][mask])
                        for name, pred in policy.items()} for group, mask in masks.items()}
            outputs[cohort]['summaries'][seed] = summary
            print(json.dumps(dict(cohort=cohort, seed=seed, result=summary['all'])), flush=True)

    result = dict(status='diagnostic_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=plan_hash, script_sha256=r.sha256(Path(__file__)),
        new_fits=0, new_calibration_fits=0, gate_changes=0, policy_adopted=False,
        class_order=classes, models_verified=models_verified, parity=parity,
        rules=plan['candidate_rules'], cohorts=outputs,
        local_class_counts=dict(Counter(x['expected_endpoint_class'] for x in manifest['rows'])),
        limitations=plan['interpretation']+manifest['limitations']+[
            'Cached unknown label -1 can aggregate multiple types; no deployment or named-only FAR.',
            'Three seeds evaluate the same inputs, not three times as many independent examples.',
            'Two reference cohorts stay separate. Reference cropping uses stored integer IPT; producer parity with native capture remains unresolved.',
            'No latency measurements here. Both proposed rules require temporal inference on original-rejected inputs; agreement is not free.'],
        sources_sha256={str(p.relative_to(r.ROOT)): r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE / 'readout.json', result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

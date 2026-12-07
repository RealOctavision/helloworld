"""Evaluate the registered restricted pair, reusing verified full-layer readouts.

Only B_last/C_last are forwarded. A/B/C values come from the hash-pinned prior
readout on exactly the same ordered inputs. No thresholds or checkpoints fit.
"""
from datetime import datetime, timezone
from pathlib import Path
import copy
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-10-03_domain_adaptation'))
import evaluate_pilot as prior

r = prior.r
ranking_scores = prior.ranking_scores
ARMS = ['A', 'B', 'C', 'B_last', 'C_last']
CONTRASTS = [('A', 'B'), ('B', 'C'), ('A', 'C'), ('B_last', 'C_last'),
             ('B', 'B_last'), ('C', 'C_last'), ('A', 'C_last')]


def advance_decision(outputs, original_criteria, before, after):
    """Apply the original count-based development rule without changing it."""
    native = outputs['native']['summaries']
    a, b = native['split=development'][before], native['split=development'][after]
    rows = outputs['native']['rows']
    known_services = sorted({x['service'] for x in rows if x['split'] == 'development' and x['y'] >= 0})
    class_gains = {name: native['development/' + name][after]['correct_accepts'] -
                  native['development/' + name][before]['correct_accepts'] for name in known_services}
    unknown_deltas = {'native_development': b['unknown_accepts'] - a['unknown_accepts']}
    source_correct_deltas = {}
    for name in ['202505', 'QUIC22_Week47']:
        ca, cb = outputs[name]['summaries']['all'][before], outputs[name]['summaries']['all'][after]
        unknown_deltas[name] = cb['unknown_accepts'] - ca['unknown_accepts']
        source_correct_deltas[name] = cb['correct_accepts'] - ca['correct_accepts']
    checks = dict(
        native_correct_accept_gain_at_least_two=b['correct_accepts'] - a['correct_accepts'] >= 2,
        native_argmax_not_lower=b['argmax_correct'] >= a['argmax_correct'],
        native_net_correct_accept_gains_in_at_least_two_classes=sum(v > 0 for v in class_gains.values()) >= 2,
        unknown_no_increase_in_each_cohort=all(v <= 0 for v in unknown_deltas.values()),
        source_correct_accept_loss_at_most_two_in_each_cohort=all(v >= -2 for v in source_correct_deltas.values()))
    return dict(before=before, after=after, original_criteria=original_criteria,
        checks=checks, passed=all(checks.values()),
        native_correct_accept_delta=b['correct_accepts'] - a['correct_accepts'],
        native_argmax_delta=b['argmax_correct'] - a['argmax_correct'],
        native_per_class_correct_accept_deltas=class_gains,
        unknown_accept_deltas=unknown_deltas, source_correct_accept_deltas=source_correct_deltas,
        interpretation='Progression to seed confirmation only; never deployment adoption or final test validation.')


def main():
    plan_path = HERE / 'plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_training' and plan['steps'] == 100
    sources = {plan_path, Path(__file__)}

    def verify(path, digest):
        path = Path(path)
        assert r.sha256(path) == digest, f'Changed artifact: {path}'
        sources.add(path)
        return path

    def planned(key):
        return verify(r.ROOT / plan[key + '_path'], plan[key + '_sha256'])

    verify(Path(__file__), plan['evaluator_sha256'])
    verify(HERE / 'train.py', plan['trainer_sha256'])
    base_plan_path = planned('base_plan')
    base_readout_path = planned('base_readout')
    base_design_path = planned('base_design')
    base_summary_path = planned('base_summary')
    planned('base_trainer')
    planned('base_schedule')
    manifest_path = planned('input_manifest')
    inputs_path = planned('inputs')
    base_plan, base, design, manifest = [r.READ(p) for p in
        [base_plan_path, base_readout_path, base_design_path, manifest_path]]
    assert base['status'] == 'development_evaluation_complete'
    assert not base['test_readout_performed'] and not base['policy_adopted']
    assert base_plan['inputs_sha256'] == manifest['inputs_sha256'] == plan['inputs_sha256']
    assert base_plan['input_manifest_sha256'] == plan['input_manifest_sha256']
    assert base_plan['design_sha256'] == plan['base_design_sha256']
    assert base_plan['advance_criterion'] == plan['advance_criterion']
    # The previous admission/capture proof is preserved by the exact saved
    # readout and manifest hashes. Verify current inference inputs and code,
    # without repeating the already passed packet/certificate reconstruction.
    for path in [base_plan_path, base_design_path, base_summary_path, manifest_path, inputs_path, Path(prior.__file__)]:
        verify(path, base['sources_sha256'][str(path.relative_to(r.ROOT))])

    folder = HERE / plan['output_dir']
    summary_path = folder / 'summary.json'
    summary = r.READ(summary_path)
    sources.add(summary_path)
    assert summary['status'] == 'complete', 'Both registered fits must finish before evaluation'
    assert set(summary['arms']) == {'B_last', 'C_last'}
    identity = summary['identity']
    assert identity['plan_sha256'] == r.sha256(plan_path)
    assert identity['trainer_sha256'] == plan['trainer_sha256']
    verify(folder / 'training_register.json', identity['training_register_sha256'])
    for key in ['input_manifest_sha256', 'inputs_sha256', 'base_schedule_sha256']:
        if key in identity:
            assert identity[key] == plan[key]

    protocol_path = r.HERE / 'frozen_protocol.json'
    verify(protocol_path, design['initial_model']['protocol_sha256'])
    protocol = r.READ(protocol_path)
    for module in [r, r.g, r.runner, r.runner.legacy, __import__('run_deadline_score_probe')]:
        path = Path(module.__file__)
        key = str(path.relative_to(r.ROOT))
        digest = protocol['sources'].get(key, {}).get('sha256', base['sources_sha256'].get(key))
        assert digest is not None
        verify(path, digest)
    classes = protocol['class_order']
    assert classes == manifest['class_order'] == base['class_order']
    calibration = protocol['seeds']['42']['calibration']
    assert calibration == base['calibration']
    with np.load(inputs_path, allow_pickle=False) as f:
        data = {key: f[key] for key in f.files}
    metadata = manifest['rows']
    assert len(metadata) == 33 and data['X'].shape == (33, 3, 30)
    assert data['X'].dtype == np.int32
    assert set(row['split'] for row in metadata) == {'train', 'development'}
    assert np.array_equal(data['y'], [row['y'] for row in metadata])
    assert sum(row['split'] == 'train' for row in metadata) == 18
    assert sum(row['split'] == 'development' and row['y'] >= 0 for row in metadata) == 9
    assert sum(row['split'] == 'development' and row['y'] < 0 for row in metadata) == 6
    cohorts = {'native': dict(X=data['X'], meta=metadata, batch=1)}
    for name in ['202505', 'QUIC22_Week47']:
        rel = f'experiments/2026-10-01_autoloop/current_runtime_results/deadline_temporal_gate_cpu_cost/{name}_half_pool.npz'
        path = verify(r.ROOT / rel, base['sources_sha256'][rel])
        with np.load(path, allow_pickle=False) as f:
            pool = {key: f[key] for key in f.files}
        assert len(pool['y']) == 512 and (pool['y'] < 0).sum() == 256
        meta = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference')
            for i, y in zip(pool['id'], pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'], 500), meta=meta, batch=64)

    outputs = {}
    reuse = []
    for name, c in cohorts.items():
        old_rows = base['cohorts'][name]['rows']
        assert len(old_rows) == len(c['meta'])
        assert len({row['id'] for row in old_rows}) == len(old_rows)
        assert [{k: v for k, v in row.items() if k != 'models'} for row in old_rows] == c['meta']
        assert all(set(row['models']) == {'A', 'B', 'C'} for row in old_rows)
        outputs[name] = dict(rows=copy.deepcopy(old_rows))
        c['tensor'] = torch.from_numpy(r.runner.clip(c['X']))
        reuse.append(dict(cohort=name, rows=len(old_rows), metadata_order_exact=True,
            stored_arms=['A', 'B', 'C'], stored_model_outputs_exact=True,
            baseline_neural_forward_repeated=False))

    info = protocol['seeds']['42']['models']['original']
    verify(r.ROOT / info['checkpoint_path'], info['checkpoint_sha256'])
    for key in ['config_source', 'metrics_source', 'class_order_source']:
        rel = info[key]
        verify(r.ROOT / rel, protocol['sources'][rel]['sha256'])
    run = r.ROOT / info['run_dir']
    initial, _, _ = r.g.load_run(run.parents[2], run, 'cpu')
    prefixes = tuple(plan['trainable_prefixes'])
    selected = {name for name, _ in initial.named_parameters() if name.startswith(prefixes)}
    assert sum(p.numel() for name, p in initial.named_parameters() if name in selected) == plan['expected_trainable_parameters']
    frozen_parameters = {name: p for name, p in initial.named_parameters() if name not in selected}
    initial_buffers = dict(initial.named_buffers())
    invariants = {}
    for arm in ['B_last', 'C_last']:
        metrics_path = folder / arm / 'metrics.json'
        metrics = r.READ(metrics_path)
        sources.add(metrics_path)
        assert metrics == summary['arms'][arm]
        assert metrics['identity'] == identity
        assert metrics['status'] == 'complete' and metrics['steps'] == 100
        assert metrics['trainable_parameters'] == plan['expected_trainable_parameters']
        assert all(metrics[key] for key in ['bn_buffers_unchanged', 'frozen_parameters_unchanged',
            'finite_state', 'training_modes_match_full', 'dropout_rng_matches_full', 'first_step_losses_match_full'])
        checkpoint = verify(r.ROOT / metrics['checkpoint_path'], metrics['checkpoint_sha256'])
        assert checkpoint.resolve() == (folder / arm / 'last.pt').resolve()
        model = copy.deepcopy(initial)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        parameters = dict(model.named_parameters())
        buffers = dict(model.named_buffers())
        assert all(torch.equal(parameters[name], value) for name, value in frozen_parameters.items())
        assert all(torch.equal(buffers[name], value) for name, value in initial_buffers.items())
        assert any(not torch.equal(parameters[name], dict(initial.named_parameters())[name]) for name in selected)
        invariants[arm] = dict(frozen_parameters_exact=True, all_buffers_exact=True,
            trainable_parameter_count=plan['expected_trainable_parameters'], selected_weights_changed=True)
        model.eval().requires_grad_(False)
        for name, c in cohorts.items():
            x, batch = c['tensor'], c['batch']
            logits = torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])
            assert logits.shape == (len(x), 20) and torch.isfinite(logits).all()
            pred = logits.argmax(1).numpy()
            entropy = np.asarray(ranking_scores(logits, calibration['temperature'])['entropy'])
            accepted = entropy >= calibration['accept_threshold']
            final = np.where(accepted, pred, -1)
            z = logits.numpy()
            for i, row in enumerate(outputs[name]['rows']):
                label = row['y']
                row['models'][arm] = dict(argmax_index=int(pred[i]), argmax=classes[pred[i]],
                    entropy_score=float(entropy[i]), accepted=bool(accepted[i]),
                    prediction_index=int(final[i]), prediction=classes[final[i]] if final[i] >= 0 else 'REJECT',
                    true_rank=int(1 + (z[i] > z[i, label]).sum()) if label >= 0 else None)
        del model

    for name, out in outputs.items():
        rows = out['rows']
        groups = {'all': rows}
        for key in ['split', 'service', 'role', 'workload']:
            for value in sorted({x[key] for x in rows}):
                groups[key + '=' + value] = [x for x in rows if x[key] == value]
        if name == 'native':
            for split in ['train', 'development']:
                for service in sorted({x['service'] for x in rows}):
                    groups[f'{split}/{service}'] = [x for x in rows if x['split'] == split and x['service'] == service]
            out['session_groups'] = {sid: dict(split=rs[0]['split'], service=rs[0]['service'], n=len(rs),
                counts={arm: prior.count(rs, arm) for arm in ARMS})
                for sid in sorted({x['capture_id'] for x in rows})
                for rs in [[x for x in rows if x['capture_id'] == sid]]}
        out['summaries'] = {group: {arm: prior.count(rs, arm) for arm in ARMS} for group, rs in groups.items()}
        out['paired'] = {group: {f'{a}_to_{b}': prior.paired(rs, a, b) for a, b in CONTRASTS}
            for group, rs in groups.items()}
        for group, old in base['cohorts'][name]['summaries'].items():
            assert {arm: out['summaries'][group][arm] for arm in ['A', 'B', 'C']} == old
        print(json.dumps(dict(cohort=name, summaries={key: values for key, values in out['summaries'].items()
            if key in ['all', 'split=development', 'split=train']})), flush=True)

    decisions = {f'{a}_to_{b}': advance_decision(outputs, base_plan['advance_criterion'], a, b)
        for a, b in [('B', 'C'), ('B_last', 'C_last')]}
    result = dict(status='development_evaluation_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        new_neural_fits=2, new_evaluated_arms=['B_last', 'C_last'], reused_arms=['A', 'B', 'C'],
        optimization_steps_per_arm=100, model_seed=42, gate_changes=0, calibration_fits=0,
        test_readout_performed=False, policy_adopted=False, calibration=calibration, class_order=classes,
        base_readout_sha256=plan['base_readout_sha256'], baseline_reuse=reuse,
        prior_frozen_baseline_parity=base['parity'], parameter_invariants=invariants,
        decisions=decisions, cohorts=outputs,
        limitations=base['limitations'] + [
            'Adaptive followup on the same observed development inputs; no new independent evaluation sample.',
            'Only seed42; restricting gradients leaves the original train-mode/dropout behavior unchanged.',
            'Full-layer and restricted B/C pairs start from the same frozen A and share the saved step schedule.',
            'Advance criteria concern whether to repeat seeds; they do not authorize adopting a policy.',
            'Source cached y=-1 is an aggregate outside group, not named-only false-accept rate.'],
        sources_sha256={str(p.relative_to(r.ROOT)): r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE / 'readout.json', result)
    print(json.dumps(dict(decisions=decisions)), flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

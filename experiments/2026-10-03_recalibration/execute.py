"""Replay and apply one hash-registered February-only calibration recipe.

No optimizer, model selection, new native captures, or development threshold fit.
Both calibrations are frozen before any newly calibrated development scores.
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import copy
import hashlib
import json
import platform
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-10-03_restricted_adaptation'))
import evaluate as restricted

prior, r = restricted.prior, restricted.r
from student_lab import parameter_digest

ARMS = ['A', 'B', 'C', 'B_cal', 'C_cal']
CONTRASTS = [('B', 'C'), ('B_cal', 'C_cal'), ('B', 'B_cal'), ('C', 'C_cal')]
PROPOSAL = HERE.parent / '2026-10-03_restricted_adaptation/next_recalibration_plan.json'
now = lambda: datetime.now(timezone.utc).isoformat()
relative = lambda path: str(Path(path).relative_to(r.ROOT))
write = r.runner.atomic_json


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def register():
    assert not (HERE / 'plan.json').exists()
    proposal = r.READ(PROPOSAL)
    sources = {value['path']: value['sha256'] for value in proposal['sources'].values()}
    sources[relative(PROPOSAL)] = r.sha256(PROPOSAL)
    protocol_path = r.HERE / 'frozen_protocol.json'
    protocol = r.READ(protocol_path)
    sources[relative(protocol_path)] = r.sha256(protocol_path)
    info = protocol['seeds']['42']['models']['original']
    for key in ['config_source', 'metrics_source', 'class_order_source']:
        path = info[key]
        sources[path] = protocol['sources'][path]['sha256']
    sources[info['checkpoint_path']] = info['checkpoint_sha256']
    sources['experiments/2026-10-03_domain_adaptation/training_plan.json'] = r.sha256(HERE.parent / '2026-10-03_domain_adaptation/training_plan.json')
    for module in list(sys.modules.values()):
        filename = getattr(module, '__file__', None)
        if filename:
            path = Path(filename).resolve()
            if path.is_file() and path.suffix == '.py' and path.is_relative_to(r.ROOT) and '.venv' not in path.parts:
                sources.setdefault(relative(path), r.sha256(path))
    for rel, digest in sources.items():
        assert r.sha256(r.ROOT / rel) == digest, rel
    plan = dict(status='registered_before_calibration', registered_utc=now(),
        proposal_path=relative(PROPOSAL), proposal_sha256=r.sha256(PROPOSAL),
        executor_sha256=r.sha256(Path(__file__)), sources_sha256=sources,
        recipe=proposal['recipe'], provenance=proposal['provenance'],
        advance_criterion=proposal['original_count_guard'], model_seed=42,
        new_neural_fits=0, new_scalar_temperature_fits=2, historical_scalar_fit_reproduction=1,
        inference_performed_before_registration=False, output_dir='runs',
        fit_batch=64, native_batch=1, reference_batch=64,
        tolerances=dict(A_temperature_atol=2e-6, A_gate_atol=1e-6, old_score_atol=2e-6),
        runtime=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
            device='cpu', dtype='float32', threads=1, interop_threads=1, nnpack=False),
        limitations=[proposal['provenance']['interpretation'],
            'Adaptive diagnostic on previously observed development inputs; not independent validation.',
            'Original fixed-gate failures remain failures; calibration changes define a separate comparison.',
            'Positive scalar calibration cannot repair wrong raw argmax classes.',
            'No final heldout test, deployment adoption, or threshold sweep.'])
    write(HERE / 'plan.json', plan)
    print(json.dumps(dict(status=plan['status'], plan_sha256=r.sha256(HERE / 'plan.json'), sources=len(sources))), flush=True)


def score_rows(rows, arm, logits, temperature, gate, classes):
    pred = logits.argmax(1).numpy()
    score = np.asarray(prior.ranking_scores(logits, temperature)['entropy'])
    accepted = score >= gate
    z = logits.numpy()
    for i, row in enumerate(rows):
        y, final = row['y'], int(pred[i]) if accepted[i] else -1
        row['models'][arm] = dict(argmax_index=int(pred[i]), argmax=classes[pred[i]],
            entropy_score=float(score[i]), accepted=bool(accepted[i]), prediction_index=final,
            prediction=classes[final] if final >= 0 else 'REJECT',
            true_rank=int(1 + (z[i] > z[i, y]).sum()) if y >= 0 else None)


def main():
    started = time.perf_counter()
    plan_path = HERE / 'plan.json'
    plan = r.READ(plan_path)
    assert plan['status'] == 'registered_before_calibration'
    assert r.sha256(Path(__file__)) == plan['executor_sha256']
    for rel, digest in plan['sources_sha256'].items():
        assert r.sha256(r.ROOT / rel) == digest, f'Changed registered source: {rel}'
    folder = HERE / plan['output_dir']
    folder.mkdir(exist_ok=False)
    proposal = r.READ(PROPOSAL)
    source = lambda name: r.ROOT / proposal['sources'][name]['path']
    protocol = r.READ(r.HERE / 'frozen_protocol.json')
    classes, old = protocol['class_order'], protocol['seeds']['42']['calibration']
    baseline = r.READ(source('old_readout'))
    summary = r.READ(source('training_summary'))
    assert summary['status'] == 'complete'
    assert baseline['calibration'] == old and baseline['class_order'] == classes
    val, saved = load_npz(source('calibration_data')), load_npz(source('A_saved_validation_logits'))
    assert len(val['y']) == 4000 and len(np.unique(val['id'])) == 4000
    assert np.array_equal(np.bincount(val['y'], minlength=20), np.full(20, 200))
    assert np.char.startswith(val['date'], '202502').all()
    assert all(np.array_equal(val[key], saved[key]) for key in ['id', 'y'])
    val_x = r.cropped(val['X'], 500)
    val_digest = hashlib.sha256(np.ascontiguousarray(val_x, dtype='<i4').tobytes()).hexdigest()
    assert val_digest == plan['provenance']['raw500_little_endian_int32_sha256']
    a_logits = torch.from_numpy(saved['logits'])
    assert np.array_equal(a_logits.argmax(1).numpy(), saved['pred'])
    ta, afit = r.g.temperature_fit(a_logits, val['y'])
    ascore = np.asarray(prior.ranking_scores(a_logits, ta)['entropy'])
    agate = float(np.quantile(ascore, .1, method='lower'))
    assert abs(ta - old['temperature']) <= plan['tolerances']['A_temperature_atol']
    assert abs(agate - old['accept_threshold']) <= plan['tolerances']['A_gate_atol']
    assert int((ascore >= agate).sum()) == 3601
    assert np.array_equal(ascore >= agate, saved['entropy'] >= old['accept_threshold'])
    np.testing.assert_allclose(ascore, saved['entropy'], atol=plan['tolerances']['old_score_atol'], rtol=0)
    a_replay = dict(status='passed', temperature=ta, entropy_gate=agate, fit=afit,
        accepted=3601, rows=4000, id_y_pred_exact=True, accepted_exact=True,
        temperature_abs_error=abs(ta-old['temperature']), gate_abs_error=abs(agate-old['accept_threshold']),
        max_entropy_abs_error=float(np.max(np.abs(ascore-saved['entropy']))), new_neural_forward=False)
    write(folder / 'A_recipe_replay.json', a_replay)
    print(json.dumps(dict(stage='A_recipe_replay', result=a_replay)), flush=True)

    info = protocol['seeds']['42']['models']['original']
    run = r.ROOT / info['run_dir']
    initial, config, _ = r.g.load_run(run.parents[2], run, 'cpu')
    assert config.get('drop') is None
    models, digests, calibrations, inference = {}, {}, {}, []
    tensors = {'February': torch.from_numpy(r.runner.clip(val_x))}

    def forward(arm, cohort, tensor, batch, ids, y):
        began = time.perf_counter()
        model = models[arm]
        logits = torch.cat([model(tensor[i:i+batch]) for i in range(0, len(tensor), batch)])
        assert logits.shape == (len(tensor), 20) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
        path = folder / f'{arm}_{cohort}_logits.npz'
        np.savez_compressed(path, id=np.asarray(ids), y=np.asarray(y), logits=logits.numpy())
        inference.append(dict(arm=arm, cohort=cohort, n=len(tensor), batch=batch,
            path=relative(path), sha256=r.sha256(path), seconds=time.perf_counter()-began))
        assert parameter_digest(model) == digests[arm]
        return logits

    for arm in ['B', 'C']:
        checkpoint = source(arm + '_checkpoint')
        assert r.sha256(checkpoint) == summary['arms'][arm]['checkpoint_sha256']
        model = copy.deepcopy(initial)
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        model.eval().requires_grad_(False)
        assert not any(m.training for m in model.modules())
        models[arm], digests[arm] = model, parameter_digest(model)
        logits = forward(arm, 'February', tensors['February'], plan['fit_batch'], val['id'], val['y'])
        temperature, fit = r.g.temperature_fit(logits, val['y'])
        scores = np.asarray(prior.ranking_scores(logits, temperature)['entropy'])
        gate = float(np.quantile(scores, .1, method='lower'))
        calibrations[arm + '_cal'] = dict(temperature=temperature, accept_threshold=gate, threshold=gate,
            score='entropy', fit=fit, rows=4000, accepted=int((scores >= gate).sum()),
            known_retention=float((scores >= gate).mean()), before_nll=fit['before_nll'], after_nll=fit['after_nll'],
            argmax_correct=int((logits.argmax(1).numpy()==val['y']).sum()),
            calibration_population_sha256=proposal['sources']['calibration_data']['sha256'],
            checkpoint_sha256=r.sha256(checkpoint), target_known_retention=.9, gate_quantile=.1,
            quantile_method='lower', acceptance_comparator='>=', labels_used='February known only')
    frozen = dict(status='frozen_before_recalibrated_development_readout', frozen_utc=now(),
        plan_sha256=r.sha256(plan_path), executor_sha256=plan['executor_sha256'],
        A_recipe_replay=a_replay, arms=calibrations,
        calibration_logits_sha256={x['path']: x['sha256'] for x in inference},
        model_state_sha256=digests, development_outputs_recalibrated_before_freeze=False)
    write(folder / 'frozen_calibration.json', frozen)
    frozen_digest = r.sha256(folder / 'frozen_calibration.json')
    print(json.dumps(dict(stage='calibrations_frozen', frozen_sha256=frozen_digest, arms=calibrations)), flush=True)

    native, manifest = load_npz(source('native_inputs')), r.READ(source('native_manifest'))
    metadata = manifest['rows']
    assert classes == manifest['class_order'] and len(metadata) == 33
    assert native['X'].shape == (33, 3, 30) and native['X'].dtype == np.int32
    assert np.array_equal(native['y'], [row['y'] for row in metadata])
    assert sum(x['split']=='train' for x in metadata) == 18
    cohorts = {'native': dict(X=native['X'], meta=metadata, batch=plan['native_batch'])}
    for name, key in [('202505', '202505_reference'), ('QUIC22_Week47', 'QUIC22_reference')]:
        pool = load_npz(source(key))
        assert len(pool['y']) == 512 and (pool['y']<0).sum() == 256
        meta = [dict(id=f'{name}/{str(i)}', y=int(y), service=classes[y] if y >= 0 else 'cached_unknown',
            role='cached_connection', split='source_reference', workload='source_reference')
            for i, y in zip(pool['id'], pool['y'])]
        cohorts[name] = dict(X=r.cropped(pool['X'], 500), meta=meta, batch=plan['reference_batch'])
    outputs, parity, new_logits = {}, [], {}
    for name, cohort in cohorts.items():
        rows = baseline['cohorts'][name]['rows']
        assert [{k:v for k,v in row.items() if k != 'models'} for row in rows] == cohort['meta']
        assert len({row['id'] for row in rows}) == len(rows)
        outputs[name] = dict(rows=copy.deepcopy(rows))
        tensor = torch.from_numpy(r.runner.clip(cohort['X']))
        for arm in ['B', 'C']:
            logits = forward(arm, name, tensor, cohort['batch'], [x['id'] for x in rows], [x['y'] for x in rows])
            scores = np.asarray(prior.ranking_scores(logits, old['temperature'])['entropy'])
            pred, accepted = logits.argmax(1).numpy(), scores >= old['accept_threshold']
            previous = [row['models'][arm] for row in rows]
            expected_scores = np.array([x['entropy_score'] for x in previous])
            assert np.array_equal(pred, [x['argmax_index'] for x in previous])
            assert np.array_equal(accepted, [x['accepted'] for x in previous])
            assert np.array_equal(np.where(accepted, pred, -1), [x['prediction_index'] for x in previous])
            np.testing.assert_allclose(scores, expected_scores, atol=plan['tolerances']['old_score_atol'], rtol=0)
            parity.append(dict(cohort=name, arm=arm, rows=len(rows), metadata_order_exact=True,
                argmax_exact=True, accepted_exact=True, final_prediction_exact=True,
                max_entropy_abs_error=float(np.max(np.abs(scores-expected_scores)))))
            new_logits[name, arm] = logits
    write(folder / 'old_gate_replay.json', dict(status='passed_before_new_development_scoring', completed_utc=now(), parity=parity))
    assert r.sha256(folder / 'frozen_calibration.json') == frozen_digest
    # Only now may the new fixed calibrations touch development logits.
    for name, out in outputs.items():
        rows = out['rows']
        for arm in ['B', 'C']:
            cal = calibrations[arm+'_cal']
            score_rows(rows, arm+'_cal', new_logits[name,arm], cal['temperature'], cal['accept_threshold'], classes)
        groups = {'all': rows}
        for key in ['split', 'service', 'role', 'workload']:
            for value in sorted({x[key] for x in rows}):
                groups[key+'='+value] = [x for x in rows if x[key] == value]
        if name == 'native':
            for split in ['train', 'development']:
                for service in sorted({x['service'] for x in rows}):
                    groups[f'{split}/{service}'] = [x for x in rows if x['split']==split and x['service']==service]
            out['session_groups'] = {sid:dict(split=rs[0]['split'], service=rs[0]['service'], n=len(rs),
                counts={arm:prior.count(rs,arm) for arm in ARMS})
                for sid in sorted({x['capture_id'] for x in rows})
                for rs in [[x for x in rows if x['capture_id']==sid]]}
        out['summaries'] = {group:{arm:prior.count(rs,arm) for arm in ARMS} for group,rs in groups.items()}
        out['paired'] = {group:{f'{a}_to_{b}':prior.paired(rs,a,b) for a,b in CONTRASTS} for group,rs in groups.items()}
        for group, old_summary in baseline['cohorts'][name]['summaries'].items():
            assert {arm:out['summaries'][group][arm] for arm in ['A','B','C']} == old_summary
        print(json.dumps(dict(cohort=name, summaries={k:v for k,v in out['summaries'].items() if k in ['all','split=development','split=train']})), flush=True)
    decisions = {f'{a}_to_{b}':restricted.advance_decision(outputs, plan['advance_criterion'],a,b)
        for a,b in [('B','C'),('B_cal','C_cal')]}
    assert not decisions['B_to_C']['passed'], 'Original failure must remain unchanged'
    for arm, model in models.items():
        assert parameter_digest(model) == digests[arm]
    for rel,digest in plan['sources_sha256'].items():
        assert r.sha256(r.ROOT / rel) == digest, f'Changed registered source: {rel}'
    assert r.sha256(folder / 'frozen_calibration.json') == frozen_digest
    result = dict(status='recalibrated_development_evaluation_complete', completed_utc=now(),
        new_neural_fits=0, new_scalar_temperature_fits=2, historical_scalar_fit_reproduction=1,
        model_seed=42, test_readout_performed=False, policy_adopted=False, original_failures_preserved=True,
        plan_sha256=r.sha256(plan_path), calibration_path=relative(folder/'frozen_calibration.json'),
        calibration_sha256=frozen_digest, calibrations=calibrations, A_recipe_replay=a_replay,
        old_calibration=old, class_order=classes, parity=parity, inference=inference,
        all_state_dict_weights_and_buffers_unchanged=True, model_state_sha256=digests,
        sources_unchanged_at_end=True, cohorts=outputs, decisions=decisions,
        limitations=baseline['limitations']+plan['limitations'],
        sources_sha256=plan['sources_sha256'], total_seconds=time.perf_counter()-started)
    write(HERE/'readout.json',result)
    write(HERE/'decision.json',dict(status='separate_calibration_diagnostic_complete', completed_utc=now(),
        decisions=decisions, original_fixed_gate_failure_unchanged=True, policy_adopted=False,
        seed_confirmation_started=False, test_readout_performed=False,
        interpretation='New comparison changes both B and C calibration fairly using the original February-only recipe. Numeric guards are diagnostic, not adoption.',
        readout_sha256=r.sha256(HERE/'readout.json'), calibration_sha256=frozen_digest))
    print(json.dumps(dict(status=result['status'], decisions=decisions, total_seconds=result['total_seconds'])), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--register', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        register() if args.register else main()

"""Frozen three-seed endpoint consistency on twelve already collected inputs.

No new capture, fit, gate choice or seed selection. Endpoint attribution remains
independent of model predictions; these homepage diagnostics are not app accuracy.
"""
from datetime import datetime, timezone
from pathlib import Path
import sys
from urllib.parse import urlsplit

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-10-03_input_contract'))
import replay as r
from pcap_to_predictions import SERVICE_MAP

POLICIES = ['original', 'temporal', 'cascade', 'q30']
OUTCOMES = ['rejected', 'accepted_expected_endpoint', 'accepted_other_endpoint']


def main():
    protocol_path = r.HERE / 'frozen_protocol.json'
    protocol = r.READ(protocol_path)
    endpoint_path = HERE / 'endpoint_readout.json'
    endpoint = r.READ(endpoint_path)
    sources = {Path(__file__), protocol_path, endpoint_path, Path(r.__file__), SERVICE_MAP}

    def verify(relative, expected):
        path = r.ROOT / relative
        assert r.sha256(path) == expected, f'Changed source: {relative}'
        sources.add(path)

    for relative, expected in endpoint['source_sha256'].items():
        verify(relative, expected)
    # The saved inference functions must still match the frozen model protocol.
    for module in [r.g, r.runner, __import__('benchmark_deadline_temporal_gate'),
                   __import__('run_deadline_score_probe'), __import__('teacher_lab'),
                   r.runner.legacy]:
        relative = str(Path(module.__file__).relative_to(r.ROOT))
        verify(relative, protocol['sources'][relative]['sha256'])

    inputs = []
    readouts = {}
    for experiment in ['2026-10-03_document_probe', '2026-10-03_spotify_repeats']:
        base = HERE.parent / experiment
        readouts[experiment] = r.READ(base / 'readout.json')
        plan = r.READ(base / 'plan.json')
        assert r.sha256(protocol_path) == plan['model_protocol_sha256']
        sources.add(base / 'plan.json')
    for row in endpoint['rows']:
        previous, = [item for item in readouts[row['experiment']]['rows'] if item['folder'] == row['folder']]
        assert previous['status'] == 'diagnostic_complete'
        proof = previous['protocol_evidence']
        assert proof['admitted'] and proof['session_hosts'] == [row['verified_host']]
        expected, = r.domain_candidates(row['verified_host'])
        assert expected == row['expected_endpoint_class']
        plan = r.READ(HERE.parent / row['experiment'] / 'plan.json')
        assert urlsplit(plan['urls'][previous['service']]).hostname == row['verified_host']
        assert expected in protocol['class_order']
        folder = HERE.parent / row['experiment'] / 'captures' / row['folder']
        for filename, key in [('capture.pcap', 'pcap_sha256'), ('client.json', 'client_sha256'), ('netlog.json', 'netlog_sha256')]:
            verify(str((folder / filename).relative_to(r.ROOT)), row['sources'][key])
        path = folder / 'frozen_500ms.npy'
        x = np.load(path, allow_pickle=False)
        np.testing.assert_array_equal(x, np.array(previous['raw_ppi']))
        assert x.shape == (3, 30) and np.isfinite(x).all()
        sources.add(path)
        inputs.append(dict(experiment=row['experiment'], folder=row['folder'], condition=row['condition'],
                           expected_endpoint_class=expected, verified_host=row['verified_host'],
                           input_sha256=r.sha256(path), seeds={}, prior=previous, x=x))
    assert len(inputs) == 12 and len({(x['experiment'], x['folder']) for x in inputs}) == 12

    seed42_errors = []
    verified_models = {}
    for seed in ['42', '43', '44']:
        ref = protocol['seeds'][seed]
        models = {}
        verified_models[seed] = {}
        for role, info in ref['models'].items():
            for key in ['checkpoint_path', 'config_source', 'metrics_source', 'class_order_source']:
                relative = info[key]
                verify(relative, protocol['sources'][relative]['sha256'])
            assert r.sha256(r.ROOT / info['checkpoint_path']) == info['checkpoint_sha256']
            assert r.READ(r.ROOT / info['class_order_source'])['classes'] == protocol['class_order']
            run = r.ROOT / info['run_dir']
            models[role], _, _ = r.g.load_run(run.parents[2], run, 'cpu')
            models[role].requires_grad_(False)
            assert r.runner.legacy.CLASSES == protocol['class_order']
            verified_models[seed][role] = dict(checkpoint_sha256=info['checkpoint_sha256'], class_order_exact=True)
        for item in inputs:
            policies = {}
            for role in POLICIES:
                c = ref['temporal_calibration'] if role == 'temporal' else ref['calibration']
                primary = models['temporal' if role == 'temporal' else 'original']
                secondary = models['temporal'] if role in ['cascade', 'q30'] else None
                pred, score, accepted, _, handoff = r.predict(primary, secondary,
                    torch.from_numpy(r.runner.clip(item['x'][None])), c['temperature'],
                    c['accept_threshold'], c['handoff_threshold'] if role == 'q30' else None)
                prediction = 'REJECT' if pred[0] < 0 else protocol['class_order'][int(pred[0])]
                p = dict(prediction=prediction, entropy_score=float(score[0]), accepted=bool(accepted[0]),
                         handoff=bool(handoff[0]), accept_threshold=c['accept_threshold'],
                         endpoint_outcome='rejected' if not accepted[0] else
                         'accepted_expected_endpoint' if prediction == item['expected_endpoint_class'] else 'accepted_other_endpoint')
                policies[role] = p
                if seed == '42':
                    prior = item['prior']['policies'][role]
                    for key in ['prediction', 'accepted', 'handoff']:
                        assert p[key] == prior[key], (item['folder'], role, key)
                    error = abs(p['entropy_score'] - prior['entropy_score'])
                    assert error <= 1e-6, (item['folder'], role, error)
                    seed42_errors.append(error)
            assert policies['original']['accepted'] == policies['cascade']['accepted'] == policies['q30']['accepted']
            item['seeds'][seed] = policies
        del models

    summaries = {}
    for label, subset in [('all12', inputs), ('spotify8', [x for x in inputs if x['expected_endpoint_class'] == 'spotify']),
                          ('spotify_repeats6', [x for x in inputs if x['experiment'].endswith('spotify_repeats')])]:
        summaries[label] = {seed: {role: dict(inputs=len(subset), **{outcome: sum(
            x['seeds'][seed][role]['endpoint_outcome'] == outcome for x in subset) for outcome in OUTCOMES})
            for role in POLICIES} for seed in ['42', '43', '44']}
    for item in inputs:
        item.pop('x'); item.pop('prior')
    focused = [dict(experiment=x['experiment'], folder=x['folder'], condition=x['condition'],
                    q30={s: x['seeds'][s]['q30'] for s in ['42', '43', '44']}) for x in inputs
               if x['expected_endpoint_class'] == 'spotify' and any(
                   x['seeds'][s]['q30']['endpoint_outcome'] == 'accepted_other_endpoint' for s in ['42', '43', '44'])]
    result = dict(status='diagnostic_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        question='Do accepted-wrong Spotify endpoint cases persist across all three frozen seeds?',
        new_captures=0, new_fits=0, new_calibration_fits=0, seed_selection=False,
        seeds=['42', '43', '44'], class_order=protocol['class_order'], model_verification=verified_models,
        runtime=dict(device='cpu', torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                     batch_size=1, precision='FP32', nnpack_enabled=False),
        seed42_reproduction=dict(policy_input_comparisons=len(seed42_errors), prediction_accepted_handoff_exact=True,
                                 max_absolute_entropy_score_error=max(seed42_errors), tolerance=1e-6),
        rows=inputs, summary=summaries, focused_spotify_q30_accepted_other_cases=focused,
        scope=endpoint['scope'], limitations=[
            'Twelve fixed inputs are reused across seeds; 36 predictions do not constitute 36 independent captures.',
            'Eight Spotify sessions share one date and capture environment; accepted/rejected counts are descriptive diagnostics, not deployment error-rate estimates.',
            'Endpoint labels use controlled URL, independently admitted NetLog binding and unique frozen service-map host match; they do not label every flow in an actual app session.',
            'This is development-set seed sensitivity, not an untouched final evaluation or a reason to select the best seed.',
            'Temporal standalone has its own fixed gate. Original, cascade and q30 share the original gate within each seed.'],
        source_sha256={str(p.relative_to(r.ROOT)): r.sha256(p) for p in sorted(sources)})
    r.runner.atomic_json(HERE / 'seed_confirmation.json', result)
    print('Seed42 reproduction:', result['seed42_reproduction'])
    for seed in ['42', '43', '44']:
        print('Spotify8', seed, summaries['spotify8'][seed])
    for case in focused:
        print(case['folder'], {s: (v['prediction'], round(v['entropy_score'], 6)) for s, v in case['q30'].items()})


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

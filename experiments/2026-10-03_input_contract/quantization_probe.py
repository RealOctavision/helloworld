"""IPT-only diagnostic on the same causal PCAP prefixes and a frozen CESNET control."""
from pathlib import Path
import numpy as np
import torch
import replay as r

CONVENTIONS = ('floor_adjacent', 'rint_adjacent', 'floor_absolute_then_diff', 'float_adjacent')


def quantized_ipt(times, convention):
    times = np.asarray(times, dtype=np.int64)
    delta = np.diff(times, prepend=times[0])
    if convention == 'floor_adjacent':
        return delta // 1000
    if convention == 'rint_adjacent':
        return np.rint(delta / 1000).astype(np.int64)
    if convention == 'floor_absolute_then_diff':
        absolute = times // 1000
        return np.diff(absolute, prepend=absolute[0])
    if convention == 'float_adjacent':
        return delta / 1000
    raise ValueError(convention)


def self_check():
    times = [999, 1499, 1999, 3499, 4999]
    expected = [[0, 0, 0, 1, 1], [0, 0, 0, 2, 2], [0, 1, 0, 2, 1], [0, .5, .5, 1.5, 1.5]]
    for convention, value in zip(CONVENTIONS, expected):
        np.testing.assert_array_equal(quantized_ipt(times, convention), value)
    return 'Quantization boundaries, first IPT zero and np.rint ties-to-even verified.'


def main():
    check = self_check()
    protocol_path = r.HERE / 'frozen_protocol.json'
    previous_path = r.HERE / 'results/summary.json'
    protocol, previous = r.READ(protocol_path), r.READ(previous_path)
    assert r.sha256(protocol_path) == previous['protocol_sha256']
    ref = protocol['seeds']['42']
    calibration = ref['calibration']
    models = {}
    sources = [protocol_path, previous_path, Path(__file__), Path(r.__file__),
               r.EXPORTER/'pcap_to_predictions.py', r.LAB/'benchmark_deadline_temporal_gate.py',
               r.LAB/'run_deadline_score_probe.py', r.LAB/'run_deadline_latency_budget.py',
               r.LAB/'runner.py', r.LAB/'generalization_lab.py']
    for role, info in ref['models'].items():
        run = r.ROOT/info['run_dir']
        assert r.sha256(run/'best.pt') == info['checkpoint_sha256']
        models[role], config, _ = r.g.load_run(run.parents[2], run)
        assert config['drop'] is None
        models[role].requires_grad_(False)
        sources.extend([run/'best.pt', run/'config.json'])
    classes = protocol['class_order']
    assert classes == r.runner.legacy.CLASSES
    args = (calibration['temperature'], calibration['accept_threshold'], calibration['handoff_threshold'])
    rows = []
    for base, service in r.FIXTURES:
        folder = r.EXPORTER/'runs'/base/service
        manifest_path, pcap = folder/'analysis/manifest.json', folder/'capture.pcap'
        manifest = r.READ(manifest_path)
        assert r.sha256(pcap) == manifest['pcap_sha256']
        sources.extend([manifest_path, pcap])
        record, = r.replay_events(r.packet_events(pcap))
        assert all(t-record['times_us'][0] <= 500_000 for t in record['times_us'])
        base_input = r.to_ppi(record, set(manifest['client_ips']), deadline_ms=500)
        prior = next(row for row in previous['rows'] if row['service'] == service)['policies']['q30']
        variants = []
        for convention in CONVENTIONS:
            # Keep integer encodings on the established path; only the diagnostic float convention uses float input.
            x = base_input.astype(np.float64) if convention == 'float_adjacent' else base_input.copy()
            n = len(record['times_us'])
            x[0, :n] = quantized_ipt(record['times_us'], convention)
            np.testing.assert_array_equal(x[1:], base_input[1:])
            assert x[0, 0] == 0 and not x[:, n:].any()
            prediction, score, accepted, _, handoff = r.predict(
                models['original'], models['temporal'], torch.from_numpy(r.runner.clip(x[None])), *args)
            label = 'REJECT' if prediction[0] < 0 else classes[int(prediction[0])]
            row = dict(convention=convention, original_entropy_score=float(score[0]),
                       accepted=bool(accepted[0]), handoff=bool(handoff[0]), prediction=label,
                       temporal_prediction=label if handoff[0] else None,
                       changed_ipt_slots_vs_floor=int(np.count_nonzero(x[0] != base_input[0])),
                       encoded_elapsed_ms=float(x[0].sum()))
            if convention == 'floor_adjacent':
                np.testing.assert_array_equal(x, base_input)
                assert row['original_entropy_score'] == prior['entropy_score']
                assert all(row[k] == prior[k] for k in ['accepted', 'handoff', 'prediction'])
                row['exact_match_previous_q30'] = True
            variants.append(row)
        rows.append(dict(service=service, prefix_packets=len(record['sizes']),
                         raw_elapsed_ms=(record['times_us'][-1]-record['times_us'][0])/1000,
                         variants=variants))
    pool_path = r.LAB/'current_runtime_results/deadline_temporal_gate_cpu_cost/202505_known_pool.npz'
    plan_path = pool_path.parent/'plan.json'
    plan = r.READ(plan_path)
    case = next(c for c in plan['cases'] if c['name'] == '202505_known')
    assert r.sha256(pool_path) == case['pool_sha256']
    sources.extend([pool_path, plan_path])
    with np.load(pool_path, allow_pickle=False) as pool:
        pred, score, accepted, _, handoff = r.predict(models['original'], None,
            torch.from_numpy(r.runner.clip(r.cropped(pool['X'][:32], 500))), *args[:2])
        np.testing.assert_array_equal(pred, pool['original_pred'][:32])
        np.testing.assert_array_equal(accepted, pool['accepted'][:32])
        np.testing.assert_allclose(score, pool['entropy'][:32], atol=2e-6, rtol=2e-5)
        assert not handoff.any()
        control = dict(source=str(pool_path.relative_to(r.ROOT)), rows=32, selection='first 32 fixed pool rows',
            preprocessing='runner.clip(cropped(raw,500)); established integer dataset path',
            original_predictions_exact=True, acceptance_exact=True, accepted_count=int(accepted.sum()),
            entropy_exact=bool(np.array_equal(score, pool['entropy'][:32])),
            entropy_max_abs_error=float(np.max(np.abs(score-pool['entropy'][:32]))),
            ids=pool['id'][:32].tolist(), current_prediction=pred.tolist(),
            current_entropy=score.tolist(), saved_entropy=pool['entropy'][:32].tolist())
    all_rejected = all(not v['accepted'] for row in rows for v in row['variants'])
    result = dict(status='diagnostic_complete', seed=42, new_fits=0, new_calibrations=0,
        frozen_protocol_sha256=r.sha256(protocol_path), self_check=check, calibration=calibration,
        conventions=dict(floor_adjacent='floor(diff(raw_timestamp_us)/1000)',
                         rint_adjacent='np.rint(diff(raw_timestamp_us)/1000), ties to even',
                         floor_absolute_then_diff='diff(floor(raw_epoch_timestamp_us/1000))',
                         float_adjacent='diff(raw_timestamp_us)/1000 as floating-point ms; diagnostic only'),
        prefix_rule='Same raw first 30 nonempty payload packets at elapsed <=500000us before every encoding.',
        rows=rows, positive_control=control, all_twenty_variants_rejected=all_rejected,
        conclusion=('These four IPT encodings all reject the same five saved prefixes; pure ms quantization '
                    'among these tested conventions does not explain away the all-reject result.' if all_rejected else
                    'At least one tested IPT encoding changes acceptance; inspect per-fixture rows without changing frozen policy.'),
        limitations=['Five previously observed HTTP3 homepage fixtures are not an accuracy/generalization sample.',
                     'This does not identify the cause of low confidence or prove XS producer/PCAP input parity.',
                     'No quantization convention was selected and no frozen gate or model was changed.'],
        sources_sha256={str(path.relative_to(r.ROOT)):r.sha256(path) for path in sources})
    r.runner.atomic_json(r.HERE/'results/quantization_probe.json', result)
    for row in rows:
        print(row['service'], [(v['convention'], round(v['original_entropy_score'], 6), v['accepted']) for v in row['variants']])
    print('CONTROL', control['accepted_count'], '/ 32 accepted; max entropy error', control['entropy_max_abs_error'])
    print(result['conclusion'])


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

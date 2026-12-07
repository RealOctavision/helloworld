"""Evaluate the preregistered new-date development captures with frozen weights."""
from pathlib import Path
import numpy as np
import torch
import replay as r


def main():
    root = r.HERE/'new_date_capture'
    plan = r.READ(r.HERE/'new_date_plan.json')
    protocol = r.READ(r.HERE/'frozen_protocol.json')
    assert r.sha256(r.HERE/'frozen_protocol.json') == plan['frozen_protocol_sha256']
    captures = r.READ(root/'capture_summary.json')
    assert captures['status'] == 'complete'
    assert sorted(c['service'] for c in captures['runs']) == sorted(plan['services'])
    ref = protocol['seeds']['42']
    models = {}
    for role, info in ref['models'].items():
        run = r.ROOT/info['run_dir']
        assert r.sha256(run/'best.pt') == info['checkpoint_sha256']
        models[role], _, _ = r.g.load_run(run.parents[2], run)
        models[role].requires_grad_(False)
    rows = []
    for capture in captures['runs']:
        service = capture['service']
        folder = root/service
        row = dict(service=service, quality_pass=capture['capture_quality_pass'],
                   capture_counts=capture['capture_counts'], pcap_sha256=capture['pcap_sha256'])
        if not capture['capture_quality_pass'] or not capture['http3_response_received']:
            row['status'] = 'excluded_capture_or_protocol_quality'
            rows.append(row)
            continue
        assert r.sha256(folder/'capture.pcap') == capture['pcap_sha256']
        original, = r.parse_export((folder/'analysis/exporter.txt').read_text())
        replayed, = r.replay_events(r.packet_events(folder/'capture.pcap'))
        manifest = r.READ(folder/'analysis/manifest.json')
        client = r.READ(folder/'client.json')
        host = r.confirmed_client_host(original, client)
        assert host and original['quic_version'] and original['quic_multiplexed'] == 0
        x = r.to_ppi(replayed, set(manifest['client_ips']), deadline_ms=500)
        np.testing.assert_array_equal(x, r.to_ppi(original, set(manifest['client_ips']), deadline_ms=500))
        np.save(folder/'ppi_500ms.npy', x)
        policies = {}
        for role in ['original', 'temporal', 'cascade', 'q30']:
            c = ref['temporal_calibration'] if role == 'temporal' else ref['calibration']
            primary = models['temporal' if role == 'temporal' else 'original']
            secondary = models['temporal'] if role in ['cascade', 'q30'] else None
            upper = c['handoff_threshold'] if role == 'q30' else None
            pred, score, accepted, _, handoff = r.predict(primary, secondary,
                torch.from_numpy(r.runner.clip(x[None])), c['temperature'], c['accept_threshold'], upper)
            policies[role] = dict(prediction='REJECT' if pred[0] < 0 else protocol['class_order'][int(pred[0])],
                entropy_score=float(score[0]), accepted=bool(accepted[0]), handoff=bool(handoff[0]))
        assert policies['original']['accepted'] == policies['q30']['accepted'] == policies['cascade']['accepted']
        row.update(status='diagnostic_complete', host=host, category_candidates=r.domain_candidates(host),
            prefix_packets=len(replayed['sizes']), trigger=replayed['trigger'],
            raw_wait_ms=(replayed['ready_us']-replayed['times_us'][0])/1000,
            original_gate=ref['calibration']['accept_threshold'], policies=policies)
        rows.append(row)
        print(service, row['raw_wait_ms'], {k:v['prediction'] for k,v in policies.items()}, flush=True)
    result = dict(status='diagnostic_complete', rows=rows, new_fits=0, accuracy_evaluated=False,
        purpose=plan['purpose'], capture_started_utc=captures['started_utc'],
        frozen_protocol_sha256=plan['frozen_protocol_sha256'],
        limitations=['Five new-date development sessions, same curl client/network; not independent final validation.',
            'Domain candidates are label evidence, not adjudicated real-app ground truth.',
            'Old six-class predictions.csv is a capture-pipeline byproduct; only this readout uses frozen 20-class policies.',
            'Virtual 500ms prefix replay is not live online timing.'],
        sources_sha256={str(p.relative_to(r.ROOT)):r.sha256(p) for p in
            [Path(__file__), Path(r.__file__), r.HERE/'new_date_plan.json', root/'capture_summary.json']})
    r.runner.atomic_json(root/'frozen_readout.json', result)


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
        main()

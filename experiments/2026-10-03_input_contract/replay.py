"""Frozen-model diagnostic on saved PCAPs; no capture, training or label tuning.

Native tcpdump decodes these bounded IPv4 UDP fixtures. The virtual clock emits
at packet 30 or 500ms, including an EOF timeout. This is not a live capture SLA.
"""
import argparse
import copy
import ipaddress
import json
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LAB = ROOT / 'experiments/2026-10-01_autoloop'
EXPORTER = ROOT / 'pilot/exporter'
sys.path[:0] = [str(EXPORTER), str(LAB)]
from pcap_to_predictions import to_ppi, parse_export, sha256, confirmed_client_host, domain_candidates
from check_exporter import unit_checks, synthetic_fixture, CLIENT, SERVER
from benchmark_deadline_temporal_gate import predict
from run_deadline_latency_budget import cropped
import generalization_lab as g
import runner

READ = lambda p: json.loads(p.read_text())
FIXTURES = [(base, service) for base, services in [
    ('buffer_fix_2026-09-26', ['youtube', 'instagram', 'spotify']),
    ('local_smoke_verified_2026-09-26', ['snapchat', 'discord'])] for service in services]


def packet_events(path):
    result = subprocess.run(['/usr/sbin/tcpdump', '-tt', '-nn', '-q', '-r', str(path)],
                            text=True, capture_output=True, check=True, timeout=30)
    events = []
    # ponytail: only the saved Ethernet/IPv4 UDP fixtures; use a full decoder for other capture formats.
    pattern = r'(\d+)\.(\d{6}) IP ([0-9.]+) > ([0-9.]+): UDP, length (\d+)'
    for line in result.stdout.splitlines():
        match = re.fullmatch(pattern, line)
        if not match:
            raise ValueError('Unsupported or truncated tcpdump record: ' + line[:160])
        sec, usec, source, destination, size = match.groups()
        endpoints = []
        for endpoint in [source, destination]:
            address, port = endpoint.rsplit('.', 1)
            endpoints.append((str(ipaddress.IPv4Address(address)), int(port)))
            if not 0 <= int(port) <= 65535:
                raise ValueError('Invalid UDP port')
        if not 0 <= int(size) <= 65507:
            raise ValueError('Invalid UDP payload length')
        events.append((int(sec) * 1_000_000 + int(usec), *endpoints, int(size)))
    return events


def replay_events(events):
    """Causal event-time prefix collection. All traffic, including unconfirmed QUIC.

    Eligibility/host labels are joined after this function, never used by it.
    """
    active, completed, output = {}, set(), []
    previous = -1

    def finish(key, ready, trigger):
        record = active.pop(key)
        record.update(ready_us=ready, trigger=trigger)
        output.append(record)
        completed.add(key)

    for stamp, source, destination, size in events:
        if stamp < previous:
            raise ValueError('Decreasing capture timestamps; no silent reordering')
        previous = stamp
        for key, record in list(active.items()):
            deadline = record['times_us'][0] + 500_000
            if deadline < stamp:  # A packet exactly at the deadline is still visible.
                finish(key, deadline, '500ms')
        if not size:
            continue
        key = tuple(sorted((source, destination)))
        # ponytail: one connection per 5-tuple per short fixture; no QUIC CID migration/reuse support.
        if key in completed:
            continue
        if key not in active:
            active[key] = dict(protocol=17, src_ip=source[0], src_port=source[1],
                               dst_ip=destination[0], dst_port=destination[1],
                               sizes=[], times_us=[], directions=[])
        record = active[key]
        record['times_us'].append(stamp)
        record['sizes'].append(size)
        record['directions'].append(1 if source == (record['src_ip'], record['src_port']) else -1)
        if len(record['sizes']) == 30:
            finish(key, stamp, '30_packets')
    for key, record in list(active.items()):
        finish(key, record['times_us'][0] + 500_000, '500ms')
    return output


def self_check():
    checks = unit_checks()
    source, destination = (CLIENT, 51000), (SERVER, 443)
    events = [(100 + delta, source, destination, size) for delta, size in
              [(0, 1200), (499999, 80), (500000, 90), (500001, 100)]]
    record, = replay_events(events)
    assert record['sizes'] == [1200, 80, 90] and record['ready_us'] == 500100
    assert replay_events(events[:1])[0]['ready_us'] == 500100, 'EOF is not a flow-end signal'
    changed = events[:3] + [(900100, destination, source, 1500)]
    assert replay_events(changed) == replay_events(events)
    fast = [(100 + i * 1000, source, destination, 100) for i in range(35)]
    first, = replay_events(fast)
    assert len(first['sizes']) == 30 and first['ready_us'] == 29100
    reverse, = replay_events([(100, destination, source, 80), (200, source, destination, 90)])
    assert to_ppi(reverse, {CLIENT}, deadline_ms=500)[1, :2].tolist() == [-1, 1]
    try:
        replay_events(events[::-1])
    except ValueError:
        pass
    else:
        raise AssertionError('Timestamp disorder was accepted')
    checks += ['virtual timeout at EOF', 'future payload and direction cannot change emitted prefix',
               '30th arrival trigger, client-oriented DIR and timestamp disorder rejection']
    return checks


def main():
    protocol_path = HERE / 'frozen_protocol.json'
    protocol = READ(protocol_path)  # Must exist before any new model inference.
    out = HERE / 'results'
    out.mkdir(exist_ok=False)
    runner.atomic_json(out / 'plan.json', dict(protocol_sha256=sha256(protocol_path),
        script_sha256=sha256(Path(__file__)), adapter_sha256=sha256(EXPORTER/'pcap_to_predictions.py'),
        fixtures=FIXTURES, seed=42, policies=['original', 'temporal', 'cascade', 'q30'],
        warmups_per_flow_policy=32, samples_per_flow_policy=100, threads=1,
        new_fits=0, accuracy_evaluated=False, live_capture=False,
        timing='Event-time wait and repeated warm CPU conversion+inference separately; no live scheduler, capture or queue.',
        quantization='raw relative timestamp <=500000us, then floor adjacent IPT/1000; XS parity unresolved'))
    checks = self_check()
    synthetic, expected = synthetic_fixture(out)
    events = packet_events(synthetic)
    positive = [e for e in events if e[3] > 0]
    assert len(events) == 35 and len(positive) == 34
    assert [e[0] for e in positive[:30]] == expected['times_us']
    assert [e[3] for e in positive[:30]] == expected['sizes']
    record, = replay_events(events)
    assert record['sizes'] == expected['sizes'][:5] and record['trigger'] == '500ms'
    checks.append('native PCAP decode: 34 payload+1 empty UDP, exact first30 fields and 500ms synthetic prefix')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ref = protocol['seeds']['42']
    models = {}
    for name, info in ref['models'].items():
        run = ROOT / info['run_dir']
        assert sha256(run/'best.pt') == info['checkpoint_sha256']
        models[name], config, _ = g.load_run(run.parents[2], run)
        assert config['drop'] is None
        models[name].requires_grad_(False)
    classes = runner.legacy.CLASSES.copy()
    calibration = ref['calibration']
    temporal = ref['temporal_calibration']
    rows = []
    for base, service in FIXTURES:
        folder = EXPORTER/'runs'/base/service
        manifest = READ(folder/'analysis/manifest.json')
        pcap = folder/'capture.pcap'
        assert sha256(pcap) == manifest['pcap_sha256']
        start = time.perf_counter_ns()
        events = packet_events(pcap)
        decoded = time.perf_counter_ns()
        replays = replay_events(events)
        replayed = time.perf_counter_ns()
        original, = parse_export((folder/'analysis/exporter.txt').read_text())
        record, = replays
        positive = [e for e in events if e[3] > 0][:30]
        assert [e[0] for e in positive] == original['times_us']
        assert [e[3] for e in positive] == original['sizes']
        directions = [1 if e[1] == (original['src_ip'], original['src_port']) else -1 for e in positive]
        assert directions == original['directions']
        clients = set(manifest['client_ips'])
        raw = to_ppi(record, clients, deadline_ms=500)
        expected = to_ppi(original, clients, deadline_ms=500)
        np.testing.assert_array_equal(raw, expected)
        previous = cropped(to_ppi(original, clients)[None], 500)[0]
        np.save(out/f'{service}_500ms.npy', raw)
        client_log = READ(folder/'client.json')
        host = confirmed_client_host(original, client_log)
        assert host is not None
        policies = {}
        for role in ['original', 'temporal', 'cascade', 'q30']:
            primary = models['temporal' if role == 'temporal' else 'original']
            secondary = models['temporal'] if role in ['cascade', 'q30'] else None
            c = temporal if role == 'temporal' else calibration
            upper = calibration['handoff_threshold'] if role == 'q30' else None
            times = []
            for repeat in range(132):
                before = time.perf_counter_ns()
                x = torch.from_numpy(runner.clip(to_ppi(record, clients, deadline_ms=500)[None]))
                prepared = time.perf_counter_ns()
                result = predict(primary, secondary, x, c['temperature'], c['accept_threshold'], upper)
                finish = time.perf_counter_ns()
                if repeat >= 32:
                    times.append([(prepared-before)/1e6, (finish-prepared)/1e6, (finish-before)/1e6])
            pred, score, accepted, _, handoff = result
            timing = np.asarray(times)
            np.save(out/f'{service}_{role}_timings_ms.npy', timing)
            policies[role] = dict(prediction='REJECT' if pred[0] < 0 else classes[pred[0]],
                entropy_score=float(score[0]), accepted=bool(accepted[0]), handoff=bool(handoff[0]),
                preprocessing_mean_ms=float(timing[:,0].mean()), inference_mean_ms=float(timing[:,1].mean()),
                total_mean_ms=float(timing[:,2].mean()), total_p95_ms=float(np.percentile(timing[:,2],95)))
        assert policies['original']['accepted'] == policies['cascade']['accepted'] == policies['q30']['accepted']
        row = dict(service=service, pcap=str(pcap.relative_to(ROOT)), pcap_sha256=sha256(pcap),
            native_decode_matches_exporter=True, packet_count=len(events), prefix_packets=len(record['sizes']),
            trigger=record['trigger'], raw_wait_ms=(record['ready_us']-record['times_us'][0])/1000,
            floor_wait_underestimate_ms=(original['times_us'][-1]-original['times_us'][0])/1000-float(to_ppi(original, clients)[0].sum()),
            changed_slots_vs_legacy=int(np.count_nonzero(np.any(raw != previous, axis=0))),
            tcpdump_decode_wall_ms=(decoded-start)/1e6, replay_state_wall_ms=(replayed-decoded)/1e6,
            label_evidence=dict(host=host, candidates=domain_candidates(host),
                status='verified HTTP3 endpoint; service category not adjudicated'), policies=policies)
        rows.append(row)
        print(service, {k:(v['prediction'],round(v['entropy_score'],4)) for k,v in policies.items()}, flush=True)
    runner.atomic_json(out/'summary.json', dict(status='diagnostic_complete', checks=checks, rows=rows,
        protocol_sha256=sha256(protocol_path), source_sha256={str(p.relative_to(ROOT)):sha256(p) for p in
            [Path(__file__),EXPORTER/'pcap_to_predictions.py',EXPORTER/'check_exporter.py',LAB/'benchmark_deadline_temporal_gate.py',LAB/'run_deadline_score_probe.py']},
        new_fits=0, accuracy_evaluated=False, input_parity_with_xs='unresolved',
        limitations=['Five previously observed homepage requests, no independent accuracy or external FAR estimate.',
            'PCAP prefix replay uses virtual event time; no live capture/QUIC eligibility/scheduling/queue latency.',
            'Native decode is IPv4 UDP only; no CID migration, 5-tuple reuse, IPv6 or fragment reassembly.',
            'SNI absent; HTTP3 endpoint evidence is joined after prediction input, not an online eligibility signal.',
            'Warm repeated timings on the local CPU and five inputs are diagnostics, not population P95 or target-device SLA.']))
    print('COMPLETE: frozen model replay, five PCAPs, four policies; no accuracy claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-check', action='store_true')
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(self_check()))
    else:
        with torch.inference_mode(), torch.backends.nnpack.flags(enabled=False):
            main()

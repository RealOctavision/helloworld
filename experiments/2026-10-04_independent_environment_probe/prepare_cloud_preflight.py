"""Offline, unscored admission of N's eight cloud preflight captures.

Uses the original NetLog and raw-prefix contract. No browser, capture, model,
calibration, or training calls. Export is local and network-disabled.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import argparse
import hashlib
import json
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPORTER_IMAGE = 'sha256:a012230fb6d6eea2fb75dd80884bcacc5a451ccbe7b57ea2676a3b76a89931fe'
PINNED = {
    'experiments/2026-10-03_input_contract/replay.py': '8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19',
    'pilot/exporter/pcap_to_predictions.py': 'd1649882dcdc0c5f406c1a3e6f02a1dff925bfb6186d973f09576626341ab098',
    'experiments/2026-10-03_browser_probe/netlog_evidence.py': 'b4e9286bbc6681b5c1b8ac29324ab049a809ec7f4f838198983d3ac4567bdc46',
    'experiments/2026-10-03_input_contract/frozen_protocol.json': '127d42aff765c0811c0e49ff65a637cfa31b227ef3194ed60273cdc1144521d2',
}
sys.path[:0] = [str(HERE.parent / '2026-10-03_input_contract'), str(HERE.parent / '2026-10-03_browser_probe')]
import replay as r
from netlog_evidence import evidence as main_evidence

read = lambda p: json.loads(Path(p).read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
relative = lambda p: str(Path(p).resolve().relative_to(ROOT))


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def capture_counts(path):
    log = path.read_text()
    result = {}
    for key, phrase in [('captured', 'captured'), ('received', 'received by filter'), ('dropped', 'dropped by kernel')]:
        values = re.findall(r'^(\d+) packets? ' + phrase + r'\s*$', log, re.MULTILINE)
        result[key] = int(values[0]) if len(values) == 1 else None
    return result


def controller_reasons(client, case, client_exit):
    observations = [x for x in client.get('requests', []) if x.get('phase') == 'observation']
    mode = case['mode']
    policy = all(x.get('acknowledged') and x.get('action') ==
        ('continue' if mode == 'fullpage' or (x.get('root_frame') and x.get('resource_type') == 'Document') else 'block')
        for x in observations)
    checks = {
        'controller_exit': client_exit == 0,
        'controller_complete': client.get('status') == 'complete' and not client.get('errors'),
        'registered_target': client.get('url') == case['url'] and client.get('host') == urlsplit(case['url']).hostname
            and client.get('pinned_ipv4') == case['pinned_ipv4'] and client.get('mode') == mode,
        'full_observation': client.get('requested_observation_ms') == case['observation_ms']
            and client.get('observed_ms', -1) >= case['observation_ms'],
        'observation_fetch_policy_acknowledged': bool(observations) and policy,
        'all_fetch_acknowledged': bool(client.get('requests')) and all(x.get('acknowledged') for x in client['requests']),
        'clean_browser_exit': client.get('browser', {}).get('exit') == dict(code=0, signal=None),
        'nonroot_controller': isinstance(client.get('controller_uid'), int) and client['controller_uid'] > 0,
    }
    return [name for name, passed in checks.items() if not passed]


def exact_main_reasons(proof, case):
    reasons = list(proof.get('reasons', []))
    if not proof.get('admitted'):
        reasons.append('main_document_not_admitted')
    if proof.get('http_status') != 200:
        reasons.append('main_http3_status_not_200')
    if proof.get('server_ip') != case['pinned_ipv4']:
        reasons.append('main_peer_differs_from_pinned_ipv4')
    return sorted(set(reasons))


def export_and_prefix(folder, proof, reuse_exports):
    pcap, text_path, receipt_path = folder / 'capture.pcap', folder / 'exporter.txt', folder / 'export_receipt.json'
    if reuse_exports:
        receipt = read(receipt_path)
        assert receipt['image_id'] == EXPORTER_IMAGE and receipt['returncode'] == 0
        assert receipt['pcap_sha256'] == sha(pcap) and receipt['export_sha256'] == sha(text_path)
    else:
        image = subprocess.check_output(['docker', 'image', 'inspect', 'quic-capstone-ipfixprobe:5.8.0', '--format', '{{.Id}}'], text=True).strip()
        assert image == EXPORTER_IMAGE, 'Exporter image changed'
        command = ['docker', 'run', '--rm', '--network', 'none', '--cap-drop', 'ALL', '--read-only', '--tmpfs', '/tmp',
            '--mount', f'type=bind,src={pcap},dst=/input.pcap,readonly', '--mount', f'type=bind,src={folder},dst=/output',
            EXPORTER_IMAGE, '-i', 'pcap;file=/input.pcap', '-s', 'cache;active=300;inactive=30',
            '-p', 'pstats', '-p', 'quic', '-o', 'text;file=/output/exporter.txt;mac']
        result = subprocess.run(command, capture_output=True, text=True, timeout=45)
        (folder / 'exporter.log').write_text(result.stdout + result.stderr)
        receipt = dict(command=command, image_id=EXPORTER_IMAGE, pcap_sha256=sha(pcap),
            export_sha256=sha(text_path) if text_path.exists() else None, returncode=result.returncode)
        write(receipt_path, receipt)
        assert result.returncode == 0, 'Offline export failed'
    target = {(proof['client_ip'], proof['client_port']), (proof['server_ip'], proof['server_port'])}
    records = r.parse_export(text_path.read_text())
    matches = [x for x in records if x['protocol'] == 17 and {(x['src_ip'], x['src_port']), (x['dst_ip'], x['dst_port'])} == target]
    assert len(matches) == 1, 'Ambiguous exporter tuple'
    original, = matches
    # Foreign IPv6/subresource traffic is not a failure of the pinned IPv4 main
    # connection. Filter the original PCAP by its exact tuple before reusing the
    # unchanged IPv4 decoder; the exporter still reads the entire original PCAP.
    cip, cp, sip, sp = proof['client_ip'], proof['client_port'], proof['server_ip'], proof['server_port']
    decode_filter = f'ip and udp and ((src host {cip} and src port {cp} and dst host {sip} and dst port {sp}) or (src host {sip} and src port {sp} and dst host {cip} and dst port {cp}))'
    decoded = folder / 'main_ipv4_tuple.pcap'
    command = ['/usr/sbin/tcpdump', '-r', str(pcap), '-w', str(decoded), decode_filter]
    filtered = subprocess.run(command, capture_output=True, text=True, timeout=30)
    (folder / 'main_ipv4_tuple.log').write_text(filtered.stdout + filtered.stderr)
    assert filtered.returncode == 0, 'Main tuple PCAP decode filter failed'
    events = r.packet_events(decoded)
    flow = [e for e in events if {e[1], e[2]} == target and e[3] > 0]
    prefix = flow[:30]
    assert prefix, 'No positive-payload main connection packets'
    assert [e[0] for e in prefix] == original['times_us'], 'Timestamp prefix differs'
    assert [e[3] for e in prefix] == original['sizes'], 'Size prefix differs'
    assert [1 if e[1] == (original['src_ip'], original['src_port']) else -1 for e in prefix] == original['directions'], 'Direction prefix differs'
    replayed, = r.replay_events(prefix)
    tensor = r.to_ppi(replayed, {proof['client_ip']}, deadline_ms=500).astype(np.int32)
    np.testing.assert_array_equal(tensor, r.to_ppi(original, {proof['client_ip']}, deadline_ms=500))
    assert tensor.shape == (3, 30)
    evidence = dict(native_exporter_prefix_exact=True, times_us=original['times_us'], sizes=original['sizes'],
        directions=original['directions'], original_src_ip=original['src_ip'], original_src_port=original['src_port'],
        crop_contract='raw relative timestamp <=500000 us before adjacent IPT floor(/1000); first 30 positive-payload packets maximum',
        ready_us=replayed['ready_us'], trigger=replayed['trigger'], raw_wait_ms=(replayed['ready_us']-prefix[0][0])/1000,
        prefix_packets=int(np.count_nonzero(tensor[1])), exporter_quic_version=original['quic_version'], exporter_sni=original['sni'],
        decode_filter_command=command, original_pcap_sha256=sha(pcap), main_tuple_pcap_sha256=sha(decoded),
        post_prefix_timestamp_reversals=[dict(packet_index=i, delta_us=flow[i][0]-flow[i-1][0])
            for i in range(30, len(flow)) if flow[i][0] < flow[i-1][0]])
    return tensor, evidence, receipt


def prepare(base, reuse_exports=False):
    base = base.resolve()
    plan_path, manifest_path = base / 'plan.json', base / 'capture_manifest.json'
    plan, manifest = read(plan_path), read(manifest_path)
    assert plan['status'] == 'registered_before_any_capture'
    assert manifest['status'] == 'collection_finished_admission_pending', 'Wait for the bounded batch to finish'
    assert manifest['plan_sha256'] == sha(plan_path), 'Cloud capture plan identity changed'
    assert not plan['model_inference_permitted'] and not manifest['model_inference_permitted']
    assert plan['new_model_forwards'] == manifest['new_model_forwards'] == 0
    assert plan['all_preflight_excluded_from'] == ['train', 'development', 'finaltest']
    assert plan['capture'] == dict(filter='udp port 443', max_packets=40000, buffer_kib=65536, snaplen=0,
        promiscuous=False, immediate_mode=True, packet_buffered=True, controller_timeout_s=40, attempts_per_cell=1)
    assert plan['environment']['container_image'] is None
    assert plan['environment']['interface'] and plan['environment']['interface'] != 'any'
    planned = {case['id']: case for case in plan['sessions']}
    assert len(planned) == len(plan['sessions']) == 8
    assert {(x['service'], x['mode']) for x in planned.values()} == {
        (service, mode) for service in ['youtube', 'spotify', 'cloudflare', 'python'] for mode in ['fullpage', 'document_only']}
    for case in planned.values():
        assert case['id'] == case['session_id'] == Path(case['folder']).name
        assert case['split'] == 'preflight' and case['observation_ms'] == 10000 and not case['model_inference_permitted']
        assert case['host'] == urlsplit(case['url']).hostname
    sources = {plan_path, manifest_path, Path(__file__)}
    for name, expected in PINNED.items():
        path = ROOT / name
        assert sha(path) == expected, f'Changed pinned source: {name}'
        sources.add(path)
    for name, expected in plan['metadata_hashes'].items():
        assert Path(name).name == name
        path = base / 'metadata' / name
        assert sha(path) == expected, f'Changed cloud metadata: {name}'
        sources.add(path)
    for key, name in [('design_sha256', 'design.json'), ('controller_sha256', 'controller_colab.cjs'),
        ('capture_script_sha256', 'run_cloud_preflight.py'), ('authorization_sha256', 'sandbox_authorization.json')]:
        assert sha(base / 'metadata' / name) == sha(HERE / name) == plan[key]
        sources.add(HERE / name)
    assert sha(base / 'metadata/sandbox_cdp_smoke.json') == plan['smoke_receipt_sha256']
    assert sha(ROOT / plan['source_urls_plan']) == plan['source_urls_plan_sha256']
    sources.add(ROOT / plan['source_urls_plan'])
    classes = read(ROOT / 'experiments/2026-10-03_input_contract/frozen_protocol.json')['class_order']
    received = {case['id']: case for case in manifest['sessions']}
    assert len(received) == len(manifest['sessions']) and set(received) <= set(planned), 'Duplicate/unregistered session'
    output = HERE / 'preflight_admission'
    output.mkdir(exist_ok=False)
    sessions, rows, tensors = [], [], []
    for sid, case in planned.items():
        run = received.get(sid)
        reasons, checks = [], {}
        session = dict(capture_id=sid, split='preflight', service=case['service'], known=case['known'], mode=case['mode'],
            url=case['url'], pinned_ipv4=case['pinned_ipv4'], status='excluded', reasons=reasons,
            excluded_from=['train', 'development', 'finaltest'], model_scored=False)
        sessions.append(session)
        if run is None:
            reasons.append('registered_session_not_recorded')
            continue
        if any(run.get(key) != value for key, value in case.items()):
            reasons.append('capture_departed_from_registered_session')
        session['collector_errors'] = run.get('errors', [])
        reasons.extend('collector:' + str(error) for error in run.get('errors', []))
        if case['pinned_ipv4'] is None:
            session['dns_receipt'] = plan['dns'][case['service']]
            reasons.append('dns_failed_before_capture')
            continue
        folder = base / sid
        hashes = run.get('hashes', {})
        required = ['capture.pcap', 'capture.log', 'client.json', 'netlog.json', 'controller.log', 'client-exit.txt', 'browser-stderr.txt']
        for name in required:
            if name not in hashes:
                reasons.append('required_capture_hash_missing:' + name)
        for name, expected in hashes.items():
            path = folder / name
            if Path(name).name != name or not path.is_file() or sha(path) != expected:
                reasons.append('missing_or_changed_capture_file:' + name)
            else:
                sources.add(path)
        receipt_path = folder / 'capture_receipt.json'
        if not receipt_path.is_file():
            reasons.append('cloud_collector_receipt_missing')
        else:
            sources.add(receipt_path)
            if read(receipt_path) != run:
                reasons.append('cloud_collector_receipt_differs_from_manifest')
        if any(reason.startswith(('missing_', 'required_', 'cloud_', 'capture_departed')) for reason in reasons):
            continue
        try:
            counts = capture_counts(folder / 'capture.log')
            quality = counts['captured'] is not None and 0 < counts['captured'] < 40000 and counts['captured'] == counts['received'] and counts['dropped'] == 0
            clean_capture = run.get('capture_shutdown', {}).get('returncode') == 0
            checks.update(capture_counts=counts, capture_counts_equal_receipt=counts == run.get('counts'),
                capture_quality=quality, capture_exit_clean=clean_capture,
                capture_quality_receipt_exact=run.get('capture_quality_ok') == (quality and clean_capture))
            for name in ['capture_counts_equal_receipt', 'capture_quality', 'capture_exit_clean', 'capture_quality_receipt_exact']:
                if not checks[name]: reasons.append(name + '_failed')
            expected_command = [plan['tools']['tcpdump']['path'], '--immediate-mode', '-B', '65536', '-i', plan['environment']['interface'],
                '-p', '-n', '-s', '0', '-c', '40000', '-U', '-Z', 'root', '-w', case['folder'] + '/capture.pcap', 'udp port 443']
            if run.get('capture_command') != expected_command:
                reasons.append('capture_command_differs_from_registered_settings')
            if int((folder / 'client-exit.txt').read_text().strip()) != run.get('controller_returncode'):
                reasons.append('controller_exit_receipt_mismatch')
            client = read(folder / 'client.json')
            checks.update(client_status=client.get('status'), observed_ms=client.get('observed_ms'), fetch_counts=client.get('counts'),
                browser_exit=client.get('browser', {}).get('exit'))
            reasons.extend(controller_reasons(client, case, run.get('controller_returncode')))
            if client.get('controller_uid') != run.get('controller_uid') or run.get('controller_uid') != plan['environment']['controller_uid']:
                reasons.append('controller_uid_receipt_mismatch')
            if client.get('browser', {}).get('executable') != plan['tools']['chrome']['path']:
                reasons.append('browser_executable_receipt_mismatch')
            proof = main_evidence(folder / 'netlog.json', case['url'])
            session['main_evidence'] = proof
            reasons.extend(exact_main_reasons(proof, case))
            session['checks'] = checks
            if reasons:
                continue
            tensor, prefix, export = export_and_prefix(folder, proof, reuse_exports)
            host = proof['session_hosts'][0]
            assert host == case['host'] and proof['certificate_verified']
            mapped = r.domain_candidates(host)
            if case['known']:
                assert mapped == [case['service']] and case['service'] in classes, 'Known endpoint mapping ambiguous'
                y = classes.index(case['service'])
            else:
                assert not mapped and case['service'] not in classes, 'Outside endpoint overlaps frozen class mapping'
                y = -1
            path = output / (sid + '_500ms.npy')
            np.save(path, tensor)
            row = dict(id=sid + ':main_document:' + str(proof['session_id']), capture_id=sid, split='preflight',
                service=case['service'], known=case['known'], y=y, mode=case['mode'], workload=case['workload'], role='main_document',
                host=host, netlog_session_id=proof['session_id'], source_npy=relative(path), input_sha256=sha(path),
                tuple={key: proof[key] for key in ['client_ip', 'client_port', 'server_ip', 'server_port']},
                label_basis='Registered public main endpoint, exact certified HTTP3 200 response and stable tuple; never a model-derived label',
                excluded_from=['train', 'development', 'finaltest'], model_scored=False, **prefix)
            rows.append(row)
            tensors.append(tensor)
            sources.update([path, folder / 'exporter.txt', folder / 'export_receipt.json', folder / 'main_ipv4_tuple.pcap'])
            session.update(status='admitted_preflight_only', prefix_evidence=prefix, export_receipt=export)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, subprocess.SubprocessError) as error:
            reasons.append('admission_error:' + type(error).__name__ + ':' + str(error))
        session['reasons'] = sorted(set(reasons))
    X = np.stack(tensors).astype(np.int32) if tensors else np.empty((0, 3, 30), dtype=np.int32)
    np.savez_compressed(output / 'inputs.npz', X=X, y=np.asarray([row['y'] for row in rows], dtype=np.int64))
    result = dict(status='cloud_preflight_admission_complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        question='Unscored input-contract feasibility in the independently collected cloud environment',
        registered_sessions=8, recorded_sessions=len(received), admitted_sessions=len(rows), all_eight_admitted=len(rows) == 8,
        missing_or_failed_cells=[dict(service=s['service'], mode=s['mode'], reasons=s['reasons']) for s in sessions if s['status'] != 'admitted_preflight_only'],
        counts_by_service_mode=dict(Counter(row['service'] + '/' + row['mode'] for row in rows)),
        plan_sha256=sha(plan_path), capture_manifest_sha256=sha(manifest_path), class_order=classes,
        input_count=len(rows), inputs_path=relative(output / 'inputs.npz'), inputs_sha256=sha(output / 'inputs.npz'), rows=rows, sessions=sessions,
        cloud_collector=dict(environment=plan['environment'], tools=plan['tools'], capture=plan['capture'],
            capture_script_sha256=plan['capture_script_sha256'], controller_sha256=plan['controller_sha256']),
        new_fits=0, new_model_forwards=0, accuracy_evaluated=False, model_inference_performed=False,
        excluded_from=['train', 'development', 'finaltest'], final_test_opened=False, policy_adopted=False,
        source_sha256={relative(path): sha(path) for path in sorted(sources)},
        interpretation='Admission establishes measured transport/input-contract feasibility only, not classification accuracy or environmental representativeness.')
    write(output / 'input_manifest.json', result)
    write(HERE / 'readout.json', result)
    print(json.dumps({key: result[key] for key in ['status', 'admitted_sessions', 'all_eight_admitted', 'missing_or_failed_cells', 'new_model_forwards']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory', type=Path, help='Downloaded preflight_capture directory containing plan.json and capture_manifest.json')
    parser.add_argument('--reuse-exports', action='store_true', help='Require previously saved pinned exporter receipts; no Docker start')
    args = parser.parse_args()
    prepare(args.capture_directory, args.reuse_exports)

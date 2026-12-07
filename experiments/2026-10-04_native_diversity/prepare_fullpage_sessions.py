"""Admit captured endpoint connections and prepare raw first30-or500ms inputs.

No capture, model loading, inference, calibration, or split selection occurs here.
The default invokes the pinned offline exporter; --reuse-exports requires its
saved PCAP/output/image hash receipt and never starts Docker.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys

HERE = Path(__file__).resolve().parent.parent / '2026-10-03_domain_adaptation'
ROOT = HERE.parents[1]
BROWSER_IMAGE = 'sha256:394c5c2679ea2a2092e90e6edb07263209d6988064fbb8f2623bf993a1fc57b3'
EXPORTER_IMAGE = 'sha256:a012230fb6d6eea2fb75dd80884bcacc5a451ccbe7b57ea2676a3b76a89931fe'
PINNED_SOURCES = {
    'experiments/2026-10-03_input_contract/replay.py': '8bf9b302a539c55118976124d61cd99c0e644a3d29acd791590f0c187bba2e19',
    'pilot/exporter/pcap_to_predictions.py': 'd1649882dcdc0c5f406c1a3e6f02a1dff925bfb6186d973f09576626341ab098',
    'experiments/2026-10-03_browser_probe/netlog_evidence.py': 'b4e9286bbc6681b5c1b8ac29324ab049a809ec7f4f838198983d3ac4567bdc46',
    'experiments/2026-10-03_video_probe/media_evidence.py': '4b5fe5b425988b060bc01b01a4baa4062130d4ec3c60164aac9cca5831303811',
    'experiments/2026-10-03_video_repeats/analyze.py': '2e85c2c150b9c53f3edc540691cf4aac43807ae74d9f85ea80ebffda3ac242c3',
    'experiments/2026-10-03_input_contract/frozen_protocol.json': '127d42aff765c0811c0e49ff65a637cfa31b227ef3194ed60273cdc1144521d2',
}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_text())


def write(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def prepare(plan_path, reuse_exports=False):
    plan_path = plan_path.resolve()
    base = plan_path.parent
    plan, manifest = read(plan_path), read(base/'captures/manifest.json')
    assert manifest['status'] != 'running', 'Capture is still running; prepare after it terminates.'
    assert manifest['plan_sha256'] == sha(plan_path), 'Plan changed after capture.'
    assert plan['image_id'] == manifest['image_id'] == BROWSER_IMAGE
    script_candidates = [base/'capture_sessions_used.py', HERE/'capture_sessions.py']
    capture_scripts = [p for p in script_candidates if p.exists() and sha(p) == manifest['capture_script_sha256']]
    assert capture_scripts, 'No unchanged capture script matches the capture receipt.'
    capture_script = capture_scripts[0]
    assert len({x['id'] for x in plan['sessions']}) == len(plan['sessions'])
    sources = {plan_path, base/'captures/manifest.json', capture_script, Path(__file__)}
    for name, expected in PINNED_SOURCES.items():
        path = ROOT/name
        assert sha(path) == expected, f'Changed source: {name}'
        sources.add(path)
    for controller, expected in plan['controller_sha256'].items():
        assert sha(ROOT/controller) == expected, f'Changed controller: {controller}'
        sources.add(ROOT/controller)

    import numpy as np
    sys.path[:0] = [str(HERE.parent/'2026-10-03_input_contract'),
                   str(HERE.parent/'2026-10-03_browser_probe'), str(HERE.parent/'2026-10-03_video_probe')]
    import replay as r
    from netlog_evidence import evidence as main_evidence
    from media_evidence import evidence as media_evidence
    spec = importlib.util.spec_from_file_location('verified_video_playback', HERE.parent/'2026-10-03_video_repeats/analyze.py')
    video = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(video)
    classes = read(r.HERE/'frozen_protocol.json')['class_order']
    if not reuse_exports:
        image = subprocess.check_output(['docker', 'image', 'inspect', 'quic-capstone-ipfixprobe:5.8.0',
                                         '--format', '{{.Id}}'], text=True).strip()
        assert image == EXPORTER_IMAGE, 'Exporter image changed.'
    rows, sessions, excluded, tensors, exports = [], [], [], [], []
    planned = {case['id']: case for case in plan['sessions']}

    def exclude(case, role, reasons, **extra):
        excluded.append(dict(capture_id=case['id'], split=case['split'], service=case['service'],
            workload=case['workload'], folder=case.get('folder'), role=role, reasons=reasons, **extra))

    for case in manifest['runs']:
        assert case['id'] in planned, 'Unregistered session.'
        assert all(case[k] == value for k, value in planned[case['id']].items()), 'Session departed from plan.'
        assert case['controller_sha256'] == plan['controller_sha256'][case['controller']]
        folder = (base/'captures'/case['folder']).resolve()
        assert folder.parent == (base/'captures').resolve(), 'Unexpected capture folder.'
        integrity = []
        for name, expected in case['files_sha256'].items():
            path = folder/name
            if Path(name).name != name or not path.is_file() or sha(path) != expected:
                integrity.append('missing_or_changed_capture_file:' + name)
            else:
                sources.add(path)
        for name in ['capture.pcap', 'client.json', 'netlog.json', 'capture.log']:
            if name not in case['files_sha256']:
                integrity.append('required_capture_hash_missing:' + name)
        session = dict(capture_id=case['id'], split=case['split'], service=case['service'], known=case['known'],
            workload=case['workload'], folder=case['folder'], attempt=case['attempt'],
            capture_quality_pass=case['capture_quality_pass'], capture_counts=case['counts'],
            status='excluded', reasons=integrity)
        sessions.append(session)
        if integrity:
            exclude(case, 'all', integrity)
            continue
        client = read(folder/'client.json')
        observations = [x for x in client.get('requests', []) if x.get('phase') == 'observation']
        mode = case.get('mode', 'fullpage')
        assert mode in ['fullpage', 'document_only'], 'Unsupported registered controller mode.'
        policy_pass = all(x.get('acknowledged') and x.get('action') ==
            ('continue' if mode == 'fullpage' or (x.get('root_frame') and x.get('resource_type') == 'Document') else 'block')
            for x in observations)
        control = (case['client_exit'] == 0 and case['container_exit'] == 0
            and client.get('status') == 'complete' and not client.get('errors')
            and client.get('url') == case['url'] and client.get('host') == urlsplit(case['url']).hostname
            and client.get('pinned_ipv4') == case['pinned_ipv4'] and client.get('mode') == mode
            and client.get('requested_observation_ms') == case['observation_ms']
            and bool(observations) and policy_pass)
        counts = case['counts']
        quality = (counts.get('captured') is not None and 0 < counts['captured'] < plan['max_capture_packets']
            and counts['captured'] == counts.get('received') and counts.get('dropped') == 0)
        assert quality == case['capture_quality_pass'], 'Inconsistent quality gate.'
        main = main_evidence(folder/'netlog.json', case['url'])
        play = None
        media = None
        if case['workload'] == 'video':
            video_ids = parse_qs(urlsplit(case['url']).query).get('v', [])
            assert len(video_ids) == 1 and case['service'] == 'youtube' and case['known']
            try:
                play = video.playback(client, video_ids[0])
            except (KeyError, TypeError, ValueError, IndexError) as error:
                play = dict(admitted=False, reason='unreadable_playback_evidence', error_type=type(error).__name__)
            media = media_evidence(folder/'netlog.json', client)
        session.update(controller_pass=control, observed_ms=client.get('observed_ms'), main_evidence=main,
            playback=play, media_evidence=media)
        if not quality or not control:
            reasons = ([] if quality else ['capture_quality_failed']) + ([] if control else ['controller_failed'])
            session['reasons'] = reasons
            exclude(case, 'all', reasons)
            continue
        candidates = []
        if main['admitted'] and main['server_ip'] == case['pinned_ipv4']:
            candidates.append(('main_document', main))
        else:
            exclude(case, 'main_document', main.get('reasons') or ['main_peer_differs_from_pinned_ip'])
        if media is not None:
            if not play['admitted']:
                exclude(case, 'media_endpoint', ['target_playback_not_verified'])
            else:
                by_session = {}
                for proof in media['rows']:
                    if proof['admitted']:
                        by_session.setdefault(proof['session_id'], proof)
                    else:
                        exclude(case, 'media_response', proof['reasons'], url_sha256=proof.get('url_sha256'))
                candidates.extend(('media_endpoint', proof) for proof in by_session.values())
                if not by_session:
                    exclude(case, 'media_endpoint', media.get('reasons') or ['no_admitted_media_connections'])
        if not candidates:
            session['reasons'] = ['no_eligible_endpoint_connections']
            continue
        receipt_path = folder/'export_receipt.json'
        if reuse_exports:
            receipt = read(receipt_path)
            assert receipt['image_id'] == EXPORTER_IMAGE
            assert receipt['pcap_sha256'] == sha(folder/'capture.pcap')
            assert receipt['export_sha256'] == sha(folder/'exporter.txt')
            assert receipt['returncode'] == 0
        else:
            command = ['docker', 'run', '--rm', '--network', 'none', '--cap-drop', 'ALL', '--read-only', '--tmpfs', '/tmp',
                '--mount', f'type=bind,src={folder/"capture.pcap"},dst=/input.pcap,readonly',
                '--mount', f'type=bind,src={folder},dst=/output', EXPORTER_IMAGE,
                '-i', 'pcap;file=/input.pcap', '-s', 'cache;active=300;inactive=30',
                '-p', 'pstats', '-p', 'quic', '-o', 'text;file=/output/exporter.txt;mac']
            exported = subprocess.run(command, capture_output=True, text=True, timeout=45)
            (folder/'exporter.log').write_text(exported.stdout + exported.stderr)
            receipt = dict(command=command, image_id=EXPORTER_IMAGE, pcap_sha256=sha(folder/'capture.pcap'),
                export_sha256=sha(folder/'exporter.txt') if (folder/'exporter.txt').exists() else None,
                returncode=exported.returncode)
            write(receipt_path, receipt)
            if exported.returncode != 0:
                session['reasons'] = ['offline_export_failed']
                exclude(case, 'all', session['reasons'])
                continue
        exports.append(dict(capture_id=case['id'], folder=case['folder'], **receipt))
        sources.update([receipt_path, folder/'exporter.txt'])
        records = r.parse_export((folder/'exporter.txt').read_text())
        events = r.packet_events(folder/'capture.pcap')
        for role, proof in candidates:
            target = {(proof['client_ip'], proof['client_port']), (proof['server_ip'], proof['server_port'])}
            try:
                matching = [x for x in records if {(x['src_ip'], x['src_port']), (x['dst_ip'], x['dst_port'])} == target]
                assert len(matching) == 1, 'Ambiguous exporter tuple'
                original, = matching
                flow = [e for e in events if {e[1], e[2]} == target and e[3] > 0]
                prefix = flow[:30]
                assert prefix, 'No positive payload packets'
                assert [e[0] for e in prefix] == original['times_us'], 'Timestamp prefix differs'
                assert [e[3] for e in prefix] == original['sizes'], 'Size prefix differs'
                assert [1 if e[1] == (original['src_ip'], original['src_port']) else -1 for e in prefix] == original['directions'], 'Direction prefix differs'
                replayed, = r.replay_events(prefix)
                x = r.to_ppi(replayed, {proof['client_ip']}, deadline_ms=500).astype(np.int32)
                np.testing.assert_array_equal(x, r.to_ppi(original, {proof['client_ip']}, deadline_ms=500))
                assert x.shape == (3, 30)
                host = proof['session_hosts'][0] if role == 'main_document' else proof['host']
                mapped = r.domain_candidates(host)
                if role == 'main_document':
                    assert host == urlsplit(case['url']).hostname, 'Verified host differs from controlled endpoint'
                if case['known']:
                    assert mapped == [case['service']] and case['service'] in classes, 'Known endpoint mapping ambiguous'
                    y, endpoint = classes.index(case['service']), case['service']
                    label_basis = 'Registered known service, exact controlled main host or attributed media host, unique frozen domain mapping'
                else:
                    assert role == 'main_document' and case['workload'] in ['homepage', 'document_only', 'document', 'fullpage']
                    assert case['service'] not in classes and not mapped and plan.get('outside_label_basis')
                    y, endpoint = -1, case['service']
                    label_basis = 'Registered outside-class service and exact controlled HTTPS homepage host, certified HTTP3 response and unique tuple; service absent from frozen20 list'
            except (AssertionError, ValueError, KeyError, IndexError) as error:
                exclude(case, role, ['prefix_or_label_admission_failed'], error=str(error), netlog_session_id=proof['session_id'])
                continue
            path = folder/f"{role}_{proof['session_id']}_500ms.npy"
            np.save(path, x)
            sources.add(path)
            tensors.append(x)
            rows.append(dict(id=f"{case['folder']}:{role}:{proof['session_id']}", capture_id=case['id'],
                capture_session_id=case['id'], split=case['split'], service=case['service'], known=case['known'],
                workload=case['workload'], folder=case['folder'], role=role, session_id=proof['session_id'],
                netlog_session_id=proof['session_id'], endpoint_class=endpoint, expected_endpoint_class=endpoint,
                y=y, host=host, verified_host=host, source_npy=str(path.relative_to(ROOT)), input_sha256=sha(path),
                playback_verified=bool(play['admitted']) if play else None,
                label_proof=dict(basis=label_basis, controlled_url=case['url'], registered_service=case['service'],
                    class_index=y, mapped_candidates=mapped, certificate_verified=proof['certificate_verified'],
                    http3_response_statuses=proof['http3_response_statuses'],
                    scope='Endpoint category; not whole-app, individual media content, or advertisement identity'),
                tuple={k:proof[k] for k in ['client_ip','client_port','server_ip','server_port']},
                session_request_header_count=proof['session_request_header_count'],
                raw_wait_ms=(replayed['ready_us']-replayed['times_us'][0])/1000,
                prefix_packets=int(np.count_nonzero(x[1])), trigger=replayed['trigger'],
                native_exporter_prefix_exact=True, exporter_quic_version=original['quic_version'], exporter_sni=original['sni'],
                post_prefix_timestamp_reversals=[dict(packet_index=i, delta_us=flow[i][0]-flow[i-1][0])
                    for i in range(30,len(flow)) if flow[i][0] < flow[i-1][0]]))
        session['admitted_connection_count'] = sum(row['folder'] == case['folder'] for row in rows)
        session['status'] = 'admitted' if session['admitted_connection_count'] else 'excluded'
    attempted = {case['id'] for case in manifest['runs']}
    for case in plan['sessions']:
        if case['id'] not in attempted:
            exclude(case, 'all', ['registered_session_not_captured'])
    assert len({row['id'] for row in rows}) == len(rows)
    X = np.stack(tensors).astype(np.int32) if tensors else np.empty((0,3,30), dtype=np.int32)
    y = np.asarray([row['y'] for row in rows], dtype=np.int64)
    np.savez_compressed(base/'inputs.npz', X=X, y=y)
    result = dict(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        capture_status=manifest['status'], all_registered_sessions_captured=len(attempted)==len(plan['sessions']),
        plan_sha256=sha(plan_path), inputs_sha256=sha(base/'inputs.npz'),
        class_order=classes, input_count=len(rows), capture_sessions=len(sessions),
        registered_sessions=len(plan['sessions']), new_fits=0, inference_performed=False,
        rows=rows, sessions=sessions, excluded=excluded, exports=exports,
        counts_by_split=dict(Counter(row['split'] for row in rows)),
        counts_by_endpoint=dict(Counter(row['endpoint_class'] for row in rows)),
        source_sha256={str(path.relative_to(ROOT)):sha(path) for path in sorted(sources)},
        limitations=['Session grouping is capture_id, not NetLog connection id; keep all its connections in the registered split.',
            'Raw microsecond first30-or500ms connection prefix; official XS source quantization parity remains unresolved.',
            'NetLog endpoint identity is retrospective admission evidence, not a live eligibility/latency result.',
            'Outside labels identify explicitly controlled outside20 homepage services; no deployment-wide unknown distribution claim.',
            'Failed capture/controller/protocol/playback attempts remain excluded with reasons; main inputs may survive failed video playback.'])
    write(base/'input_manifest.json', result)
    print(json.dumps(dict(status=result['status'], inputs=len(rows), sessions=len(sessions),
        excluded=len(excluded), by_split=result['counts_by_split'], by_endpoint=result['counts_by_endpoint'])))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--reuse-exports', action='store_true', help='Use hash-bound saved export receipts; do not invoke Docker.')
    args = parser.parse_args()
    prepare(args.plan, args.reuse_exports)

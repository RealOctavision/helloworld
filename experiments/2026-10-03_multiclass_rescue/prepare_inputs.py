"""Assemble the 35 preregistered saved inputs without capture or inference.

Previous admission checks are reused only after their source hashes match. The
five curl arrays lacked saved NPY digests, so rebuild those from the pinned
exporter text, verified client endpoint and client-IP manifest before assembly.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import sys
from urllib.parse import urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'pilot/exporter'))
import pcap_to_predictions as adapter

READ = lambda p: json.loads(p.read_text())
SOURCES = {}
ROWS, ARRAYS, EXCLUDED, SOURCE_EXCLUSIONS = [], [], [], []


def verify(path, expected=None):
    path = Path(path)
    relative = str(path.relative_to(ROOT))
    actual = SOURCES.get(relative)
    if actual is None:
        actual = adapter.sha256(path)
        SOURCES[relative] = actual
    assert expected is None or actual == expected, f'Changed source: {relative}'
    return actual


def verify_sources(record):
    for relative, expected in record.get('source_sha256', record.get('sources_sha256', {})).items():
        verify(ROOT / relative, expected)


def load_verified(path):
    verify(path)
    value = READ(path)
    verify_sources(value)
    return value


def quality(counts):
    assert counts['captured'] > 0
    assert counts['captured'] == counts['received'] and counts['dropped'] == 0


def admit(row, npy, expected_hash=None, raw=None):
    digest = verify(npy, expected_hash)
    x = np.load(npy, allow_pickle=False)
    assert x.shape == (3, 30) and x.dtype == np.int32 and np.isfinite(x).all()
    assert x[0, 0] == 0 and (x[0] >= 0).all() and (x[0] <= 500).all()
    assert np.isin(x[1], [-1, 0, 1]).all() and ((x[2] >= 0) & (x[2] <= 65535)).all()
    padding = x[1] == 0
    assert (x[:, padding] == 0).all() and np.array_equal(padding, x[2] == 0)
    if padding.any():
        assert padding[np.flatnonzero(padding)[0]:].all()
    if raw is not None:
        np.testing.assert_array_equal(x, np.asarray(raw))
    candidates = adapter.domain_candidates(row['verified_host'])
    if row['known']:
        assert candidates == [row['expected_endpoint_class']]
        row['y'] = CLASSES.index(row['expected_endpoint_class'])
    else:
        # Empty map membership alone is never an unknown semantic label.
        assert row['expected_endpoint_class'] == 'discord' and row['verified_host'] == 'discord.com'
        assert row['label_evidence']['requested_service'] == 'discord'
        assert row['label_evidence']['requested_host'] == 'discord.com'
        assert row['label_evidence']['http3_client_tuple_confirmed'] is True
        assert 'discord' not in CLASSES and candidates == []
        row['y'] = -1
    row.update(source_npy=str(npy.relative_to(ROOT)), input_sha256=digest,
               domain_candidates=candidates, source_dtype=str(x.dtype),
               source_shape=list(x.shape), endpoint_label_scope='controlled_endpoint_not_whole_app',
               admitted=True)
    ROWS.append(row)
    ARRAYS.append(x)


def video_inputs():
    for experiment in ['2026-10-03_video_probe', '2026-10-03_video_repeats', '2026-10-03_video_diversity']:
        source = ROOT / 'experiments' / experiment / 'readout.json'
        data = load_verified(source)
        assert data['status'] == 'diagnostic_complete'
        for prior in data['inputs']:
            session, = [s for s in data['sessions'] if (s['experiment'], s['folder']) == (prior['experiment'], prior['folder'])]
            assert session['capture_quality_pass'] and session['controller_pass']
            quality(session['counts'])
            assert prior['native_exporter_prefix_exact']
            assert prior['playback_verified'] == session['playback']['admitted']
            base = ROOT / 'experiments' / prior['experiment']
            manifest = load_verified(base / 'captures/manifest.json')
            assert manifest['status'] == 'capture_complete'
            case, = [c for c in manifest['runs'] if c['folder'] == prior['folder']]
            folder = base / 'captures' / prior['folder']
            for filename in ['capture.pcap', 'client.json', 'netlog.json']:
                verify(folder / filename, case['files_sha256'][filename])
            assert case['capture_quality_pass'] and case['client_exit'] == 0
            quality(case['counts'])
            if prior['role'] == 'main_document':
                proof = session['main_evidence']
                host, = proof['session_hosts']
                assert urlsplit(proof['url']).hostname == host
            else:
                proofs = [p for p in session['media_evidence']['rows'] if p['admitted'] and p['session_id'] == prior['session_id']]
                assert proofs
                proof = proofs[0]
                host = proof['host']
                assert host.endswith('.googlevideo.com')
            assert proof['admitted'] and proof['certificate_verified']
            assert proof['session_id'] == prior['session_id'] and host == prior['host']
            assert prior['tuple'] == {k: proof[k] for k in ['client_ip', 'client_port', 'server_ip', 'server_port']}
            assert len(proof['observed_tuples']) == 1 and proof['tuple_session_ids'] == [prior['session_id']]
            assert prior['expected_endpoint_class'] == 'youtube'
            npy = folder / f"{prior['role']}_{prior['session_id']}_500ms.npy"
            admit(dict(id=f"video/{prior['experiment']}/{prior['folder']}/{prior['role']}/{prior['session_id']}",
                group='video', experiment=prior['experiment'], folder=prior['folder'], role=prior['role'],
                expected_endpoint_class='youtube', known=True, verified_host=host,
                playback_verified=prior['playback_verified'], session_id=prior['session_id'],
                tuple=prior['tuple'], raw_wait_ms=prior['raw_wait_ms'], prefix_packets=prior['prefix_packets'],
                saved_policies=prior['seeds'], prior_readout=str(source.relative_to(ROOT)),
                admission_basis='hash_verified_saved_capture_protocol_tuple_and_native_exporter_parity',
                label_evidence=dict(requested_service='youtube', verified_endpoint_host=host,
                    media_content_identity_not_assigned_from_domain=True)), npy, prior['input_sha256'], prior['raw_ppi'])
        # Preserve attribution failures separately; these were never planned input rows.
        for s in data['sessions']:
            for p in s['media_evidence']['rows']:
                if not p['admitted']:
                    SOURCE_EXCLUSIONS.append(dict(experiment=s['experiment'], folder=s['folder'],
                        scope='media_response_attribution', url_sha256=p.get('url_sha256'),
                        reasons=p.get('reasons', [])))


def document_inputs():
    source = ROOT / 'experiments/2026-10-03_document_probe/seed_confirmation.json'
    data = load_verified(source)
    assert data['status'] == 'diagnostic_complete' and data['class_order'] == CLASSES
    endpoint_path = source.parent / 'endpoint_readout.json'
    endpoint = load_verified(endpoint_path)
    for prior in data['rows']:
        base = ROOT / 'experiments' / prior['experiment']
        detail = load_verified(base / 'readout.json')
        row, = [r for r in detail['rows'] if r['folder'] == prior['folder']]
        ep, = [r for r in endpoint['rows'] if (r['experiment'], r['folder']) == (prior['experiment'], prior['folder'])]
        assert row['status'] == 'diagnostic_complete' and row['capture_quality_pass'] and row['controller_policy_pass']
        assert row['native_exporter_prefix_exact']
        quality(row['capture_counts'])
        proof = row['protocol_evidence']
        assert proof['admitted'] and proof['certificate_verified']
        assert proof['session_hosts'] == [prior['verified_host']] == [ep['verified_host']]
        assert len(proof['observed_tuples']) == 1 and proof['tuple_session_ids'] == [proof['session_id']]
        plan = load_verified(base / 'plan.json')
        assert urlsplit(plan['urls'][row['service']]).hostname == prior['verified_host']
        folder = base / 'captures' / prior['folder']
        for filename, key in [('capture.pcap', 'pcap_sha256'), ('client.json', 'client_sha256'), ('netlog.json', 'netlog_sha256')]:
            verify(folder / filename, ep['sources'][key])
        admit(dict(id=f"document/{prior['experiment']}/{prior['folder']}", group='document',
            experiment=prior['experiment'], folder=prior['folder'], role='main_document',
            condition=prior['condition'], expected_endpoint_class=prior['expected_endpoint_class'],
            known=True, verified_host=prior['verified_host'], playback_verified=None,
            raw_wait_ms=row['raw_wait_ms'], prefix_packets=row['prefix_packets'],
            saved_policies=prior['seeds'], prior_readout=str(source.relative_to(ROOT)),
            admission_basis='hash_verified_saved_capture_protocol_tuple_and_native_exporter_parity',
            label_evidence=dict(requested_service=prior['expected_endpoint_class'],
                requested_host=urlsplit(plan['urls'][row['service']]).hostname,
                playback_scope='not_requested_homepage_only')),
            folder / 'frozen_500ms.npy', prior['input_sha256'], row['raw_ppi'])


def curl_inputs():
    base = ROOT / 'experiments/2026-10-03_input_contract/new_date_capture'
    source = base / 'frozen_readout.json'
    data = load_verified(source)
    capture = load_verified(base / 'capture_summary.json')
    assert data['status'] == 'diagnostic_complete' and capture['status'] == 'complete'
    assert data['frozen_protocol_sha256'] == PROTOCOL_HASH
    for prior in data['rows']:
        service = prior['service']
        case, = [r for r in capture['runs'] if r['service'] == service]
        folder = base / service
        assert prior['status'] == 'diagnostic_complete' and prior['quality_pass']
        assert case['capture_quality_pass'] and case['http3_response_received']
        quality(prior['capture_counts'])
        quality(case['capture_counts'])
        assert prior['capture_counts'] == case['capture_counts']
        verify(folder / 'capture.pcap', prior['pcap_sha256'])
        assert prior['pcap_sha256'] == case['pcap_sha256']
        manifest = load_verified(folder / 'analysis/manifest.json')
        assert manifest['status'] == 'complete' and manifest['pcap_sha256'] == prior['pcap_sha256']
        verify(adapter.SERVICE_MAP, manifest['service_map_sha256'])
        verify(folder / 'client.json', manifest['client_log_sha256'])
        client = READ(folder / 'client.json')
        exporter = folder / 'analysis/exporter.txt'
        verify(exporter)
        record, = adapter.parse_export(exporter.read_text())
        host = adapter.confirmed_client_host(record, client)
        assert host == prior['host'] == urlsplit(case['url']).hostname
        assert client['url'] == case['url'] and client['http_code'] == 200 and client['exitcode'] == 0
        assert record['quic_version'] and record['quic_multiplexed'] == 0
        rebuilt = adapter.to_ppi(record, set(manifest['client_ips']), deadline_ms=500)
        npy = folder / 'ppi_500ms.npy'
        np.testing.assert_array_equal(np.load(npy, allow_pickle=False), rebuilt)
        known = service in CLASSES
        admit(dict(id=f'curl/{service}', group='curl', experiment='2026-10-03_input_contract/new_date_capture',
            folder=service, role='main_document', expected_endpoint_class=service, known=known,
            verified_host=host, playback_verified=None, raw_wait_ms=prior['raw_wait_ms'],
            prefix_packets=prior['prefix_packets'], saved_policies={'42': prior['policies']},
            prior_readout=str(source.relative_to(ROOT)),
            admission_basis='saved_pcap_hash_and_http3_client_tuple_with_exact_exporter_reconstruction',
            npy_hash_previously_recorded=False, saved_array_reconstruction_exact=True,
            label_evidence=dict(requested_service=service, requested_host=urlsplit(case['url']).hostname,
                http3_client_tuple_confirmed=True, no_redirect=True, tls_certificate_verified=True,
                outside_class_basis='controlled_discord_endpoint_and_discord_absent_from_frozen_class_order' if not known else None)),
            npy, raw=rebuilt)


if __name__ == '__main__':
    verify(Path(__file__))
    plan_path = HERE / 'plan.json'
    plan = load_verified(plan_path)
    protocol_path = ROOT / 'experiments/2026-10-03_input_contract/frozen_protocol.json'
    PROTOCOL_HASH = verify(protocol_path, plan['model_protocol_sha256'])
    CLASSES = READ(protocol_path)['class_order']
    assert len(CLASSES) == 20 and len(set(CLASSES)) == 20
    # Verify the already recorded adapter and map via saved document/curl evidence.
    verify(Path(adapter.__file__))
    video_inputs()
    document_inputs()
    curl_inputs()
    expected = {'youtube': 21, 'instagram': 3, 'spotify': 9, 'snapchat': 1, 'discord': 1}
    assert len(ROWS) == len({r['id'] for r in ROWS}) == 35
    assert dict(Counter(r['expected_endpoint_class'] for r in ROWS)) == expected
    assert dict(Counter(r['group'] for r in ROWS)) == {'video': 18, 'document': 12, 'curl': 5}
    X = np.stack(ARRAYS)
    y = np.asarray([r['y'] for r in ROWS], dtype=np.int64)
    output = HERE / 'inputs.npz'
    np.savez_compressed(output, X=X, y=y)
    check = np.load(output, allow_pickle=False)
    np.testing.assert_array_equal(check['X'], X)
    np.testing.assert_array_equal(check['y'], y)
    result = dict(status='complete', completed_utc=datetime.now(timezone.utc).isoformat(),
        planned_inputs=35, admitted_inputs=len(ROWS), rows=ROWS, excluded=EXCLUDED,
        source_exclusions=SOURCE_EXCLUSIONS, plan_sha256=verify(plan_path),
        model_protocol_sha256=PROTOCOL_HASH, class_order=CLASSES,
        inputs_sha256=adapter.sha256(output),
        output=dict(path=str(output.relative_to(ROOT)), bytes=output.stat().st_size,
                    X_dtype=str(X.dtype), X_shape=list(X.shape), y_dtype=str(y.dtype), y_shape=list(y.shape)),
        counts=dict(groups=dict(Counter(r['group'] for r in ROWS)), endpoint_classes=expected,
                    known=int((y >= 0).sum()), unknown=int((y < 0).sum())),
        source_sha256=dict(sorted(SOURCES.items())), new_captures=0, new_fits=0, inference_performed=False,
        limitations=['Already observed development endpoints; not independent validation or whole-app ground truth.',
            'First failed playback session contributes two independently attributed endpoints with playback_verified=false.',
            'One controlled Discord endpoint is the sole local unknown; no deployment unknown-accept rate is established.',
            'Video endpoint identity does not certify the content of every media byte or exclude ads from every byte.',
            'Existing native/exporter parity is reused through matching artifacts; curl arrays additionally match a fresh conversion of saved exporter records.'])
    (HERE / 'input_manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ['status', 'admitted_inputs', 'counts', 'inputs_sha256', 'output']}, indent=2))

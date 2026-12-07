"""Admit O's 48 fresh cloud sessions before scoring; preserve every failed attempt."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import argparse
import hashlib
import json
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
N_HERE = HERE.parent / '2026-10-04_independent_environment_probe'
sys.path.insert(0, str(N_HERE))
import prepare_cloud_preflight as preflight
r, read, write, sha, relative = preflight.r, preflight.read, preflight.write, preflight.sha, preflight.relative
PINNED = preflight.PINNED
capture_counts, controller_reasons = preflight.capture_counts, preflight.controller_reasons
main_evidence, exact_main_reasons, export_and_prefix = preflight.main_evidence, preflight.exact_main_reasons, preflight.export_and_prefix
DESIGN_SHA = '37395112d95d2552615a697f36ce53d1bce42f7e5fd58e3bef35b100148f4e87'
array_sha = lambda x: hashlib.sha256(np.ascontiguousarray(x, dtype='<i4').tobytes()).hexdigest()


def prepare(base, reuse_exports=False):
    base = base.resolve()
    plan_path, manifest_path = base / 'plan.json', base / 'capture_manifest.json'
    plan, manifest = read(plan_path), read(manifest_path)
    assert plan['status'] == 'registered_before_any_capture'
    assert manifest['status'] == 'collection_finished_admission_pending', 'Wait for the bounded batch to finish'
    assert manifest['plan_sha256'] == sha(plan_path), 'Cloud capture plan identity changed'
    assert not plan['model_inference_permitted'] and not manifest['model_inference_permitted']
    assert plan['new_model_forwards'] == manifest['new_model_forwards'] == 0
    assert plan['all_N_preflight_excluded_from'] == ['train', 'development', 'finaltest']
    assert plan['cohort_role'] == 'development'
    design = read(HERE / 'design.json')
    assert sha(HERE / 'design.json') == DESIGN_SHA == plan['design_sha256']
    assert plan['capture'] == dict(filter='udp port 443', max_packets=40000, buffer_kib=65536, snaplen=0,
        promiscuous=False, immediate_mode=True, packet_buffered=True, controller_timeout_s=40, attempts_per_session=1)
    assert plan['environment']['container_image'] is None
    assert plan['environment']['interface'] and plan['environment']['interface'] != 'any'
    planned = {case['id']: case for case in plan['sessions']}
    assert len(planned) == len(plan['sessions']) == 48
    assert [case['id'] for case in plan['sessions']] == [case['id'] for case in design['sessions']]
    for actual, registered in zip(plan['sessions'], design['sessions']):
        assert all(actual.get(key) == value for key, value in registered.items())
    expected_cells = Counter(case['service'] + '/' + case['mode'] for case in design['sessions'])
    assert len(expected_cells) == 16 and set(expected_cells.values()) == {3}
    for case in planned.values():
        assert case['id'] == case['session_id'] == Path(case['folder']).name
        assert case['split'] == 'development' and case['observation_ms'] == 10000 and not case['model_inference_permitted']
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
    for key, name in [('design_sha256', 'design.json'), ('controller_sha256', 'controller_deadline.cjs'),
        ('capture_script_sha256', 'run_cloud_development.py')]:
        assert sha(base / 'metadata' / name) == sha(HERE / name) == plan[key]
        sources.add(HERE / name)
    assert sha(base / 'metadata/sandbox_refresh_sandbox_cdp_smoke.json') == plan['smoke_receipt_sha256']
    fresh_smoke = read(base / 'metadata/sandbox_refresh_sandbox_cdp_smoke.json')
    assert fresh_smoke['status'] == 'diagnostics_complete' and fresh_smoke['uid'] == fresh_smoke['euid'] == 65534
    assert fresh_smoke['browser_exit'] == dict(code=0, signal=None) and fresh_smoke['public_navigation_count'] == 0
    assert fresh_smoke['browser']['executable'] == plan['tools']['chrome']['path']
    sandbox = fresh_smoke['sandbox_page']
    assert sandbox['readyState'] == 'complete' and sandbox['href'].startswith('chrome://sandbox')
    sandbox_values = dict(line.split('\t', 1) for line in sandbox['body'].splitlines() if '\t' in line)
    assert all(sandbox_values.get(key) == value for key, value in {'Layer 1 Sandbox': 'Namespace',
        'PID namespaces': 'Yes', 'Network namespaces': 'Yes', 'Seccomp-BPF sandbox': 'Yes',
        'Seccomp-BPF sandbox supports TSYNC': 'Yes'}.items())
    assert sha(base / 'metadata/N_sandbox_cdp_smoke.json') == plan['N_smoke_receipt_sha256']
    assert sha(base / 'metadata/sandbox_authorization.json') == sha(N_HERE / 'sandbox_authorization.json') == plan['N_authorization_sha256']
    n_plan_path = N_HERE / 'cloud_receipts/preflight_capture/plan.json'
    n_manifest_path = N_HERE / 'cloud_receipts/preflight_capture/capture_manifest.json'
    assert sha(base / 'metadata/N_capture_plan.json') == sha(n_plan_path)
    assert sha(base / 'metadata/N_run_cloud_preflight.py') == sha(N_HERE / 'run_cloud_preflight.py')
    assert plan['tools'] == read(n_plan_path)['tools']
    sources.update([n_plan_path, n_manifest_path, N_HERE / 'readout.json', N_HERE / 'duration_exclusion_diagnostic.json'])
    for name, expected in design['sources_sha256'].items():
        assert sha(ROOT / name) == expected, name
    preflight_runs = read(n_manifest_path)['sessions']
    preflight_ids = {x['id'] for x in preflight_runs}
    preflight_pcaps = {x['hashes']['capture.pcap'] for x in preflight_runs}
    preflight_raw = {}
    for row in read(N_HERE / 'readout.json')['rows']:
        path = ROOT / row['source_npy']
        assert sha(path) == row['input_sha256']
        preflight_raw.setdefault(array_sha(np.load(path, allow_pickle=False)), []).append(row['capture_id'])
        sources.add(path)
    excluded_diagnostic = read(N_HERE / 'duration_exclusion_diagnostic.json')
    preflight_raw.setdefault(excluded_diagnostic['tensor_bytes_sha256'], []).append(excluded_diagnostic['capture_id'])
    assert len(preflight_ids) == len(preflight_pcaps) == sum(map(len, preflight_raw.values())) == 8
    assert sha(ROOT / plan['source_urls_plan']) == plan['source_urls_plan_sha256']
    sources.add(ROOT / plan['source_urls_plan'])
    classes = read(ROOT / 'experiments/2026-10-03_input_contract/frozen_protocol.json')['class_order']
    received = {case['id']: case for case in manifest['sessions']}
    assert len(received) == len(manifest['sessions']) and set(received) <= set(planned), 'Duplicate/unregistered session'
    output = HERE / 'admitted_data'
    output.mkdir(exist_ok=False)
    sessions, rows, tensors = [], [], []
    for sid, case in planned.items():
        run = received.get(sid)
        reasons, checks = [], {}
        session = dict(capture_id=sid, split='development', service=case['service'], known=case['known'], mode=case['mode'],
            url=case['url'], pinned_ipv4=case['pinned_ipv4'], status='excluded', reasons=reasons,
            excluded_from=['train', 'finaltest'], model_scored=False)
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
        if sid in preflight_ids or hashes.get('capture.pcap') in preflight_pcaps:
            reasons.append('capture_departed_from_fresh_O_scope_preflight_reuse')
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
            row = dict(id=sid + ':main_document:' + str(proof['session_id']), capture_id=sid, split='development',
                service=case['service'], known=case['known'], y=y, mode=case['mode'], workload=case['workload'], role='main_document', repetition=case['repetition'], order=case['order'],
                host=host, netlog_session_id=proof['session_id'], source_npy=relative(path), input_sha256=sha(path),
                tuple={key: proof[key] for key in ['client_ip', 'client_port', 'server_ip', 'server_port']},
                label_basis='Registered public main endpoint, exact certified HTTP3 200 response and stable tuple; never a model-derived label',
                raw500_tensor_sha256=array_sha(tensor), raw500_equal_N_preflight_ids=preflight_raw.get(array_sha(tensor), []),
                excluded_from=['train', 'finaltest'], model_scored=False, **prefix)
            rows.append(row)
            tensors.append(tensor)
            sources.update([path, folder / 'exporter.txt', folder / 'export_receipt.json', folder / 'main_ipv4_tuple.pcap'])
            session.update(status='admitted_development', prefix_evidence=prefix, export_receipt=export)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, subprocess.SubprocessError) as error:
            reasons.append('admission_error:' + type(error).__name__ + ':' + str(error))
        session['reasons'] = sorted(set(reasons))
    X = np.stack(tensors).astype(np.int32) if tensors else np.empty((0, 3, 30), dtype=np.int32)
    np.savez_compressed(output / 'inputs.npz', X=X, y=np.asarray([row['y'] for row in rows], dtype=np.int64))
    actual_cells = Counter(row['service'] + '/' + row['mode'] for row in rows)
    cells = {key: dict(registered=count, admitted=actual_cells[key], missing=count-actual_cells[key]) for key, count in expected_cells.items()}
    complete = len(rows) == 48 and all(value['missing'] == 0 for value in cells.values())
    by_tensor = {}
    for row in rows:
        by_tensor.setdefault(row['raw500_tensor_sha256'], []).append(row['capture_id'])
    n_collisions = [dict(O_capture_id=row['capture_id'], N_capture_ids=row['raw500_equal_N_preflight_ids'],
        raw500_tensor_sha256=row['raw500_tensor_sha256']) for row in rows if row['raw500_equal_N_preflight_ids']]
    o_collisions = [dict(raw500_tensor_sha256=digest, O_capture_ids=ids) for digest, ids in by_tensor.items() if len(ids) > 1]
    result = dict(status='cloud_development_admission_frozen', completed_utc=datetime.now(timezone.utc).isoformat(),
        registered_sessions=48, recorded_sessions=len(received), admitted_sessions=len(rows), full_cohort_complete=complete,
        cohort_status='complete' if complete else 'partial', cells=cells,
        missing_or_failed_sessions=[dict(capture_id=s['capture_id'], service=s['service'], mode=s['mode'], reasons=s['reasons'])
            for s in sessions if s['status'] != 'admitted_development'],
        plan_path=relative(plan_path), plan_sha256=sha(plan_path), capture_manifest_path=relative(manifest_path),
        capture_manifest_sha256=sha(manifest_path), class_order=classes, input_count=len(rows),
        inputs_path=relative(output / 'inputs.npz'), inputs_sha256=sha(output / 'inputs.npz'),
        raw500_array_sha256=array_sha(X), rows=rows, sessions=sessions,
        preflight_leakage_check=dict(N_sessions=8, capture_session_ids_disjoint=True, original_pcaps_disjoint=True,
            no_preflight_substitution=True),
        tensor_collision_diagnostic=dict(N_matching_O_sessions=len(n_collisions), N_matches=n_collisions,
            within_O_collision_groups=o_collisions, within_O_colliding_sessions=sum(len(group['O_capture_ids']) for group in o_collisions),
            used_for_exclusion=False, interpretation='Identical quantized features do not establish capture reuse; otherwise admissible fresh sessions remain included.'),
        cloud_collector=dict(environment=plan['environment'], tools=plan['tools'], capture=plan['capture'],
            capture_script_sha256=plan['capture_script_sha256'], controller_sha256=plan['controller_sha256']),
        new_fits=0, new_model_forwards=0, accuracy_evaluated=False, model_inference_performed=False,
        admission_frozen_before_model_scores=True, excluded_from=['train', 'finaltest'], final_test_opened=False,
        policy_adopted=False, source_sha256={relative(path): sha(path) for path in sorted(sources)},
        interpretation='Input admission only. Preserve every failed session/cell and the 48-session denominator; partial inputs never constitute complete-cohort success.')
    write(output / 'input_manifest.json', result)
    write(HERE / 'admission.json', result)
    print(json.dumps({key: result[key] for key in ['status', 'admitted_sessions', 'full_cohort_complete', 'missing_or_failed_sessions', 'new_model_forwards']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory', type=Path)
    parser.add_argument('--reuse-exports', action='store_true')
    args = parser.parse_args()
    prepare(args.capture_directory, args.reuse_exports)

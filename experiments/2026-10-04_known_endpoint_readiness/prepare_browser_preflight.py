"""Strict offline admission of Q's six permanently unscored feasibility sessions."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import urlsplit

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
N_HERE = HERE.parent / '2026-10-04_independent_environment_probe'
O_HERE = HERE.parent / '2026-10-04_independent_environment_development'
N_PARSER_SHA = 'c51b99eecd6095a0a0faa2a6d8f67f48446aa4a71ca929e61ce33e7aece01d92'
EXCLUDED = ['train', 'development', 'finaltest']
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
read = lambda path: json.loads(Path(path).read_text())
relative = lambda path: str(Path(path).resolve().relative_to(ROOT))
array_sha = lambda x: hashlib.sha256(np.ascontiguousarray(x, dtype='<i4').tobytes()).hexdigest()


def prepare(base, design_sha, reuse_exports=False):
    # Verify the imported scientific contract before executing its module imports.
    assert sha(N_HERE / 'prepare_cloud_preflight.py') == N_PARSER_SHA
    spec = importlib.util.spec_from_file_location('pinned_N_admission', N_HERE / 'prepare_cloud_preflight.py')
    n = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(n)
    sys.path.insert(0, str(HERE))
    import label_contract
    base = base.resolve()
    design_path = HERE / 'browser_design.json'
    assert sha(design_path) == design_sha
    design = read(design_path)
    assert design['status'] == 'registered_before_any_Q_browser_capture'
    for name, expected in design['source_inputs_sha256'].items():
        assert sha(ROOT / name) == expected, f'Changed registered source: {name}'
    for name, expected in n.PINNED.items():
        assert sha(ROOT / name) == expected, f'Changed original input-contract source: {name}'
    plan_path, manifest_path = base / 'plan.json', base / 'capture_manifest.json'
    plan, manifest = read(plan_path), read(manifest_path)
    assert plan['status'] == 'registered_before_any_capture'
    assert manifest['status'] == 'collection_finished_admission_pending'
    assert manifest['plan_sha256'] == sha(plan_path) and plan['design_sha256'] == design_sha
    assert plan['stage'] == design['stage'] == 'Q_browser_preflight'
    assert plan['cohort_role'] == design['cohort_role'] == 'preflight_only'
    assert plan['all_preflight_excluded_from'] == design['all_preflight_excluded_from'] == EXCLUDED
    assert plan['model_inference_permitted'] is manifest['model_inference_permitted'] is False
    assert plan['new_model_forwards'] == manifest['new_model_forwards'] == 0
    assert plan['capture'] == dict(filter='udp port 443', max_packets=40000, buffer_kib=65536,
        snaplen=0, promiscuous=False, immediate_mode=True, packet_buffered=True,
        controller_timeout_s=40, attempts_per_session=1)
    assert plan['environment']['container_image'] is None
    assert plan['environment']['capture_uid'] == 0 and plan['environment']['controller_uid'] == 65534
    assert plan['environment']['interface'] and plan['environment']['interface'] != 'any'
    planned = {row['id']: row for row in plan['sessions']}
    assert len(planned) == len(plan['sessions']) == len(design['sessions']) == 6
    assert [row['id'] for row in plan['sessions']] == [row['id'] for row in design['sessions']]
    for actual, registered in zip(plan['sessions'], design['sessions']):
        assert all(actual.get(key) == value for key, value in registered.items())
        assert actual['id'] == actual['session_id'] == Path(actual['folder']).name
        assert actual['split'] == 'preflight' and actual['observation_ms'] == 10000
        assert actual['known'] is True and actual['model_inference_permitted'] is False
        assert actual['host'] == urlsplit(actual['url']).hostname
    cells = Counter((r['service'], r['mode']) for r in planned.values())
    assert cells == Counter({(service, mode): 1 for service in ['google-www', 'facebook-web', 'youtube']
                             for mode in ['fullpage', 'document_only']})
    sources = {plan_path, manifest_path, design_path, Path(__file__), N_HERE / 'prepare_cloud_preflight.py'}
    sources.update(ROOT / name for name in design['source_inputs_sha256'])
    sources.update(ROOT / name for name in n.PINNED)
    for name, expected in plan['metadata_hashes'].items():
        assert Path(name).name == name
        path = base / 'metadata' / name
        assert sha(path) == expected, f'Changed cloud metadata: {name}'
        sources.add(path)
    identity = [('design_sha256', 'browser_design.json', design_path),
                ('capture_script_sha256', 'run_browser_preflight.py', HERE / 'run_browser_preflight.py'),
                ('controller_sha256', 'controller_deadline.cjs', O_HERE / 'controller_deadline.cjs'),
                ('reused_O_runner_sha256', 'run_cloud_development.py', O_HERE / 'run_cloud_development.py'),
                ('N_authorization_sha256', 'sandbox_authorization.json', N_HERE / 'sandbox_authorization.json')]
    for key, name, local in identity:
        assert sha(base / 'metadata' / name) == sha(local) == plan[key]
    n_plan_path = N_HERE / 'cloud_receipts/preflight_capture/plan.json'
    assert sha(base / 'metadata/N_capture_plan.json') == sha(n_plan_path)
    assert sha(base / 'metadata/N_run_cloud_preflight.py') == sha(N_HERE / 'run_cloud_preflight.py')
    assert plan['tools'] == read(n_plan_path)['tools']
    assert sha(base / 'metadata/N_sandbox_cdp_smoke.json') == plan['N_smoke_receipt_sha256']
    smoke_path = base / 'metadata/sandbox_refresh_sandbox_cdp_smoke.json'
    assert sha(smoke_path) == plan['smoke_receipt_sha256']
    smoke = read(smoke_path)
    assert smoke['status'] == 'diagnostics_complete' and smoke['uid'] == smoke['euid'] == 65534
    assert smoke['browser_exit'] == dict(code=0, signal=None) and smoke['public_navigation_count'] == 0
    assert smoke['browser']['executable'] == plan['tools']['chrome']['path']
    page = smoke['sandbox_page']
    assert page['readyState'] == 'complete' and page['href'].startswith('chrome://sandbox')
    values = dict(line.split('\t', 1) for line in page['body'].splitlines() if '\t' in line)
    required = {'Layer 1 Sandbox': 'Namespace', 'PID namespaces': 'Yes', 'Network namespaces': 'Yes',
                'Seccomp-BPF sandbox': 'Yes', 'Seccomp-BPF sandbox supports TSYNC': 'Yes'}
    assert all(values.get(key) == value for key, value in required.items())
    classes = read(ROOT / 'experiments/2026-10-03_input_contract/frozen_protocol.json')['class_order']
    received = {row['id']: row for row in manifest['sessions']}
    assert len(received) == len(manifest['sessions']) and set(received) <= set(planned)
    output = HERE / 'browser_preflight_admission'
    output.mkdir(exist_ok=False)
    sessions, rows, tensors = [], [], []
    for sid, case in planned.items():
        run, reasons, checks = received.get(sid), [], {}
        session = dict(capture_id=sid, split='preflight', service=case['service'], mode=case['mode'],
            known=True, url=case['url'], pinned_ipv4=case['pinned_ipv4'], status='excluded',
            reasons=reasons, excluded_from=EXCLUDED, model_scored=False)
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
        folder, hashes = base / sid, run.get('hashes', {})
        for name in ['capture.pcap', 'capture.log', 'client.json', 'netlog.json', 'controller.log',
                     'client-exit.txt', 'browser-stderr.txt']:
            if name not in hashes:
                reasons.append('required_capture_hash_missing:' + name)
        for name, expected in hashes.items():
            path = folder / name
            if Path(name).name != name or not path.is_file() or sha(path) != expected:
                reasons.append('missing_or_changed_capture_file:' + name)
            else:
                sources.add(path)
        receipt = folder / 'capture_receipt.json'
        if not receipt.is_file():
            reasons.append('cloud_collector_receipt_missing')
        else:
            sources.add(receipt)
            if read(receipt) != run:
                reasons.append('cloud_collector_receipt_differs_from_manifest')
        if any(reason.startswith(('missing_', 'required_', 'cloud_', 'capture_departed')) for reason in reasons):
            continue
        try:
            counts = n.capture_counts(folder / 'capture.log')
            quality = counts['captured'] is not None and 0 < counts['captured'] < 40000 and counts['captured'] == counts['received'] and counts['dropped'] == 0
            clean = run.get('capture_shutdown', {}).get('returncode') == 0
            checks.update(capture_counts=counts, capture_counts_equal_receipt=counts == run.get('counts'),
                capture_quality=quality, capture_exit_clean=clean,
                capture_quality_receipt_exact=run.get('capture_quality_ok') == (quality and clean))
            reasons.extend(key + '_failed' for key in ['capture_counts_equal_receipt', 'capture_quality',
                'capture_exit_clean', 'capture_quality_receipt_exact'] if not checks[key])
            expected_command = [plan['tools']['tcpdump']['path'], '--immediate-mode', '-B', '65536', '-i',
                plan['environment']['interface'], '-p', '-n', '-s', '0', '-c', '40000', '-U', '-Z', 'root',
                '-w', case['folder'] + '/capture.pcap', 'udp port 443']
            if run.get('capture_command') != expected_command:
                reasons.append('capture_command_differs_from_registered_settings')
            if int((folder / 'client-exit.txt').read_text().strip()) != run.get('controller_returncode'):
                reasons.append('controller_exit_receipt_mismatch')
            client = read(folder / 'client.json')
            checks.update(client_status=client.get('status'), observed_ms=client.get('observed_ms'),
                          fetch_counts=client.get('counts'), browser_exit=client.get('browser', {}).get('exit'))
            reasons.extend(n.controller_reasons(client, case, run.get('controller_returncode')))
            if client.get('controller_uid') != run.get('controller_uid') or run.get('controller_uid') != 65534:
                reasons.append('controller_uid_receipt_mismatch')
            if run.get('controller_gid') != 65534 or run.get('supplementary_groups') != []:
                reasons.append('controller_gid_receipt_mismatch')
            if client.get('browser', {}).get('executable') != plan['tools']['chrome']['path']:
                reasons.append('browser_executable_receipt_mismatch')
            proof = n.main_evidence(folder / 'netlog.json', case['url'])
            session['main_evidence'] = proof
            reasons.extend(n.exact_main_reasons(proof, case))
            session['checks'] = checks
            if reasons:
                continue
            tensor, prefix, export = n.export_and_prefix(folder, proof, reuse_exports)
            host = proof['session_hosts'][0]
            assert host == case['host'] and proof['certificate_verified']
            label = label_contract.resolve(host)
            assert label['version'] == design['label_contract_version']
            assert label == case['label_evidence'] and label['status'] == 'unique_explicit_service'
            assert label['resolved_tag'] == case['service'] and classes.index(case['service']) == case['expected_class_index']
            path = output / (sid + '_500ms.npy')
            np.save(path, tensor)
            row = dict(id=sid + ':main_document:' + str(proof['session_id']), capture_id=sid,
                split='preflight', service=case['service'], known=True, y=case['expected_class_index'],
                mode=case['mode'], workload=case['workload'], role='main_document', host=host,
                netlog_session_id=proof['session_id'], source_npy=relative(path), input_sha256=sha(path),
                raw500_tensor_sha256=array_sha(tensor), label_evidence=label,
                original_domain_candidates=n.r.domain_candidates(host),
                tuple={key: proof[key] for key in ['client_ip', 'client_port', 'server_ip', 'server_port']},
                label_basis='Registered Q explicit-service-before-background contract plus exact certified HTTP3 200 main endpoint and stable peer tuple; never model-derived',
                excluded_from=EXCLUDED, model_scored=False, **prefix)
            rows.append(row)
            tensors.append(tensor)
            sources.update([path, folder / 'exporter.txt', folder / 'export_receipt.json', folder / 'main_ipv4_tuple.pcap'])
            session.update(status='admitted_feasibility_only', prefix_evidence=prefix,
                           label_evidence=label, export_receipt=export)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, subprocess.SubprocessError) as exc:
            reasons.append('admission_error:' + type(exc).__name__ + ':' + str(exc))
        session['reasons'] = sorted(set(reasons))
    X = np.stack(tensors).astype(np.int32) if tensors else np.empty((0, 3, 30), dtype=np.int32)
    np.savez_compressed(output / 'inputs.npz', X=X, y=np.asarray([row['y'] for row in rows], dtype=np.int64))
    admitted_cells = Counter((row['service'], row['mode']) for row in rows)
    result = dict(status='Q_browser_preflight_admission_frozen', completed_utc=datetime.now(timezone.utc).isoformat(),
        registered_sessions=6, recorded_sessions=len(received), admitted_sessions=len(rows),
        full_preflight_complete=len(rows) == 6,
        cells={service + '/' + mode: dict(registered=1, admitted=admitted_cells[(service, mode)]) for service, mode in cells},
        missing_or_failed_sessions=[dict(capture_id=x['capture_id'], service=x['service'], mode=x['mode'], reasons=x['reasons'])
                                   for x in sessions if x['status'] != 'admitted_feasibility_only'],
        plan_path=relative(plan_path), plan_sha256=sha(plan_path), capture_manifest_path=relative(manifest_path),
        capture_manifest_sha256=sha(manifest_path), design_sha256=design_sha, class_order=classes,
        inputs_path=relative(output / 'inputs.npz'), inputs_sha256=sha(output / 'inputs.npz'),
        rows=rows, sessions=sessions, new_fits=0, new_model_forwards=0, calibrations=0,
        accuracy_evaluated=False, model_inference_performed=False, excluded_from=EXCLUDED,
        final_test_opened=False, policy_adopted=False,
        source_sha256={relative(path): sha(path) for path in sorted(sources)},
        interpretation='Six once-only feasibility sessions. Every session stays excluded from train, development and finaltest forever. Admission verifies capture/label/input feasibility only, never model quality.')
    n.write(output / 'input_manifest.json', result)
    n.write(HERE / 'browser_readout.json', result)
    print(json.dumps({key: result[key] for key in ['status', 'admitted_sessions', 'full_preflight_complete',
                                                'missing_or_failed_sessions', 'new_model_forwards']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory', type=Path)
    parser.add_argument('--design-sha', required=True)
    parser.add_argument('--reuse-exports', action='store_true')
    args = parser.parse_args()
    prepare(args.capture_directory, args.design_sha, args.reuse_exports)

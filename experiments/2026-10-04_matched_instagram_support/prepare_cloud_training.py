"""Strict offline admission of U's four fresh matched-Instagram training sessions."""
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
Q_HERE = HERE.parent / '2026-10-04_known_endpoint_readiness'
R_HERE = HERE.parent / '2026-10-04_known_retention_development'
S_HERE = HERE.parent / '2026-10-04_native_known_coverage'
N_PARSER_SHA = 'c51b99eecd6095a0a0faa2a6d8f67f48446aa4a71ca929e61ce33e7aece01d92'
EXCLUDED = ['development', 'finaltest']
PREFLIGHT_EXCLUDED = ['train', 'development', 'finaltest']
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
    sys.path.insert(0, str(Q_HERE))
    import label_contract
    base = base.resolve()
    design_path = HERE / 'design.json'
    assert sha(design_path) == design_sha
    design = read(design_path)
    assert design['status'] == 'registered_before_any_U_capture_or_fit'
    for name, expected in design['sources_sha256'].items():
        assert sha(ROOT / name) == expected, f'Changed registered source: {name}'
    for name, expected in n.PINNED.items():
        assert sha(ROOT / name) == expected, f'Changed original input-contract source: {name}'
    plan_path, manifest_path = base / 'plan.json', base / 'capture_manifest.json'
    plan, manifest = read(plan_path), read(manifest_path)
    assert plan['status'] == 'registered_before_any_capture'
    assert manifest['status'] == 'collection_finished_admission_pending'
    assert manifest['plan_sha256'] == sha(plan_path) and plan['design_sha256'] == design_sha
    assert plan['stage'] == design['stage'] == 'U_matched_instagram_support'
    assert plan['cohort_role'] == design['cohort_role'] == 'train'
    assert plan['all_N_Q_preflight_excluded_from'] == design['all_N_Q_preflight_excluded_from'] == PREFLIGHT_EXCLUDED
    assert plan['excluded_from'] == design['excluded_from'] == EXCLUDED
    assert plan['model_inference_permitted'] is manifest['model_inference_permitted'] is False
    assert plan['new_model_forwards'] == manifest['new_model_forwards'] == 0
    assert plan['capture'] == dict(filter='udp port 443', max_packets=40000, buffer_kib=65536,
        snaplen=0, promiscuous=False, immediate_mode=True, packet_buffered=True,
        controller_timeout_s=40, attempts_per_session=1)
    assert plan['environment']['container_image'] is None
    assert plan['environment']['capture_uid'] == 0 and plan['environment']['controller_uid'] == 65534
    assert plan['environment']['interface'] and plan['environment']['interface'] != 'any'
    planned = {row['id']: row for row in plan['sessions']}
    assert len(planned) == len(plan['sessions']) == len(design['sessions']) == 4
    assert [row['id'] for row in plan['sessions']] == [row['id'] for row in design['sessions']]
    for actual, registered in zip(plan['sessions'], design['sessions']):
        assert all(actual.get(key) == value for key, value in registered.items())
        assert actual['id'] == actual['session_id'] == Path(actual['folder']).name
        assert actual['split'] == 'train' and actual['observation_ms'] == 10000
        assert actual['known'] is True and actual['model_inference_permitted'] is False
        assert actual['host'] == urlsplit(actual['url']).hostname
    cells = Counter((r['service'], r['mode']) for r in planned.values())
    assert cells == Counter({(service, mode): 2 for service in ['instagram']
                             for mode in ['fullpage', 'document_only']})
    assert {(r['service'], r['mode'], r['repetition']) for r in planned.values()} == {
        (service, mode, repetition) for service in ['instagram']
        for mode in ['fullpage', 'document_only'] for repetition in [1, 2]}
    assert [r['order'] for r in planned.values()] == list(range(1, 5))
    sources = {plan_path, manifest_path, design_path, Path(__file__), N_HERE / 'prepare_cloud_preflight.py'}
    sources.update(ROOT / name for name in design['sources_sha256'])
    sources.update(ROOT / name for name in n.PINNED)
    for name, expected in plan['metadata_hashes'].items():
        assert Path(name).name == name
        path = base / 'metadata' / name
        assert sha(path) == expected, f'Changed cloud metadata: {name}'
        sources.add(path)
    identity = [('design_sha256', 'design.json', design_path),
                ('capture_script_sha256', 'run_cloud_training.py', HERE / 'run_cloud_training.py'),
                ('controller_sha256', 'controller_deadline.cjs', O_HERE / 'controller_deadline.cjs'),
                ('reused_O_runner_sha256', 'O_run_cloud_development.py', O_HERE / 'run_cloud_development.py'),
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
    assert design['novelty_policy'] == dict(exclude_prior_capture_id=True, exclude_prior_pcap=True,
        exclude_prior_raw500_tensor=True, exclude_within_U_duplicate_pcap=True,
        exclude_within_U_duplicate_raw500_tensor=True, required_admitted=4, partial_admission_action='stop_without_refill')
    classes = read(ROOT / 'experiments/2026-10-03_input_contract/frozen_protocol.json')['class_order']
    # U adds a preregistered conservative tensor-nonoverlap rule to prior identity checks.
    n_readout_path, q_readout_path = N_HERE / 'readout.json', Q_HERE / 'browser_readout.json'
    o_readout_path, o_admission_path = O_HERE / 'readout.json', O_HERE / 'admission.json'
    assert sha(o_admission_path) == read(o_readout_path)['admission_sha256']
    r_readout_path, r_admission_path = R_HERE / 'readout.json', R_HERE / 'admission.json'
    assert sha(r_admission_path) == read(r_readout_path)['admission_sha256']
    s_admission_path = S_HERE / 'admission.json'
    assert sha(s_admission_path) == design['sources_sha256'][relative(s_admission_path)]
    previous_cohorts = [('N', read(n_readout_path), N_HERE / 'cloud_receipts/preflight_capture/capture_manifest.json'),
                       ('Q', read(q_readout_path), ROOT / read(q_readout_path)['capture_manifest_path']),
                       ('O', read(o_admission_path), ROOT / read(o_admission_path)['capture_manifest_path']),
                       ('R', read(r_admission_path), ROOT / read(r_admission_path)['capture_manifest_path']),
                       ('S_train', read(s_admission_path), ROOT / read(s_admission_path)['capture_manifest_path'])]
    prior_ids, prior_pcaps, prior_tensors, prior_counts = set(), set(), {}, {}
    sources.update([n_readout_path, q_readout_path, o_readout_path, o_admission_path, r_readout_path, r_admission_path, s_admission_path])
    for cohort, prior, prior_manifest_path in previous_cohorts:
        assert sha(prior_manifest_path) == prior['capture_manifest_sha256']
        prior_runs = read(prior_manifest_path)['sessions']
        assert len(prior_runs) == {'N': 8, 'Q': 6, 'O': 48, 'R': 24, 'S_train': 8}[cohort]
        prior_counts[cohort] = len(prior_runs)
        sources.add(prior_manifest_path)
        for run in prior_runs:
            prior_ids.add(run['id'])
            prior_pcaps.add(run['hashes']['capture.pcap'])
        for row in prior['rows']:
            path = ROOT / row['source_npy']
            assert sha(path) == row['input_sha256']
            digest = array_sha(np.load(path, allow_pickle=False))
            prior_tensors.setdefault(digest, []).append(dict(cohort=cohort, capture_id=row['capture_id']))
            sources.add(path)
    assert len(prior_ids) == len(prior_pcaps) == 94
    # N's duration-excluded session has a separately frozen raw tensor diagnostic.
    n_diagnostic_path = N_HERE / 'duration_exclusion_diagnostic.json'
    assert sha(n_diagnostic_path) == '916f3016b62c994435959aa6bfb9f88238bdc783f726fe5c4b5428c6ace90381'
    n_diagnostic = read(n_diagnostic_path)
    prior_tensors.setdefault(n_diagnostic['tensor_bytes_sha256'], []).append(
        dict(cohort='N_duration_excluded', capture_id=n_diagnostic['capture_id']))
    sources.add(n_diagnostic_path)
    native_manifests = [
        'experiments/2026-10-03_domain_adaptation/admitted_data/input_manifest.json',
        'experiments/2026-10-04_native_diversity/train/input_manifest.json',
        'experiments/2026-10-04_native_diversity/admitted_development/input_manifest.json']
    for name in native_manifests:
        path = ROOT / name
        assert sha(path) == design['sources_sha256'][name]
        prior = read(path)
        sources.add(path)
        prior_ids.update(row['capture_id'] for row in prior['sessions'])
        for name, expected in prior['source_sha256'].items():
            if Path(name).name == 'capture.pcap':
                assert sha(ROOT / name) == expected
                prior_pcaps.add(expected)
                sources.add(ROOT / name)
        for row in prior['rows']:
            source = ROOT / row['source_npy']
            assert sha(source) == row['input_sha256']
            prior_tensors.setdefault(array_sha(np.load(source, allow_pickle=False)), []).append(
                dict(cohort='prior_native_' + row['split'], capture_id=row['capture_id']))
            sources.add(source)
    received = {row['id']: row for row in manifest['sessions']}
    assert len(received) == len(manifest['sessions']) and set(received) <= set(planned)
    current_pcaps = Counter(run.get('hashes', {}).get('capture.pcap') for run in received.values()
                            if run.get('hashes', {}).get('capture.pcap'))
    output = HERE / 'admitted_data'
    output.mkdir(exist_ok=False)
    sessions, rows, tensors = [], [], []
    for sid, case in planned.items():
        run, reasons, checks = received.get(sid), [], {}
        session = dict(capture_id=sid, split='train', service=case['service'], mode=case['mode'],
            adaptation_group=case['adaptation_group'], repetition=case['repetition'], order=case['order'],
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
        if sid in prior_ids or hashes.get('capture.pcap') in prior_pcaps:
            reasons.append('capture_departed_from_fresh_U_scope_prior_capture_reuse')
        if current_pcaps.get(hashes.get('capture.pcap'), 0) > 1:
            reasons.append('capture_departed_from_unique_U_pcap')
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
            digest = array_sha(tensor)
            session.update(prefix_evidence=prefix, label_evidence=label, export_receipt=export,
                           raw500_tensor_sha256=digest, raw500_equal_prior_capture_ids=prior_tensors.get(digest, []))
            if digest in prior_tensors:
                reasons.append('exact_raw500_tensor_overlaps_prior_capture')
                sources.update([folder / 'exporter.txt', folder / 'export_receipt.json', folder / 'main_ipv4_tuple.pcap'])
                continue
            path = output / (sid + '_500ms.npy')
            np.save(path, tensor)
            row = dict(id=sid + ':main_document:' + str(proof['session_id']), capture_id=sid,
                split='train', service=case['service'], known=True, y=case['expected_class_index'],
                mode=case['mode'], workload=case['workload'], role='main_document', host=host,
                adaptation_group=case['adaptation_group'], repetition=case['repetition'], order=case['order'],
                netlog_session_id=proof['session_id'], source_npy=relative(path), input_sha256=sha(path),
                raw500_tensor_sha256=array_sha(tensor), label_evidence=label,
                raw500_equal_prior_capture_ids=prior_tensors.get(array_sha(tensor), []),
                original_domain_candidates=n.r.domain_candidates(host),
                tuple={key: proof[key] for key in ['client_ip', 'client_port', 'server_ip', 'server_port']},
                label_basis='Registered U reuse of the Q explicit-service-before-background contract plus exact certified HTTP3 200 main endpoint and stable peer tuple; never model-derived',
                excluded_from=EXCLUDED, model_scored=False, **prefix)
            rows.append(row)
            tensors.append(tensor)
            sources.update([path, folder / 'exporter.txt', folder / 'export_receipt.json', folder / 'main_ipv4_tuple.pcap'])
            session.update(status='admitted_train', prefix_evidence=prefix,
                           label_evidence=label, export_receipt=export)
        except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, subprocess.SubprocessError) as exc:
            reasons.append('admission_error:' + type(exc).__name__ + ':' + str(exc))
        session['reasons'] = sorted(set(reasons))
    raw_counts = Counter(row['raw500_tensor_sha256'] for row in rows)
    duplicate_ids = {row['capture_id'] for row in rows if raw_counts[row['raw500_tensor_sha256']] > 1}
    if duplicate_ids:
        for session in sessions:
            if session['capture_id'] in duplicate_ids:
                session['status'] = 'excluded'
                session['reasons'].append('exact_raw500_tensor_duplicate_within_U')
        kept = [(row, tensor) for row, tensor in zip(rows, tensors) if row['capture_id'] not in duplicate_ids]
        rows, tensors = [pair[0] for pair in kept], [pair[1] for pair in kept]
    X = np.stack(tensors).astype(np.int32) if tensors else np.empty((0, 3, 30), dtype=np.int32)
    np.savez_compressed(output / 'inputs.npz', X=X, y=np.asarray([row['y'] for row in rows], dtype=np.int64))
    admitted_cells = Counter((row['service'], row['mode']) for row in rows)
    by_tensor = {}
    for session in sessions:
        if session.get('raw500_tensor_sha256'):
            by_tensor.setdefault(session['raw500_tensor_sha256'], []).append(session['capture_id'])
    prior_matches = [dict(U_capture_id=session['capture_id'], prior_matches=session['raw500_equal_prior_capture_ids'],
                         raw500_tensor_sha256=session['raw500_tensor_sha256'])
                     for session in sessions if session.get('raw500_equal_prior_capture_ids')]
    within_matches = [dict(raw500_tensor_sha256=digest, U_capture_ids=ids)
                      for digest, ids in by_tensor.items() if len(ids) > 1]
    result = dict(status='cloud_training_admission_frozen', completed_utc=datetime.now(timezone.utc).isoformat(),
        registered_sessions=4, recorded_sessions=len(received), admitted_sessions=len(rows),
        full_cohort_complete=len(rows) == 4, cohort_status='complete' if len(rows) == 4 else 'partial',
        cells={service + '/' + mode: dict(registered=2, admitted=admitted_cells[(service, mode)], missing=2-admitted_cells[(service, mode)]) for service, mode in cells},
        missing_or_failed_sessions=[dict(capture_id=x['capture_id'], service=x['service'], mode=x['mode'], reasons=x['reasons'])
                                   for x in sessions if x['status'] != 'admitted_train'],
        plan_path=relative(plan_path), plan_sha256=sha(plan_path), capture_manifest_path=relative(manifest_path),
        capture_manifest_sha256=sha(manifest_path), design_sha256=design_sha, class_order=classes,
        input_count=len(rows), raw500_array_sha256=array_sha(X),
        inputs_path=relative(output / 'inputs.npz'), inputs_sha256=sha(output / 'inputs.npz'),
        rows=rows, sessions=sessions, new_fits=0, new_model_forwards=0, calibrations=0,
        registered_known_sessions=4, registered_outside_sessions=0,
        required_admitted=4, training_eligible=len(rows) == 4,
        partial_admission_action='stop_without_refill',
        novelty_check=dict(exclude_exact_raw500_overlap_with_prior=True,
            prior_capture_id_count=len(prior_ids), prior_pcap_count=len(prior_pcaps),
            admitted_capture_ids_disjoint=not({row['capture_id'] for row in rows} & prior_ids),
            admitted_original_pcaps_disjoint=not({row['original_pcap_sha256'] for row in rows} & prior_pcaps),
            admitted_raw500_tensors_disjoint=not({row['raw500_tensor_sha256'] for row in rows} & set(prior_tensors)),
            all_U_raw500_tensors_unique=all(len(ids) == 1 for ids in by_tensor.values()), duplicate_U_capture_ids=sorted(duplicate_ids),
            prior_raw500_overlap_sessions=[s['capture_id'] for s in sessions if s.get('raw500_equal_prior_capture_ids')],
            applies_only_to_new_U_admission=True, previous_S_training_reuse_remains_intentional=True),
        admitted_known_sessions=len(rows), admitted_outside_sessions=0,
        preflight_leakage_check=dict(N_sessions=8, Q_sessions=6, prior_preflight_sessions=14,
            capture_session_ids_disjoint=not(set(planned) & prior_ids),
            original_pcaps_disjoint=not({run.get('hashes', {}).get('capture.pcap') for run in received.values()} & prior_pcaps),
            no_preflight_substitution=True, no_development_substitution=True, prior_O_sessions=48, prior_R_sessions=24, prior_S_training_sessions=8,
            explanation='Identity-overlap rows are excluded; no N/Q/O/R/S or prior native capture may substitute a fresh registered U training capture.'),
        tensor_collision_diagnostic=dict(prior_capture_counts=prior_counts,
            prior_available_tensor_count=sum(map(len, prior_tensors.values())),
            prior_matching_U_sessions=len(prior_matches), prior_matches=prior_matches,
            within_U_collision_groups=within_matches,
            within_U_colliding_sessions=sum(len(x['U_capture_ids']) for x in within_matches),
            used_for_exclusion=True,
            interpretation='U predeclares a conservative exact-raw500 nonoverlap rule in addition to capture identity checks. A feature match does not prove capture reuse; this U-only eligibility rule leaves historical admissions unchanged.'),
        cloud_collector=dict(environment=plan['environment'], tools=plan['tools'], capture=plan['capture'],
            capture_script_sha256=plan['capture_script_sha256'], controller_sha256=plan['controller_sha256']),
        accuracy_evaluated=False, model_inference_performed=False, excluded_from=EXCLUDED,
        admission_frozen_before_model_scores=True, admission_frozen_before_training=True,
        final_test_opened=False, policy_adopted=False,
        source_sha256={relative(path): sha(path) for path in sorted(sources)},
        interpretation='Four once-only training sessions; every missing or failed session is preserved. N/Q preflight rows remain forever excluded; O/R and previous native development captures stay separate; previous training reuse belongs only to the registered fitter, never to new U admission. Admission alone is not model quality.')
    n.write(output / 'input_manifest.json', result)
    n.write(HERE / 'admission.json', result)
    print(json.dumps({key: result[key] for key in ['status', 'admitted_sessions', 'full_cohort_complete',
                                                'missing_or_failed_sessions', 'new_model_forwards']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture_directory', type=Path)
    parser.add_argument('--design-sha', required=True)
    parser.add_argument('--reuse-exports', action='store_true')
    args = parser.parse_args()
    prepare(args.capture_directory, args.design_sha, args.reuse_exports)

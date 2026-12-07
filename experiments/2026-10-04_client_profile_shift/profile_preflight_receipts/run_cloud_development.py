#!/usr/bin/env python3
"""Collect AC's 24 preregistered paired client-profile sessions once with pinned sandboxed O machinery."""
import argparse
import hashlib
import importlib.util
import ipaddress
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import struct
import subprocess
import sys
from urllib.parse import urlsplit
import zipfile

ROOT = Path('/content/quic_independent_probe_20261004')
SCOPE = ROOT / 'AC_development'
DESIGN = SCOPE / 'design.json'
OUT = SCOPE / 'development_capture'
O_RUNNER = ROOT / 'O_development/run_cloud_development.py'
O_RUNNER_SHA = '2b836242947e69ead5745c90188012f2f6f3324d229c00ae2cc6d3f30761a6b1'
CONTROLLER_SHA = '3e49d70caa32f6773df723b55ce358a2d61ccd01466722e8ae754d292610cb38'
EXCLUDED = ['train', 'development', 'finaltest']

sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_design(design, preflight=False):
    required_status = 'draft_before_any_AC_capture_or_score' if preflight else 'registered_before_any_AC_capture_or_score'
    assert design['status'] == required_status
    if not preflight: assert design['registered_utc']
    assert design['stage'] == 'AC_small_paired_mobile_emulation'
    assert design['label_contract_version'] == 'Q_explicit_service_before_background_v1'
    allocation = design['allocation']
    known, outside = ['youtube', 'instagram'], ['python', 'bing']
    assert allocation['known_services'] == known and allocation['outside_services'] == outside
    assert allocation['known_sessions'] == allocation['outside_sessions'] == 12
    assert allocation['modes'] == ['fullpage'] and allocation['profiles'] == ['desktop', 'mobile_emulation']
    assert allocation['repetitions_per_service_profile'] == 3
    rows = design['sessions']
    assert len(rows) == len({x['id'] for x in rows}) == 24
    assert [x['order'] for x in rows] == list(range(1, 25))
    assert {(r['service'], r['client_profile'], r['repetition']) for r in rows} == {
        (s, profile, rep) for s in known + outside for profile in allocation['profiles'] for rep in [1, 2, 3]}
    pairs = [rows[i:i+2] for i in range(0, 24, 2)]
    assert sum(pair[0]['client_profile'] == 'desktop' for pair in pairs) == 6
    for pair in pairs:
        assert pair[0]['pair_id'] == pair[1]['pair_id']
        assert {r['client_profile'] for r in pair} == set(allocation['profiles'])
        assert [r['within_pair_order'] for r in pair] == [1, 2]
    for row in rows:
        assert row['known'] == (row['service'] in known)
        assert row['id'] == row['session_id'] == f"AC_development_{row['service']}_{row['client_profile']}_{row['repetition']}"
        assert row['pair_id'] == f"AC_pair_{row['service']}_{row['repetition']}"
        assert row['mode'] == 'fullpage' and row['split'] == 'development' and row['workload'] == 'homepage'
        assert row['observation_ms'] == 10000 and row['model_inference_permitted'] is False
        assert row['label_evidence']['version'] == design['label_contract_version']
        assert row['label_evidence']['host'] == row['host']
        if row['known']:
            assert row['label_evidence']['status'] == 'unique_explicit_service'
            assert row['label_evidence']['resolved_tag'] == row['service']
    settings = dict(fresh_profile_each_session=True, main_document_only_for_model_input=True,
                    observation_ms=10000, controller_timeout_s=40, browser_shutdown_grace_ms=10000,
                    attempts_per_session=1, tcpdump_filter='udp port 443', max_packets=40000,
                    buffer_kib=65536, snaplen=0, promiscuous=False, controller_sha256=CONTROLLER_SHA)
    assert all(design['collection'].get(k) == v for k, v in settings.items())


def profile_preflight(o, design, design_sha, tools):
    """Two isolated internal-page CDP checks. No public Page.navigate or tcpdump."""
    output = SCOPE / 'profile_runtime_preflight'
    output.mkdir(mode=0o755)
    o.save(output / 'plan.json', dict(status='recorded_before_internal_profile_preflight',
        registered_utc=o.utc(), design_sha256=design_sha, tools=tools,
        collector_sha256=sha(__file__), controller_sha256=CONTROLLER_SHA,
        profiles=design['client_profiles'], public_navigation_count=0, capture_attempts=0, model_forwards=0))
    reports = {}
    for profile in design['allocation']['profiles']:
        row = next(r for r in design['sessions'] if r['client_profile'] == profile)
        folder, private = output / profile, output / (profile + '_private')
        o.private_dir(folder); o.private_dir(private)
        for name in ['config', 'cache']: o.private_dir(private / name)
        env = {'PATH': f'{o.NODE.parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
            'LANG':'C.UTF-8', 'CHROME_BIN':str(o.CHROME), 'PROFILE_DIR':str(private/'profile'),
            'XDG_CONFIG_HOME':str(private/'config'), 'XDG_CACHE_HOME':str(private/'cache'),
            'AC_PROFILE_PREFLIGHT':'1'}
        command = [str(o.NODE), '--experimental-websocket', str(o.CONTROLLER), 'fullpage',
                   row['url'], row['host'], '192.0.2.1', str(folder), '10000']
        with (folder/'controller.log').open('wb') as log:
            process = subprocess.Popen(command, cwd=private, env=env, user=65534, group=65534,
                extra_groups=[], stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try: code = process.wait(timeout=40)
            finally:
                if process.poll() is None:
                    import signal
                    o.stop_group(process, signal.SIGTERM, 1)
        assert code == 0, f'Internal profile preflight failed: {profile}; preserve logs, do not collect'
        receipt = json.loads((folder/'client.json').read_text())
        assert receipt['status'] == 'complete' and receipt['profile_preflight_only'] is True
        assert receipt['public_navigation_count'] == 0 and receipt['profile_applied_before_navigation'] is True
        assert receipt['profile_settings'] == design['client_profiles'][profile]
        assert receipt['browser']['exit'] == {'code':0,'signal':None}
        reports[profile] = {'receipt_path':str(folder/'client.json'), 'receipt_sha256':sha(folder/'client.json')}
    summary = dict(status='internal_profile_preflight_complete', completed_utc=o.utc(),
        design_sha256=design_sha, profiles=reports, public_navigation_count=0, capture_attempts=0, model_forwards=0,
        limitation='About:blank cannot prove secure-origin UA hints or outgoing headers; those remain mandatory in each actual session.')
    o.save(output/'summary.json', summary)
    print(json.dumps(summary), flush=True)

def main(design_sha, preflight_only=False, scope_name='AC_development'):
    global SCOPE, DESIGN, OUT
    assert scope_name == ('AC_profile_preflight' if preflight_only else 'AC_development')
    SCOPE = ROOT / scope_name; DESIGN = SCOPE / 'design.json'; OUT = SCOPE / 'development_capture' 
    assert os.geteuid() == 0, 'root required for tcpdump and explicit uid65534 controller'
    assert sha(DESIGN) == design_sha and sha(O_RUNNER) == O_RUNNER_SHA
    spec = importlib.util.spec_from_file_location('pinned_O_collection', O_RUNNER)
    o = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o)
    # Reuse unchanged capture and sandbox helpers; this controller adds the registered client profile.
    o.SCOPE, o.OUT, o.PRIVATE = SCOPE, OUT, SCOPE / 'development_profiles'
    o.CONTROLLER = SCOPE / 'controller_client_profile.cjs'
    assert sha(o.CONTROLLER) == CONTROLLER_SHA
    design = json.loads(DESIGN.read_text())
    validate_design(design, preflight_only)
    runner_key = 'experiments/2026-10-04_client_profile_shift/run_cloud_development.py'
    assert design['sources_sha256'][runner_key] == sha(__file__)
    assert design['sources_sha256']['experiments/2026-10-04_independent_environment_development/run_cloud_development.py'] == O_RUNNER_SHA
    assert sha(o.N_PLAN) == o.N_PLAN_SHA and sha(o.N_RUNNER) == o.N_RUNNER_SHA
    previous = json.loads(o.N_PLAN.read_text())
    authorization = json.loads(o.AUTH.read_text())
    assert sha(o.AUTH) == previous['authorization_sha256']
    assert authorization.get('accepted') is True and authorization.get('scope') == 'N_preflight_8'
    assert authorization.get('design_sha256') == o.N_DESIGN_SHA
    smoke_path = Path(authorization['smoke_receipt_path']).resolve()
    assert smoke_path.is_relative_to(ROOT.resolve())
    assert sha(smoke_path) == authorization['smoke_receipt_sha256']
    smoke = json.loads(smoke_path.read_text())
    assert smoke['status'] == 'diagnostics_complete' and smoke['uid'] == smoke['euid'] == 65534
    assert smoke['browser']['executable'] == str(o.CHROME)
    assert smoke['sandbox_page']['readyState'] == 'complete' and smoke['sandbox_page']['body'].strip()
    route_text = Path('/proc/net/route').read_text()
    defaults = [r for r in (line.split() for line in route_text.splitlines()[1:])
                if r[1] == r[7] == '00000000' and int(r[3], 16) & 1]
    assert len(defaults) == 1, 'exactly one IPv4 default route required'
    interface = defaults[0][0]
    tcpdump = Path(shutil.which('tcpdump') or '/missing-tcpdump').resolve()
    binaries = {'chrome': o.CHROME, 'node': o.NODE, 'tcpdump': tcpdump}
    tools = {}
    for name, binary in binaries.items():
        version = subprocess.run([str(binary), '--version'], capture_output=True, text=True,
                                 timeout=10, check=True)
        tools[name] = {'path': str(binary), 'sha256': sha(binary),
                       'version': (version.stdout + version.stderr).strip()}
        assert tools[name] == previous['tools'][name], f'Current {name} differs from sandboxed N environment'
    # No overwrite, resume or second attempt, including an interrupted batch.
    for path in [OUT, o.PRIVATE, SCOPE / 'sandbox_refresh', ROOT / 'AC_development_capture.zip']:
        assert not path.exists(), f'Refusing to overwrite existing AC artifact: {path}'
    fresh_smoke_output = o.refresh_sandbox()
    fresh_smoke_path = fresh_smoke_output / 'sandbox_cdp_smoke.json'
    if preflight_only:
        profile_preflight(o, design, design_sha, tools)
        return
    urls, dns, rows = {}, {}, []
    for row in design['sessions']:
        assert row['id'].startswith('AC_development_') and row['id'] == row['session_id']
        assert row['split'] == 'development' and isinstance(row['known'], bool)
        assert row['observation_ms'] == 10000 and row['model_inference_permitted'] is False
        assert row['host'] == urlsplit(row['url']).hostname and row['url'].startswith('https://')
        assert row['service'] not in urls or urls[row['service']] == row['url']
        urls[row['service']] = row['url']
    for service, url in urls.items():
        host = urlsplit(url).hostname
        record = {'host': host, 'resolved_utc': o.utc(), 'candidates_ipv4': [], 'pinned_ipv4': None}
        try:
            record['candidates_ipv4'] = list(dict.fromkeys(
                x[4][0] for x in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_DGRAM)))
            public = [x for x in record['candidates_ipv4'] if ipaddress.ip_address(x).is_global]
            assert public, 'no public IPv4 candidate'
            record['pinned_ipv4'] = public[0]
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
        dns[service] = record
    for registered in design['sessions']:
        rows.append(dict(registered, pinned_ipv4=dns[registered['service']]['pinned_ipv4'],
                         controller_runtime_path=str(o.CONTROLLER), folder=str(OUT / registered['id'])))
    OUT.mkdir(mode=0o755)
    o.PRIVATE.mkdir(mode=0o755)
    metadata = OUT / 'metadata'
    metadata.mkdir()
    for source, name in [(DESIGN, 'design.json'), (o.CONTROLLER, 'controller_client_profile.cjs'),
                         (Path(__file__), 'run_cloud_development.py'), (O_RUNNER, 'O_run_cloud_development.py'),
                         (o.AUTH, 'sandbox_authorization.json'), (smoke_path, 'N_sandbox_cdp_smoke.json'),
                         (o.N_PLAN, 'N_capture_plan.json'), (o.N_RUNNER, 'N_run_cloud_preflight.py'),
                         (o.SMOKE_SCRIPT, 'sandbox_cdp_smoke_v2.cjs')]:
        shutil.copyfile(source, metadata / name)
    for source in sorted(fresh_smoke_output.iterdir()):
        if source.is_file():
            shutil.copyfile(source, metadata / ('sandbox_refresh_' + source.name))
    inventory = ROOT / 'AC_runtime_restore_inventory.json'
    inventory_key = 'experiments/2026-10-04_client_profile_shift/runtime_inventory.json'
    assert sha(inventory) == design['sources_sha256'][inventory_key]
    shutil.copyfile(inventory, metadata / inventory.name)
    (metadata / 'proc_net_route.txt').write_text(route_text)
    plan = {'status': 'registered_before_any_capture', 'registered_utc': o.utc(),
            'stage': design['stage'], 'sessions': rows, 'design_sha256': design_sha,
            'label_contract_version': design['label_contract_version'],
            'client_profiles': design['client_profiles'], 'profile_derivation': design['profile_derivation'],
            'novelty_registry_sources_sha256': {name: value for name, value in design['sources_sha256'].items()
                                               if Path(name).name in ['novelty_registry.json', 'novelty_registry.npz']},
            'controller_sha256': CONTROLLER_SHA, 'capture_script_sha256': sha(__file__),
            'reused_O_runner_sha256': O_RUNNER_SHA, 'tools': tools,
            'environment': {'platform': platform.platform(), 'python': sys.version,
                            'capture_uid': os.geteuid(), 'controller_uid': 65534, 'interface': interface,
                            'gateway_ipv4': socket.inet_ntoa(struct.pack('<I', int(defaults[0][2], 16))),
                            'container_image': None}, 'dns': dns,
            'N_authorization_sha256': sha(o.AUTH), 'N_smoke_receipt_sha256': sha(smoke_path),
            'smoke_receipt_sha256': sha(fresh_smoke_path),
            'sandbox_identity_check': 'Fresh internal-page sandbox diagnostics passed; current Chrome/Node/tcpdump exactly match N evidence',
            'registered_collection': design['collection'],
            'source_inputs_sha256': {str(p): sha(p) for p in [DESIGN, Path(__file__), O_RUNNER, o.CONTROLLER, o.N_PLAN, o.N_RUNNER, o.AUTH, smoke_path, o.SMOKE_SCRIPT, fresh_smoke_path]},
            'capture': {'filter': 'udp port 443', 'max_packets': 40000, 'buffer_kib': 65536,
                        'snaplen': 0, 'promiscuous': False, 'immediate_mode': True,
                        'packet_buffered': True, 'controller_timeout_s': 40, 'attempts_per_session': 1},
            'cohort_role': 'development', 'registered_cohort_role': design['cohort_role'], 'all_N_Q_preflight_excluded_from': EXCLUDED, 'excluded_from': ['train', 'finaltest'],
            'model_inference_permitted': False, 'new_model_forwards': 0,
            'metadata_hashes': {p.name: sha(p) for p in sorted(metadata.iterdir())}}
    o.save(OUT / 'plan.json', plan)
    manifest = {'status': 'collecting', 'plan_sha256': sha(OUT / 'plan.json'), 'sessions': [],
                'model_inference_permitted': False, 'new_model_forwards': 0}
    o.save(OUT / 'capture_manifest.json', manifest)
    for row in rows:
        if row['pinned_ipv4'] is None:
            result = dict(row, attempt=0, errors=['dns_failed_before_capture'],
                          capture_quality_ok=False, admission_status='excluded_dns_failure')
        else:
            try:
                result = o.collect(row, tcpdump, interface)
            except Exception as exc:
                result = dict(row, errors=[f'{type(exc).__name__}: {exc}'],
                              capture_quality_ok=False, admission_status='excluded_runner_failure')
        manifest['sessions'].append(result)
        o.save(OUT / 'capture_manifest.json', manifest)
        print(json.dumps({'id': row['id'], 'capture_quality_ok': result['capture_quality_ok'],
                          'controller_returncode': result.get('controller_returncode'),
                          'errors': result['errors']}), flush=True)
    manifest.update(status='collection_finished_admission_pending', ended_utc=o.utc())
    o.save(OUT / 'capture_manifest.json', manifest)
    archive = ROOT / 'AC_development_capture.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():
                bundle.write(file, file.relative_to(ROOT))
    summary = {'status': manifest['status'], 'sessions_recorded': len(manifest['sessions']),
               'capture_quality_pass': sum(x['capture_quality_ok'] for x in manifest['sessions']),
               'admitted_sessions': None, 'new_model_forwards': 0, 'all_N_Q_preflight_excluded_from': EXCLUDED, 'excluded_from': ['train', 'finaltest'],
               'zip': str(archive), 'zip_sha256': sha(archive), 'zip_bytes': archive.stat().st_size}
    o.save(ROOT / 'AC_development_capture_transfer.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design-sha', required=True)
    parser.add_argument('--profile-preflight-only', action='store_true')
    parser.add_argument('--scope-name', default='AC_development')
    args=parser.parse_args()
    main(args.design_sha, args.profile_preflight_only, args.scope_name)

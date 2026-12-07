#!/usr/bin/env python3
"""Collect R's 24 registered development sessions once using O's pinned machinery."""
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
SCOPE = ROOT / 'R_development'
DESIGN = SCOPE / 'design.json'
OUT = SCOPE / 'development_capture'
O_RUNNER = ROOT / 'O_development/run_cloud_development.py'
O_RUNNER_SHA = '2b836242947e69ead5745c90188012f2f6f3324d229c00ae2cc6d3f30761a6b1'
CONTROLLER_SHA = '38be3941bd933f457eac3e794e93c21e593e6c196791c7906ac69a50112eec5b'
EXCLUDED = ['train', 'development', 'finaltest']
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(design_sha):
    assert os.geteuid() == 0, 'root required for tcpdump and explicit uid65534 controller'
    assert sha(DESIGN) == design_sha and sha(O_RUNNER) == O_RUNNER_SHA
    spec = importlib.util.spec_from_file_location('pinned_O_collection', O_RUNNER)
    o = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(o)
    # Only scope/output/profile globals change. Controller, collection and sandbox checks stay pinned.
    o.SCOPE, o.OUT, o.PRIVATE = SCOPE, OUT, SCOPE / 'development_profiles'
    assert sha(o.CONTROLLER) == CONTROLLER_SHA
    design = json.loads(DESIGN.read_text())
    assert design['status'] == 'registered_before_any_R_capture_or_score'
    assert design['stage'] == 'R_native_unadapted_known_retention' and design['cohort_role'] == 'development'
    assert design['all_N_Q_preflight_excluded_from'] == EXCLUDED
    assert design['model_inference_permitted'] is False and design['new_model_forwards'] == 0
    assert design['attempts_per_session'] == 1 and design['controller_sha256'] == CONTROLLER_SHA
    assert len(design['sessions']) == 24 and len({x['id'] for x in design['sessions']}) == 24
    assert {(x['service'], x['mode'], x['repetition']) for x in design['sessions']} == {
        (service, mode, repetition) for service in ['google-www', 'facebook-web', 'youtube', 'spotify']
        for mode in ['fullpage', 'document_only'] for repetition in [1, 2, 3]}
    assert [x['order'] for x in design['sessions']] == list(range(1, 25))
    runner_key = 'experiments/2026-10-04_known_retention_development/run_cloud_development.py'
    assert design['sources_sha256'][runner_key] == sha(__file__)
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
    for path in [OUT, o.PRIVATE, SCOPE / 'sandbox_refresh', ROOT / 'R_development_capture.zip']:
        assert not path.exists(), f'Refusing to overwrite existing R artifact: {path}'
    fresh_smoke_output = o.refresh_sandbox()
    fresh_smoke_path = fresh_smoke_output / 'sandbox_cdp_smoke.json'
    urls, dns, rows = {}, {}, []
    for row in design['sessions']:
        assert row['id'].startswith('R_development_') and row['id'] == row['session_id']
        assert row['split'] == 'development' and row['known'] is True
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
    for source, name in [(DESIGN, 'design.json'), (o.CONTROLLER, 'controller_deadline.cjs'),
                         (Path(__file__), 'run_cloud_development.py'), (O_RUNNER, 'O_run_cloud_development.py'),
                         (o.AUTH, 'sandbox_authorization.json'), (smoke_path, 'N_sandbox_cdp_smoke.json'),
                         (o.N_PLAN, 'N_capture_plan.json'), (o.N_RUNNER, 'N_run_cloud_preflight.py'),
                         (o.SMOKE_SCRIPT, 'sandbox_cdp_smoke_v2.cjs')]:
        shutil.copyfile(source, metadata / name)
    for source in sorted(fresh_smoke_output.iterdir()):
        if source.is_file():
            shutil.copyfile(source, metadata / ('sandbox_refresh_' + source.name))
    (metadata / 'proc_net_route.txt').write_text(route_text)
    plan = {'status': 'registered_before_any_capture', 'registered_utc': o.utc(),
            'stage': 'R_native_unadapted_known_retention', 'sessions': rows, 'design_sha256': design_sha,
            'controller_sha256': CONTROLLER_SHA, 'capture_script_sha256': sha(__file__),
            'reused_O_runner_sha256': O_RUNNER_SHA, 'tools': tools,
            'environment': {'platform': platform.platform(), 'python': sys.version,
                            'capture_uid': os.geteuid(), 'controller_uid': 65534, 'interface': interface,
                            'gateway_ipv4': socket.inet_ntoa(struct.pack('<I', int(defaults[0][2], 16))),
                            'container_image': None}, 'dns': dns,
            'N_authorization_sha256': sha(o.AUTH), 'N_smoke_receipt_sha256': sha(smoke_path),
            'smoke_receipt_sha256': sha(fresh_smoke_path),
            'sandbox_identity_check': 'Fresh internal-page sandbox diagnostics passed; current Chrome/Node/tcpdump exactly match N evidence',
            'capture': {'filter': 'udp port 443', 'max_packets': 40000, 'buffer_kib': 65536,
                        'snaplen': 0, 'promiscuous': False, 'immediate_mode': True,
                        'packet_buffered': True, 'controller_timeout_s': 40, 'attempts_per_session': 1},
            'cohort_role': 'development', 'all_N_Q_preflight_excluded_from': EXCLUDED, 'excluded_from': ['train', 'finaltest'],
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
    archive = ROOT / 'R_development_capture.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():
                bundle.write(file, file.relative_to(ROOT))
    summary = {'status': manifest['status'], 'sessions_recorded': len(manifest['sessions']),
               'capture_quality_pass': sum(x['capture_quality_ok'] for x in manifest['sessions']),
               'admitted_sessions': None, 'new_model_forwards': 0, 'all_N_Q_preflight_excluded_from': EXCLUDED, 'excluded_from': ['train', 'finaltest'],
               'zip': str(archive), 'zip_sha256': sha(archive), 'zip_bytes': archive.stat().st_size}
    o.save(ROOT / 'R_development_capture_transfer.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design-sha', required=True)
    main(parser.parse_args().design_sha)

#!/usr/bin/env python3
"""Collect the registered 48 O development sessions once; admit and score locally later."""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from urllib.parse import urlsplit
import zipfile

ROOT = Path('/content/quic_independent_probe_20261004')
CHROME = ROOT / 'tool_setup/chrome-linux64/chrome'
NODE = Path('/tools/node/bin/node')
SCOPE = ROOT / 'O_development'
CONTROLLER = SCOPE / 'controller_deadline.cjs'
DESIGN = SCOPE / 'design.json'
AUTH = ROOT / 'sandbox_authorization.json'
N_PLAN = ROOT / 'preflight_capture/plan.json'
N_RUNNER = ROOT / 'run_cloud_preflight.py'
SMOKE_SCRIPT = ROOT / 'sandbox_cdp_smoke_v2.cjs'
SMOKE_SCRIPT_SHA = 'daa3d48e5effd23585c5e5ce75fa55aaf74fdfeaad3b5c7fb7600359e577bf5f'
N_DESIGN_SHA = '5dbe7675f79fa919ac3482b98d2464a46f39eb5d96917eabb19d5969077c7aac'
N_PLAN_SHA = '8f9aba3b0061ab7205e89c8a69980aed2ffb12f5c470f630881793c930b49227'
N_RUNNER_SHA = '2c1c31ee479ba991922240f384ecf7241c29097b40eae5a4d0c037fc46c5e7b4'
DESIGN_SHA = '37395112d95d2552615a697f36ce53d1bce42f7e5fd58e3bef35b100148f4e87'
CONTROLLER_SHA = '38be3941bd933f457eac3e794e93c21e593e6c196791c7906ac69a50112eec5b'
OUT = SCOPE / 'development_capture'
PRIVATE = SCOPE / 'development_profiles'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def private_dir(path):
    path.mkdir(mode=0o700)
    os.chown(path, 65534, 65534)


def stop_group(proc, first_signal, grace):
    """Bounded cleanup of only this newly created subprocess group."""
    sent = []
    for sig, wait in [(first_signal, grace), (signal.SIGTERM, 1), (signal.SIGKILL, 1)]:
        try:
            os.killpg(proc.pid, sig)
            sent.append(signal.Signals(sig).name)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait)
            # After a failed controller exits, its Chrome descendants may remain.
            if sig != signal.SIGKILL:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                    sent.append('SIGKILL_remaining_group')
                except ProcessLookupError:
                    pass
            break
        except subprocess.TimeoutExpired:
            continue
    return {'signals': sent, 'returncode': proc.poll()}


def collect(row, tcpdump, interface):
    folder = Path(row['folder'])
    private_dir(folder)
    private = PRIVATE / row['id']
    private_dir(private)
    for name in ('config', 'cache'):
        private_dir(private / name)
    env = {'PATH': f'{NODE.parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'LANG': 'C.UTF-8', 'CHROME_BIN': str(CHROME), 'PROFILE_DIR': str(private / 'profile'),
           'XDG_CONFIG_HOME': str(private / 'config'), 'XDG_CACHE_HOME': str(private / 'cache')}
    capture_command = [str(tcpdump), '--immediate-mode', '-B', '65536', '-i', interface,
                       '-p', '-n', '-s', '0', '-c', '40000', '-U', '-Z', 'root',
                       '-w', str(folder / 'capture.pcap'), 'udp port 443']
    controller_command = [str(NODE), '--experimental-websocket', str(CONTROLLER),
                          row['mode'], row['url'], row['host'], row['pinned_ipv4'],
                          str(folder), str(row['observation_ms'])]
    result = {**row, 'started_utc': utc(), 'attempt': 1, 'errors': [],
              'capture_command': capture_command, 'controller_command': controller_command,
              'controller_env': env, 'controller_uid': 65534, 'controller_gid': 65534,
              'supplementary_groups': [], 'admission_status': 'pending_local_evidence_review',
              'model_scored': False}
    capture = controller = None
    with (folder / 'capture.log').open('wb') as caplog, (folder / 'controller.log').open('wb') as ctrllog:
        try:
            capture = subprocess.Popen(capture_command, stdout=caplog, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                if capture.poll() is not None:
                    raise RuntimeError('tcpdump exited before controller startup')
                if 'listening on' in (folder / 'capture.log').read_text(errors='replace'):
                    break
                time.sleep(.05)
            else:
                raise RuntimeError('tcpdump readiness timeout')
            controller = subprocess.Popen(controller_command, cwd=private, env=env,
                                          user=65534, group=65534, extra_groups=[],
                                          stdout=ctrllog, stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL, start_new_session=True)
            result['controller_returncode'] = controller.wait(timeout=40)
            (folder / 'client-exit.txt').write_text(str(result['controller_returncode']) + '\n')
            if result['controller_returncode'] != 0:
                result['errors'].append('controller_nonzero_exit')
        except Exception as exc:
            result['errors'].append(f'{type(exc).__name__}: {exc}')
        finally:
            if controller is not None and controller.poll() != 0:
                result['controller_cleanup'] = stop_group(controller, signal.SIGTERM, 1)
            if capture is not None:
                result['capture_shutdown'] = stop_group(capture, signal.SIGINT, 5)
    counts = {}
    log = (folder / 'capture.log').read_text(errors='replace')
    for key, suffix in [('captured', 'captured'), ('received', 'received by filter'),
                        ('dropped', 'dropped by kernel')]:
        match = re.search(r'(\d+) packets ' + suffix, log)
        counts[key] = int(match.group(1)) if match else None
    result['counts'] = counts
    result['capture_quality_ok'] = (counts['captured'] is not None and
        0 < counts['captured'] < 40000 and counts['captured'] == counts['received'] and
        counts['dropped'] == 0 and result.get('capture_shutdown', {}).get('returncode') == 0)
    result['ended_utc'] = utc()
    result['hashes'] = {p.name: sha(p) for p in sorted(folder.iterdir()) if p.is_file()}
    save(folder / 'capture_receipt.json', result)
    return result


def refresh_sandbox():
    assert sha(SMOKE_SCRIPT) == SMOKE_SCRIPT_SHA
    refresh = SCOPE / 'sandbox_refresh'
    refresh.mkdir(mode=0o755)
    output, private = refresh / 'output', refresh / 'private'
    private_dir(output)
    private_dir(private)
    for name in ('config', 'cache'):
        private_dir(private / name)
    env = {'PATH': f'{NODE.parent}:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
           'LANG': 'C.UTF-8', 'CHROME_BIN': str(CHROME), 'PROFILE_DIR': str(private / 'profile'),
           'XDG_CONFIG_HOME': str(private / 'config'), 'XDG_CACHE_HOME': str(private / 'cache')}
    command = [str(NODE), '--experimental-websocket', str(SMOKE_SCRIPT), str(output)]
    with (output / 'launcher.stdout').open('wb') as stdout, (output / 'launcher.stderr').open('wb') as stderr:
        proc = subprocess.Popen(command, cwd=private, env=env, user=65534, group=65534,
                                extra_groups=[], stdin=subprocess.DEVNULL, stdout=stdout,
                                stderr=stderr, start_new_session=True)
        try:
            code = proc.wait(timeout=65)
            (output / 'launcher-exit.txt').write_text(str(code) + '\n')
        finally:
            if proc.poll() is None:
                stop_group(proc, signal.SIGTERM, 1)
                # The diagnostic owns a detached Chrome group; verify its exact task profile.
                receipt = output / 'sandbox_cdp_smoke.json'
                pid = json.loads(receipt.read_text()).get('browser', {}).get('pid') if receipt.exists() else None
                if pid and Path(f'/proc/{pid}/cmdline').exists():
                    cmdline = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
                    if f'--user-data-dir={private / "profile"}'.encode() in cmdline and os.getpgid(pid) == pid:
                        os.killpg(pid, signal.SIGKILL)
    receipt = output / 'sandbox_cdp_smoke.json'
    report = json.loads(receipt.read_text())
    assert code == 0 and report['status'] == 'diagnostics_complete'
    assert report['uid'] == report['euid'] == 65534 and report['public_navigation_count'] == 0
    assert report['browser']['executable'] == str(CHROME)
    assert report['browser_exit'] == {'code': 0, 'signal': None}
    page = report['sandbox_page']
    assert page['readyState'] == 'complete' and page['href'].startswith('chrome://sandbox')
    values = dict(line.split('\t', 1) for line in page['body'].splitlines() if '\t' in line)
    required = {'Layer 1 Sandbox': 'Namespace', 'PID namespaces': 'Yes', 'Network namespaces': 'Yes',
                'Seccomp-BPF sandbox': 'Yes', 'Seccomp-BPF sandbox supports TSYNC': 'Yes'}
    assert all(values.get(key) == value for key, value in required.items()), values
    save(output / 'refresh_check.json', {'status': 'passed', 'checked_utc': utc(),
        'source_sha256': SMOKE_SCRIPT_SHA, 'receipt_sha256': sha(receipt), 'command': command,
        'required_values': required, 'actual_values': values, 'public_navigation_count': 0})
    return output


def main():
    if os.geteuid() != 0:
        raise RuntimeError('root required for tcpdump and explicit uid65534 controller')
    if sha(DESIGN) != DESIGN_SHA or sha(CONTROLLER) != CONTROLLER_SHA:
        raise RuntimeError('registered design/controller hash mismatch')
    design = json.loads(DESIGN.read_text())
    assert len(design['sessions']) == 48 and design['controller_sha256'] == CONTROLLER_SHA
    assert sha(N_PLAN) == N_PLAN_SHA and sha(N_RUNNER) == N_RUNNER_SHA
    previous = json.loads(N_PLAN.read_text())
    authorization = json.loads(AUTH.read_text())
    assert sha(AUTH) == previous['authorization_sha256']
    assert authorization.get('accepted') is True and authorization.get('scope') == 'N_preflight_8'
    assert authorization.get('design_sha256') == N_DESIGN_SHA
    smoke_path = Path(authorization['smoke_receipt_path']).resolve()
    assert smoke_path.is_relative_to(ROOT.resolve())
    assert sha(smoke_path) == authorization['smoke_receipt_sha256']
    smoke = json.loads(smoke_path.read_text())
    assert smoke['status'] == 'diagnostics_complete' and smoke['uid'] == smoke['euid'] == 65534
    assert smoke['browser']['executable'] == str(CHROME)
    assert smoke['sandbox_page']['readyState'] == 'complete' and smoke['sandbox_page']['body'].strip()
    # N authorization identifies prior evidence; the registered O design defines this new work.
    route_text = Path('/proc/net/route').read_text()
    routes = [line.split() for line in route_text.splitlines()[1:]]
    defaults = [r for r in routes if r[1] == r[7] == '00000000' and int(r[3], 16) & 1]
    if len(defaults) != 1:
        raise RuntimeError(f'exactly one IPv4 default route required, got {len(defaults)}')
    interface = defaults[0][0]
    tcpdump = Path(shutil.which('tcpdump') or '/missing-tcpdump').resolve()
    binaries = {'chrome': CHROME, 'node': NODE, 'tcpdump': tcpdump}
    tools = {}
    for name, binary in binaries.items():
        version = subprocess.run([str(binary), '--version'], capture_output=True, text=True,
                                 timeout=10, check=True)
        tools[name] = {'path': str(binary), 'sha256': sha(binary),
                       'version': (version.stdout + version.stderr).strip()}
    for name in binaries:
        if tools[name] != previous['tools'][name]:
            raise RuntimeError(f'current {name} identity differs from sandboxed N environment')
    fresh_smoke_output = refresh_sandbox()
    fresh_smoke_path = fresh_smoke_output / 'sandbox_cdp_smoke.json'
    urls = {}
    for row in design['sessions']:
        assert row['id'].startswith('O_development_') and row['split'] == 'development'
        assert row['observation_ms'] == 10000 and row['model_inference_permitted'] is False
        service, url = row['service'], row['url']
        assert service not in urls or urls[service] == url
        urls[service] = url
    assert len(urls) == 8
    dns, rows = {}, []
    for service, url in urls.items():
        host = urlsplit(url).hostname
        record = {'host': host, 'resolved_utc': utc(), 'candidates_ipv4': [], 'pinned_ipv4': None}
        try:
            record['candidates_ipv4'] = list(dict.fromkeys(
                x[4][0] for x in socket.getaddrinfo(host, 443, socket.AF_INET, socket.SOCK_DGRAM)))
            public = [x for x in record['candidates_ipv4'] if ipaddress.ip_address(x).is_global]
            if not public:
                raise RuntimeError('no public IPv4 candidate')
            record['pinned_ipv4'] = public[0]
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
        dns[service] = record
    for registered in design['sessions']:
        row = dict(registered)
        row.update(host=dns[row['service']]['host'],
                   pinned_ipv4=dns[row['service']]['pinned_ipv4'],
                   controller_runtime_path=str(CONTROLLER), folder=str(OUT / row['id']))
        rows.append(row)
    OUT.mkdir(mode=0o755)  # Never overwrite or resume/retry the registered 48-session batch.
    PRIVATE.mkdir(mode=0o755)
    metadata = OUT / 'metadata'
    metadata.mkdir()
    for source, name in [(DESIGN, 'design.json'), (CONTROLLER, 'controller_deadline.cjs'),
                         (Path(__file__), 'run_cloud_development.py'), (AUTH, 'sandbox_authorization.json'),
                         (smoke_path, 'N_sandbox_cdp_smoke.json'), (N_PLAN, 'N_capture_plan.json'),
                         (N_RUNNER, 'N_run_cloud_preflight.py'), (SMOKE_SCRIPT, 'sandbox_cdp_smoke_v2.cjs')]:
        shutil.copyfile(source, metadata / name)
    for source in sorted(fresh_smoke_output.iterdir()):
        if source.is_file():
            shutil.copyfile(source, metadata / ('sandbox_refresh_' + source.name))
    (metadata / 'proc_net_route.txt').write_text(route_text)
    plan = {'status': 'registered_before_any_capture', 'registered_utc': utc(),
            'stage': 'O_independent_environment_development', 'sessions': rows,
            'design_sha256': DESIGN_SHA, 'controller_sha256': CONTROLLER_SHA,
            'capture_script_sha256': sha(__file__), 'tools': tools,
            'environment': {'platform': platform.platform(), 'python': sys.version,
                            'capture_uid': os.geteuid(), 'controller_uid': 65534,
                            'interface': interface,
                            'gateway_ipv4': socket.inet_ntoa(struct.pack('<I', int(defaults[0][2], 16))),
                            'container_image': None},
            'source_urls_plan': 'experiments/2026-10-04_native_diversity/development/plan.json',
            'source_urls_plan_sha256': design['sources_sha256'][
                'experiments/2026-10-04_native_diversity/development/plan.json'], 'dns': dns,
            'source_inputs_sha256': {str(DESIGN): sha(DESIGN), str(CONTROLLER): sha(CONTROLLER),
                str(N_PLAN): sha(N_PLAN), str(N_RUNNER): sha(N_RUNNER), str(AUTH): sha(AUTH),
                str(smoke_path): sha(smoke_path), str(SMOKE_SCRIPT): sha(SMOKE_SCRIPT),
                str(fresh_smoke_path): sha(fresh_smoke_path)},
            'sandbox_identity_check': 'Fresh O internal-page sandbox diagnostics passed, with current matching Chrome/Node/tcpdump binaries; actual Yama values retained',
            'N_authorization_sha256': sha(AUTH), 'N_smoke_receipt_sha256': sha(smoke_path),
            'smoke_receipt_sha256': sha(fresh_smoke_path),
            'capture': {'filter': 'udp port 443', 'max_packets': 40000, 'buffer_kib': 65536,
                        'snaplen': 0, 'promiscuous': False, 'immediate_mode': True,
                        'packet_buffered': True, 'controller_timeout_s': 40, 'attempts_per_session': 1},
            'local_admission_required': ['controller success and exact interception policy',
                'HTTP/3 main document HTTP200 with verified certificate and exact endpoint host',
                'unique stable endpoint tuple matched between NetLog and PCAP',
                'zero capture loss, no cap truncation, complete capture/exporter evidence',
                'native exporter raw first500ms int32 3x30 prefix parity'],
            'cohort_role': 'development', 'all_N_preflight_excluded_from': ['train', 'development', 'finaltest'],
            'model_inference_permitted': False, 'new_model_forwards': 0,
            'metadata_hashes': {p.name: sha(p) for p in sorted(metadata.iterdir())}}
    save(OUT / 'plan.json', plan)
    manifest = {'status': 'collecting', 'plan_sha256': sha(OUT / 'plan.json'),
                'sessions': [], 'model_inference_permitted': False, 'new_model_forwards': 0}
    save(OUT / 'capture_manifest.json', manifest)
    for row in rows:
        if row['pinned_ipv4'] is None:
            result = {**row, 'attempt': 0, 'errors': ['dns_failed_before_capture'],
                      'capture_quality_ok': False, 'admission_status': 'excluded_dns_failure'}
        else:
            try:
                result = collect(row, tcpdump, interface)
            except Exception as exc:
                result = {**row, 'errors': [f'{type(exc).__name__}: {exc}'],
                          'capture_quality_ok': False, 'admission_status': 'excluded_runner_failure'}
        manifest['sessions'].append(result)
        save(OUT / 'capture_manifest.json', manifest)
        print(json.dumps({'id': row['id'], 'capture_quality_ok': result['capture_quality_ok'],
                          'controller_returncode': result.get('controller_returncode'),
                          'errors': result['errors']}), flush=True)
    manifest.update(status='collection_finished_admission_pending', ended_utc=utc())
    save(OUT / 'capture_manifest.json', manifest)
    archive = ROOT / 'O_development_capture.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():
                bundle.write(file, file.relative_to(ROOT))
    summary = {'status': manifest['status'], 'sessions_recorded': len(manifest['sessions']),
               'capture_quality_pass': sum(x['capture_quality_ok'] for x in manifest['sessions']),
               'admitted_sessions': None, 'new_model_forwards': 0,
               'zip': str(archive), 'zip_sha256': sha(archive), 'zip_bytes': archive.stat().st_size}
    save(ROOT / 'O_development_capture_transfer.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

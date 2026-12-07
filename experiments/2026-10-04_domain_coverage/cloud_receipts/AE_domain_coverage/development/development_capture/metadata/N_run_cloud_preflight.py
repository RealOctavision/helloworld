#!/usr/bin/env python3
"""Collect the registered eight N preflights once; admission is a later local step."""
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
CONTROLLER = ROOT / 'controller_colab.cjs'
DESIGN = ROOT / 'design.json'
AUTH = ROOT / 'sandbox_authorization.json'
DESIGN_SHA = '5dbe7675f79fa919ac3482b98d2464a46f39eb5d96917eabb19d5969077c7aac'
CONTROLLER_SHA = '19a7c5e4ae04ac1705ec4f7720c7f2af1f71fb462d24b6e7df4c032d0a5366bc'
SOURCE_PLAN_SHA = '43ce0b1f1c93e0ac53111539a8383751d2136e422f230612ac0e6efc0814c7bd'
URLS = {'youtube': 'https://www.youtube.com/', 'spotify': 'https://open.spotify.com/',
        'cloudflare': 'https://www.cloudflare.com/', 'python': 'https://www.python.org/'}
OUT = ROOT / 'preflight_capture'
PRIVATE = ROOT / 'preflight_profiles'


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


def main():
    if os.geteuid() != 0:
        raise RuntimeError('root required for tcpdump and explicit uid65534 controller')
    if sha(DESIGN) != DESIGN_SHA or sha(CONTROLLER) != CONTROLLER_SHA:
        raise RuntimeError('registered design/controller hash mismatch')
    authorization = json.loads(AUTH.read_text())
    assert authorization.get('accepted') is True and authorization.get('scope') == 'N_preflight_8'
    assert authorization.get('design_sha256') == DESIGN_SHA
    smoke_path = Path(authorization['smoke_receipt_path']).resolve()
    assert smoke_path.is_relative_to(ROOT.resolve())
    assert sha(smoke_path) == authorization['smoke_receipt_sha256']
    smoke = json.loads(smoke_path.read_text())
    assert smoke['status'] == 'diagnostics_complete' and smoke['uid'] == smoke['euid'] == 65534
    assert smoke['browser']['executable'] == str(CHROME)
    assert smoke['sandbox_page']['readyState'] == 'complete' and smoke['sandbox_page']['body'].strip()
    # Effective sandbox text is reviewed by the parent; this runner never grants acceptance.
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
    dns, rows = {}, []
    for service, url in URLS.items():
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
        for mode in ('fullpage', 'document_only'):
            session_id = f'N_preflight_{service}_{mode}_1'
            rows.append({'id': session_id, 'session_id': session_id, 'split': 'preflight',
                         'service': service, 'known': service in ('youtube', 'spotify'),
                         'mode': mode, 'workload': 'homepage' if mode == 'fullpage' else mode,
                         'url': url, 'host': host, 'pinned_ipv4': record['pinned_ipv4'],
                         'controller': str(CONTROLLER), 'observation_ms': 10000,
                         'folder': str(OUT / session_id), 'model_inference_permitted': False})
    OUT.mkdir(mode=0o755)  # Never overwrite or resume/retry this registered eight-session batch.
    PRIVATE.mkdir(mode=0o755)
    metadata = OUT / 'metadata'
    metadata.mkdir()
    for source, name in [(DESIGN, 'design.json'), (CONTROLLER, 'controller_colab.cjs'),
                         (Path(__file__), 'run_cloud_preflight.py'), (AUTH, 'sandbox_authorization.json'),
                         (smoke_path, 'sandbox_cdp_smoke.json')]:
        shutil.copyfile(source, metadata / name)
    (metadata / 'proc_net_route.txt').write_text(route_text)
    plan = {'status': 'registered_before_any_capture', 'registered_utc': utc(),
            'stage': 'N_independent_environment_feasibility', 'sessions': rows,
            'design_sha256': DESIGN_SHA, 'controller_sha256': CONTROLLER_SHA,
            'capture_script_sha256': sha(__file__), 'tools': tools,
            'environment': {'platform': platform.platform(), 'python': sys.version,
                            'capture_uid': os.geteuid(), 'controller_uid': 65534,
                            'interface': interface,
                            'gateway_ipv4': socket.inet_ntoa(struct.pack('<I', int(defaults[0][2], 16))),
                            'container_image': None},
            'source_urls_plan': 'experiments/2026-10-04_native_diversity/train/plan.json',
            'source_urls_plan_sha256': SOURCE_PLAN_SHA, 'dns': dns,
            'authorization_sha256': sha(AUTH), 'smoke_receipt_sha256': sha(smoke_path),
            'capture': {'filter': 'udp port 443', 'max_packets': 40000, 'buffer_kib': 65536,
                        'snaplen': 0, 'promiscuous': False, 'immediate_mode': True,
                        'packet_buffered': True, 'controller_timeout_s': 40, 'attempts_per_cell': 1},
            'local_admission_required': ['controller success and exact interception policy',
                'HTTP/3 main document HTTP200 with verified certificate and exact endpoint host',
                'unique stable endpoint tuple matched between NetLog and PCAP',
                'zero capture loss, no cap truncation, complete capture/exporter evidence',
                'native exporter raw first500ms int32 3x30 prefix parity'],
            'all_preflight_excluded_from': ['train', 'development', 'finaltest'],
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
    archive = ROOT / 'N_preflight_capture.zip'
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for file in sorted(OUT.rglob('*')):
            if file.is_file():
                bundle.write(file, file.relative_to(ROOT))
    summary = {'status': manifest['status'], 'sessions_recorded': len(manifest['sessions']),
               'capture_quality_pass': sum(x['capture_quality_ok'] for x in manifest['sessions']),
               'admitted_sessions': None, 'new_model_forwards': 0,
               'zip': str(archive), 'zip_sha256': sha(archive), 'zip_bytes': archive.stat().st_size}
    save(ROOT / 'N_preflight_capture_transfer.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()

"""Collect registered disposable-browser sessions. Never run model inference."""
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import argparse
import hashlib
import ipaddress
import json
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IMAGE = 'sha256:394c5c2679ea2a2092e90e6edb07263209d6988064fbb8f2623bf993a1fc57b3'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
COMMAND = r'''
set -eu
umask 077
hostname -i > /output/client_ip.txt
chromium --version > /output/chromium-version.txt
node --version > /output/node-version.txt
tcpdump --immediate-mode -B 65536 -i eth0 -p -n -s 0 -c 40000 -U -Z root -w /output/capture.pcap 'udp port 443' > /output/capture.log 2>&1 &
capture_pid=$!
trap 'kill -INT "$capture_pid" 2>/dev/null || true; wait "$capture_pid" || true' EXIT
for attempt in {1..40}; do
    if grep -q 'listening on' /output/capture.log; then break; fi
    kill -0 "$capture_pid"
    sleep 0.05
done
grep -q 'listening on' /output/capture.log
setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs \
    timeout -s TERM -k 3s 40s node --experimental-websocket /control/controller.cjs "$5" "$1" "$2" "$3" /output "$4" \
    > /output/controller.log 2>&1 && status=0 || status=$?
printf '%s\n' "$status" > /output/client-exit.txt
sleep 0.1
'''


def main(plan_path):
    plan_path = plan_path.resolve()
    plan = json.loads(plan_path.read_text())
    out = plan_path.parent / 'captures'
    out.mkdir(exist_ok=False)
    image = subprocess.check_output(['docker', 'image', 'inspect', 'quic-capstone-document:20261003',
                                    '--format', '{{.Id}}'], text=True).strip()
    assert image == IMAGE == plan['image_id']
    assert plan['max_capture_packets'] == 40000
    assert len({r['id'] for r in plan['sessions']}) == len(plan['sessions'])
    manifest = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
        image_id=image, plan_sha256=sha(plan_path), capture_script_sha256=sha(Path(__file__)),
        runs=[], new_fits=0, inference_performed=False)
    def save():
        path = out / 'manifest.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
        temporary.replace(path)
    save()
    for case in plan['sessions']:
        assert re.fullmatch(r'[a-z0-9_]+', case['id'])
        assert case.get('mode', 'fullpage') in ['fullpage', 'document_only']
        controller = ROOT / case['controller']
        assert sha(controller) == plan['controller_sha256'][case['controller']]
        host = urlsplit(case['url']).hostname
        assert urlsplit(case['url']).scheme == 'https' and not urlsplit(case['url']).username
        # Resolve afresh per session. Peer choice is recorded, never selected by model scores.
        resolved = subprocess.check_output(['docker', 'run', '--rm', '--cap-drop', 'ALL', '--read-only',
                                           image, 'getent', 'ahostsv4', host], text=True, timeout=20)
        ipv4 = str(ipaddress.IPv4Address(resolved.split()[0]))
        for attempt in range(2):
            folder = out / (case['id'] + ('_quality_retry' if attempt else ''))
            folder.mkdir()
            name = 'quic-adapt-' + folder.name.replace('_', '-')
            command = ['docker', 'run', '--rm', '--name', name, '--cap-drop', 'ALL',
                '--cap-add', 'NET_RAW', '--cap-add', 'SETUID', '--cap-add', 'SETGID', '--cap-add', 'SETPCAP',
                '--security-opt', 'no-new-privileges', '--read-only', '--tmpfs', '/tmp',
                '--memory', '2g', '--cpus', '2', '--pids-limit', '256', '--shm-size', '256m',
                '--mount', f'type=bind,src={folder},dst=/output',
                '--mount', f'type=bind,src={controller},dst=/control/controller.cjs,readonly',
                image, 'bash', '-c', COMMAND, '--', case['url'], host, ipv4, str(case['observation_ms']), case.get('mode', 'fullpage')]
            row = dict(case, attempt=attempt, folder=folder.name, pinned_ipv4=ipv4,
                controller_sha256=sha(controller), started_utc=datetime.now(timezone.utc).isoformat(), command=command)
            manifest['active_session'] = dict(id=case['id'], container=name, folder=folder.name)
            save()
            try:
                with (folder/'container.log').open('w') as stream:
                    result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=55)
                row['container_exit'] = result.returncode
            except subprocess.TimeoutExpired:
                subprocess.run(['docker', 'rm', '-f', name], capture_output=True)
                row['container_exit'] = 'outer_timeout'
            counts = {}
            log = (folder/'capture.log').read_text() if (folder/'capture.log').exists() else ''
            for key, phrase in [('captured','captured'),('received','received by filter'),('dropped','dropped by kernel')]:
                match = re.search(r'(\d+) packets '+phrase, log)
                counts[key] = int(match.group(1)) if match else None
            row.update(counts=counts,
                capture_quality_pass=counts['captured'] is not None and 0 < counts['captured'] < 40000
                    and counts['captured'] == counts['received'] and counts['dropped'] == 0,
                client_exit=int((folder/'client-exit.txt').read_text()) if (folder/'client-exit.txt').exists() else None,
                files_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()},
                completed_utc=datetime.now(timezone.utc).isoformat())
            manifest['runs'].append(row)
            manifest.pop('active_session', None)
            save()
            print(json.dumps(dict(id=case['id'], attempt=attempt, exit=row['client_exit'], counts=counts)), flush=True)
            if row['client_exit'] != 0:
                manifest['status'] = 'controller_failure'
                save()
                raise RuntimeError('Controller failure requires diagnosis: '+folder.name)
            if row['capture_quality_pass'] or not ((counts['dropped'] or 0) > 0 or counts['captured'] == 40000):
                break
    manifest.update(status='capture_complete', completed_utc=datetime.now(timezone.utc).isoformat())
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plan', type=Path)
    main(parser.parse_args().plan)

"""Bounded public-page client comparison, isolated from personal browser traffic."""
from datetime import datetime, timezone
import ipaddress
import json
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'pilot/exporter'))
from pcap_to_predictions import sha256

COMMAND = r'''
set -eu
umask 077
hostname -i > /output/client_ip.txt
curl --version > /output/curl-version.txt
chromium --version > /output/chromium-version.txt
tcpdump --immediate-mode -B 16384 -i eth0 -p -n -s 0 -c 12000 -U -Z root -w /output/capture.pcap 'udp port 443' > /output/capture.log 2>&1 &
capture_pid=$!
trap 'kill -INT "$capture_pid" 2>/dev/null || true; wait "$capture_pid" || true' EXIT
for attempt in {1..40}; do
    if grep -q 'listening on' /output/capture.log; then break; fi
    kill -0 "$capture_pid"
    sleep 0.05
done
grep -q 'listening on' /output/capture.log
if [ "$1" = curl ]; then
    curl --http3-only --ipv4 --noproxy '*' --silent --show-error \
        --connect-timeout 5 --max-time 12 --max-filesize 2097152 \
        --resolve "$3:443:$4" --output /dev/null --write-out '%{json}\n' \
        --url "$2" > /output/client.json 2> /output/client-error.txt && status=0 || status=$?
else
    # Disposable test browser runs without nested sandbox; Docker isolation remains.
    # Drop every browser capability and prevent gaining privileges before network work.
    setpriv --bounding-set=-all --inh-caps=-all --ambient-caps=-all --no-new-privs \
        timeout -s TERM -k 3s 12s chromium --headless --no-sandbox --disable-gpu \
        --user-data-dir=/tmp/profile --no-first-run --no-default-browser-check \
        --no-proxy-server --disable-background-networking --disable-sync --disable-extensions \
        --disable-component-update --enable-quic --origin-to-force-quic-on="$3:443" \
        --host-resolver-rules="MAP $3 $4" --log-net-log=/output/netlog.json \
        --net-log-capture-mode=Default --timeout=10000 --dump-dom "$2" \
        > /dev/null 2> /output/browser-stderr.txt && status=0 || status=$?
fi
printf '%s\n' "$status" > /output/client-exit.txt
sleep 0.1
'''


def main():
    plan = json.loads((HERE/'plan.json').read_text())
    out = HERE/'captures'
    out.mkdir(exist_ok=False)
    image = subprocess.check_output(['docker','image','inspect','quic-capstone-browser:20261003',
                                    '--format','{{.Id}}'], text=True).strip()
    record = dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
                  image_id=image, plan_sha256=sha256(HERE/'plan.json'), script_sha256=sha256(Path(__file__)),
                  pinned_ipv4={}, runs=[], new_fits=0,
                  isolation='Fresh read-only Docker, default seccomp, no-new-privileges, no host network/profile; only output mount. Nested Chromium sandbox unavailable; browser drops all capabilities.')
    path = out/'manifest.json'
    def save():
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
    for service in plan['services']:
        host = urlsplit(plan['urls'][service]).hostname
        resolved = subprocess.check_output(['docker','run','--rm','--cap-drop','ALL','--read-only',image,
                                           'getent','ahostsv4',host], text=True, timeout=20)
        address = str(ipaddress.IPv4Address(resolved.split()[0]))
        record['pinned_ipv4'][service] = address
    save()
    for service, client in plan['order']:
        folder = out/f'{service}_{client}'
        folder.mkdir()
        name = f'quic-20261003-{service}-{client.replace("_", "-")}'
        url = plan['urls'][service]
        command = ['docker','run','--rm','--name',name,'--cap-drop','ALL',
            '--cap-add','NET_RAW','--cap-add','SETUID','--cap-add','SETGID','--cap-add','SETPCAP',
            '--security-opt','no-new-privileges','--read-only','--tmpfs','/tmp',
            '--memory','2g','--cpus','2','--pids-limit','256','--shm-size','256m',
            '--mount',f'type=bind,src={folder},dst=/output',image,
            'bash','-c',COMMAND,'--',client,url,urlsplit(url).hostname,record['pinned_ipv4'][service]]
        row = dict(service=service, client=client, command=command)
        try:
            with (folder/'container.log').open('w') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=35)
            row['container_exit'] = result.returncode
        except subprocess.TimeoutExpired:
            subprocess.run(['docker','rm','-f',name], capture_output=True)
            row['container_exit'] = 'outer_timeout'
        log = (folder/'capture.log').read_text() if (folder/'capture.log').exists() else ''
        counts = {}
        for key, phrase in [('captured','captured'),('received','received by filter'),('dropped','dropped by kernel')]:
            match = re.search(r'(\d+) packets '+phrase,log)
            counts[key] = int(match.group(1)) if match else None
        row.update(counts=counts, capture_quality_pass=(counts['captured'] is not None
            and 0 < counts['captured'] < plan['max_capture_packets']
            and counts['captured'] == counts['received'] and counts['dropped'] == 0),
            client_exit=int((folder/'client-exit.txt').read_text()) if (folder/'client-exit.txt').exists() else None,
            files_sha256={p.name:sha256(p) for p in folder.iterdir() if p.is_file()})
        record['runs'].append(row)
        save()
        print(service,client,row['client_exit'],counts,flush=True)
    record['status']='capture_complete'
    save()


if __name__ == '__main__':
    main()

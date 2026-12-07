"""Capture four preregistered content-diversity sessions before any new model inference."""
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import subprocess
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
COMMAND=r'''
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
    timeout -s TERM -k 3s 40s node --experimental-websocket /control/controller.cjs "$1" "$2" "$3" "$4" /output 20000 \
    > /output/controller.log 2>&1 && status=0 || status=$?
printf '%s\n' "$status" > /output/client-exit.txt
sleep 0.1
'''


def main():
    plan=json.loads((HERE/'plan.json').read_text())
    out=HERE/'captures';out.mkdir(exist_ok=False)
    image=subprocess.check_output(['docker','image','inspect','quic-capstone-document:20261003',
                                   '--format','{{.Id}}'],text=True).strip()
    manifest=dict(status='running',started_utc=datetime.now(timezone.utc).isoformat(),image_id=image,
        plan_sha256=sha(HERE/'plan.json'),capture_script_sha256=sha(Path(__file__)),
        controller_sha256=sha(HERE/'controller.cjs'),pinned_ipv4={},runs=[],new_fits=0)
    def save():
        (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    assert image=='sha256:394c5c2679ea2a2092e90e6edb07263209d6988064fbb8f2623bf993a1fc57b3'
    assert sha(HERE/'controller.cjs')==plan['controller_sha256']
    resolved_by_host={}
    for service in plan['services']:
        host=urlsplit(plan['urls'][service]).hostname
        if host not in resolved_by_host:
            resolved=subprocess.check_output(['docker','run','--rm','--cap-drop','ALL','--read-only',image,
                'getent','ahostsv4',host],text=True,timeout=20)
            resolved_by_host[host]=str(ipaddress.IPv4Address(resolved.split()[0]))
        manifest['pinned_ipv4'][service]=resolved_by_host[host]

    save()
    for service,condition in plan['order']:
        for attempt in range(2):
            folder=out/(f'{service}_{condition}'+('_quality_retry' if attempt else ''))
            folder.mkdir()
            name=f'quic-video-diverse-{service}-{condition.replace("_","-")}-{attempt}'
            url=plan['urls'][service]
            command=['docker','run','--rm','--name',name,'--cap-drop','ALL',
                '--cap-add','NET_RAW','--cap-add','SETUID','--cap-add','SETGID','--cap-add','SETPCAP',
                '--security-opt','no-new-privileges','--read-only','--tmpfs','/tmp',
                '--memory','2g','--cpus','2','--pids-limit','256','--shm-size','256m',
                '--mount',f'type=bind,src={folder},dst=/output',
                '--mount',f'type=bind,src={HERE/"controller.cjs"},dst=/control/controller.cjs,readonly',
                image,'bash','-c',COMMAND,'--',condition,url,urlsplit(url).hostname,
                manifest['pinned_ipv4'][service]]
            row=dict(service=service,condition=condition,attempt=attempt,folder=folder.name,command=command)
            try:
                with (folder/'container.log').open('w') as stream:
                    result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,timeout=55)
                row['container_exit']=result.returncode
            except subprocess.TimeoutExpired:
                subprocess.run(['docker','rm','-f',name],capture_output=True)
                row['container_exit']='outer_timeout'
            log=(folder/'capture.log').read_text() if (folder/'capture.log').exists() else ''
            counts={}
            for key,phrase in [('captured','captured'),('received','received by filter'),('dropped','dropped by kernel')]:
                match=re.search(r'(\d+) packets '+phrase,log)
                counts[key]=int(match.group(1)) if match else None
            row.update(counts=counts,capture_quality_pass=(counts['captured'] is not None
                and 0<counts['captured']<plan['max_capture_packets']
                and counts['captured']==counts['received'] and counts['dropped']==0),
                client_exit=int((folder/'client-exit.txt').read_text()) if (folder/'client-exit.txt').exists() else None,
                files_sha256={p.name:sha(p) for p in folder.iterdir() if p.is_file()})
            manifest['runs'].append(row);save()
            print(folder.name,row['client_exit'],counts,flush=True)
            # Only measured packet loss/capture saturation authorizes a quality retry.
            # Controller failures end capture work for diagnosis before inference.
            if row['client_exit']!=0:
                manifest['status']='controller_failure';save()
                raise RuntimeError(f'Controller failed: {folder.name}')
            if row['capture_quality_pass'] or not ((counts['dropped'] or 0)>0 or counts['captured']==plan['max_capture_packets']):
                break
    manifest['status']='capture_complete';manifest['completed_utc']=datetime.now(timezone.utc).isoformat();save()


if __name__=='__main__':
    main()

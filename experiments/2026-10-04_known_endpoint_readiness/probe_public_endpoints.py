"""Q: four once-only public GETs; transport readiness, not model evaluation.

No PCAP, personal profile, cookies, authentication, redirects, impersonation,
model loading, training or security changes. Run in the existing Colab runtime.
"""
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import hashlib
import importlib.metadata
import json
import time

from curl_cffi import Curl, CurlOpt, CurlInfo, CurlHttpVersion

ROOT = Path('/content/quic_independent_probe_20261004/Q_endpoint_readiness')
CANDIDATES = [
    ('google-www', 'https://www.google.com/', 'unadapted_known_candidate'),
    ('facebook-web', 'https://www.facebook.com/', 'unadapted_known_candidate'),
    ('microsoft-outlook', 'https://outlook.live.com/', 'unadapted_known_candidate'),
    ('youtube', 'https://www.youtube.com/', 'previously_adapted_transport_control'),
]


def now():
    return datetime.now(timezone.utc).isoformat()


def main():
    ROOT.mkdir(exist_ok=False)
    report = dict(stage='Q_public_endpoint_transport_readiness', started_utc=now(),
        status='running', curl_cffi_version=importlib.metadata.version('curl-cffi'),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        planned_requests=[dict(label=x, url=y, role=z) for x,y,z in CANDIDATES],
        attempts_per_endpoint=1, follow_redirects=False, verify_certificates=True,
        protocol='HTTP3_ONLY', timeout_seconds=15, connect_timeout_seconds=5,
        body_limit_bytes=2097152, user_agent='quic-capstone-endpoint-feasibility/1.0',
        new_captures=0, new_model_forwards=0, fits=0, results=[],
        limitations='curl readiness cannot establish browser availability, semantic ground truth, or representative application use; all Q requests excluded from train/development/finaltest')
    path = ROOT/'readout.json'
    def save():
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    save()
    for label,url,role in CANDIDATES:
        row = dict(label=label, url=url, role=role, started_utc=now())
        body_hash=hashlib.sha256()
        body_bytes=0
        headers=BytesIO()
        def consume(chunk):
            nonlocal body_bytes
            body_bytes += len(chunk)
            body_hash.update(chunk)
            return len(chunk) if body_bytes <= report['body_limit_bytes'] else 0
        start=time.monotonic()
        c=Curl()
        try:
            for option,value in [
                (CurlOpt.URL,url.encode()), (CurlOpt.HTTP_VERSION,CurlHttpVersion.V3ONLY),
                (CurlOpt.FOLLOWLOCATION,0), (CurlOpt.SSL_VERIFYPEER,1),
                (CurlOpt.SSL_VERIFYHOST,2), (CurlOpt.TIMEOUT_MS,15000),
                (CurlOpt.CONNECTTIMEOUT_MS,5000), (CurlOpt.IPRESOLVE,1),
                (CurlOpt.PROXY,b''),
                (CurlOpt.USERAGENT,report['user_agent'].encode()),
                (CurlOpt.WRITEFUNCTION,consume), (CurlOpt.HEADERDATA,headers),
            ]:
                c.setopt(option,value)
            c.perform()
            row['transfer_complete']=True
        except Exception as error:
            row.update(transfer_complete=False,error_type=type(error).__name__,error=str(error))
        finally:
            for name,info in [('http_status',CurlInfo.RESPONSE_CODE),('http_version',CurlInfo.HTTP_VERSION),
                ('ssl_verify_result',CurlInfo.SSL_VERIFYRESULT),('redirect_count',CurlInfo.REDIRECT_COUNT),
                ('primary_ip',CurlInfo.PRIMARY_IP),('primary_port',CurlInfo.PRIMARY_PORT)]:
                try:
                    v=c.getinfo(info)
                    row[name]=v.decode(errors='replace') if isinstance(v,bytes) else v
                except Exception as error:
                    row[name]=dict(unavailable=type(error).__name__)
            c.close()
        # Only public routing/content headers are retained; never persist Set-Cookie.
        safe_headers={}
        for line in headers.getvalue().decode(errors='replace').splitlines():
            name,sep,value=line.partition(':')
            if sep and name.lower() in ('location','content-type','alt-svc'):
                safe_headers.setdefault(name.lower(),[]).append(value.strip())
        row.update(headers=safe_headers,body_bytes=body_bytes,body_sha256=body_hash.hexdigest(),
            elapsed_seconds=time.monotonic()-start,ended_utc=now())
        row['transport_ready_for_browser_probe']=(row['transfer_complete'] and
            row.get('http_status')==200 and row.get('http_version')==int(CurlHttpVersion.V3) and
            row.get('ssl_verify_result')==0 and row.get('redirect_count')==0 and
            'location' not in safe_headers)
        report['results'].append(row)
        save()
        print(json.dumps(row,ensure_ascii=False),flush=True)
    report.update(status='complete',ended_utc=now(),actual_requests=len(report['results']))
    save()
    print('Q_READOUT_SHA256',hashlib.sha256(path.read_bytes()).hexdigest(),flush=True)
    print('Q_COMPLETE',flush=True)


if __name__=='__main__':
    main()

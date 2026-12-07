from pathlib import Path
from datetime import datetime,timezone
import requests,json,hashlib,shutil,re
root=Path('/content/quic_autoloop_20261001');out=root/'cross_period_quic22';out.mkdir(exist_ok=True)
assert json.loads((root/'deadline_trainable_order_queue.json').read_text())['status']=='stage_complete'
receipt=dict(observed_at_utc=datetime.now(timezone.utc).isoformat(),api_url='https://zenodo.org/api/records/10728760',disk_free_bytes=shutil.disk_usage(root).free)
try:
    with requests.get(receipt['api_url'],timeout=(10,25),stream=True) as response:
        response.raise_for_status();body=b''
        for chunk in response.iter_content(16384):
            body+=chunk
            if len(body)>2_000_000:raise ValueError('Unexpectedly large metadata')
    record=json.loads(body);assert record['id']==10728760
    (out/'zenodo_record.json').write_bytes(body)
    files=[{k:v for k,v in item.items() if k in ['key','size','checksum','links']} for item in record['files']]
    receipt.update(metadata_sha256=hashlib.sha256(body).hexdigest(),files=files)
    archive=next(x for x in files if x['key']=='cesnet-quic22.zip');url=archive['links']['self']
    assert url.startswith('https://zenodo.org/')
    with requests.get(url,headers={'Range':'bytes=-65536'},timeout=(10,25),stream=True) as response:
        receipt['range_probe']=dict(status_code=response.status_code,final_url=response.url,headers={k:v for k,v in response.headers.items() if k.lower() in ['content-length','content-range','content-type','accept-ranges','etag']})
        body=b''
        for chunk in response.iter_content(8192):
            body+=chunk
            if len(body)>=65536:break
        receipt['range_probe'].update(bytes_read=len(body),sha256=hashlib.sha256(body).hexdigest())
        if response.status_code==206:
            match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers['Content-Range'])
            assert match and int(match[3])==archive['size'] and int(match[2])-int(match[1])+1==len(body)==65536
            (out/'archive_tail.bin').write_bytes(body)
            receipt['range_probe'].update(zip_end_signature=b'PK\x05\x06' in body,zip64_signature=b'PK\x06\x06' in body)
except (requests.RequestException,ValueError,KeyError,StopIteration,AssertionError) as exc:
    receipt.update(error_type=type(exc).__name__,error=str(exc))
(out/'access_probe.json').write_text(json.dumps(receipt,indent=2))
print('QUIC22_ZENODO_PROBE_BEGIN')
print(json.dumps(receipt))
print('QUIC22_ZENODO_PROBE_END')

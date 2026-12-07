from pathlib import Path
from datetime import datetime,timezone
import requests,json,hashlib
root=Path('/content/quic_autoloop_20261001')
url='https://liberouter.org/datazoo/download?bucket=cesnet-quic22&file=CESNET-QUIC22-XS.h5'
receipt=dict(url=url,observed_at_utc=datetime.now(timezone.utc).isoformat(),method='Single streamed GET Range bytes=0-1023; read at most1024bytes, thenclose')
try:
    with requests.get(url,headers={'Range':'bytes=0-1023'},timeout=(10,20),stream=True) as response:
        prefix=next(response.iter_content(chunk_size=1024),b'')
        receipt.update(status_code=response.status_code,final_url=response.url,headers={k:v for k,v in response.headers.items() if k.lower() in ['content-length','content-range','content-type','accept-ranges','last-modified','etag']},bytes_read=len(prefix),prefix_sha256=hashlib.sha256(prefix).hexdigest(),hdf5_magic=prefix.startswith(b'\x89HDF\r\n\x1a\n'))
except requests.RequestException as exc:
    receipt.update(error_type=type(exc).__name__,error=str(exc))
(root/'quic22_access_retry.json').write_text(json.dumps(receipt,indent=2))
print('QUIC22_ACCESS_RETRY_BEGIN')
print(json.dumps(receipt))
print('QUIC22_ACCESS_RETRY_END')

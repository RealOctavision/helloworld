"""Fetch only April HDF5 chunks from the official DataZoo S release, binding every range to its ETag."""
import concurrent.futures
import hashlib
import io
import json
from pathlib import Path
import ssl
import time
import urllib.request
from urllib.parse import urlsplit

import certifi
import h5py

HERE = Path(__file__).resolve().parent
CACHE = Path('/private/tmp/capstone-s-april-locked/ranges')
URL = 'https://liberouter.org/datazoo/download?bucket=cesnet-quicext-25&file=CESNET-QUICEXT-25-S.h5'
SIZE = 8836727360
ETAG = '"5b1420613ebd84d05ea880de752ee6b4-1054"'
CTX = ssl.create_default_context(cafile=certifi.where())
PAGE = 262144

def checksum(data):
    return hashlib.sha256(data).hexdigest()

def get(start, end):
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, headers={'Range':f'bytes={start}-{end-1}', 'If-Match':ETAG})
            with urllib.request.urlopen(req, context=CTX, timeout=60) as r:
                loc = urlsplit(r.geturl())
                assert loc.scheme == 'https' and loc.hostname == 's3.cl4.du.cesnet.cz' and loc.path == '/cesnet-quicext-25/CESNET-QUICEXT-25-S.h5'
                assert r.status == 206 and r.headers['ETag'] == ETAG
                assert r.headers['Content-Range'] == f'bytes {start}-{end-1}/{SIZE}'
                data = r.read(end - start + 1)
                assert len(data) == end - start
                return data
        except (TimeoutError,OSError):
            if attempt == 3: raise
            time.sleep(1+attempt)

class HeaderReader(io.RawIOBase):
    def __init__(self): self.pos = 0; self.pages = {}
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=0):
        self.pos = offset + [0, self.pos, SIZE][whence]
        return self.pos
    def readinto(self, buffer):
        data = memoryview(buffer); n=0
        while n < len(data) and self.pos < SIZE:
            address=self.pos//PAGE*PAGE
            if address not in self.pages:
                dest=CACHE / f'meta-{address}.bin'
                if not dest.exists(): dest.write_bytes(get(address, min(SIZE,address+PAGE)))
                self.pages[address]=dest.read_bytes()
            part=self.pages[address][self.pos-address:self.pos-address+len(data)-n]
            data[n:n+len(part)]=part; n+=len(part); self.pos+=len(part)
        return n

def run():
    CACHE.mkdir(exist_ok=True,parents=True)
    reader=HeaderReader(); metadata=[]
    with h5py.File(reader, 'r') as h:
        for day in range(1,31):
            key=f'D202504{day:02d}'; ds=h['flows/'+key]
            assert ds.chunks==(10000,) and ds.id.get_create_plist().get_filter(0)[0]==32001
            chunks=[]
            for start in range(0,len(ds),ds.chunks[0]):
                info=ds.id.get_chunk_info_by_coord((start,))
                assert info.filter_mask==0 and info.byte_offset is not None
                chunks.append((start,info.byte_offset,info.size))
            metadata.append(dict(table=key, n=len(ds), chunks=chunks, type_sha=checksum(ds.id.get_type().encode())))
    def fetch_day(item):
        start=item['chunks'][0][1]; end=item['chunks'][-1][1]+item['chunks'][-1][2]
        assert end-start < 65*1024**2 and end-start >= sum(x[2] for x in item['chunks'])
        file=CACHE/(item['table']+'.bin'); temp=file.with_suffix('.tmp')
        if file.exists() and file.stat().st_size == end - start: data=file.read_bytes()
        else:
            data=get(start,end); temp.write_bytes(data); temp.replace(file)
        item.update(offset=start,length=len(data),sha256=checksum(data)); print(item['table'],len(data),flush=True)
    with concurrent.futures.ThreadPoolExecutor(4) as workers:
        list(workers.map(fetch_day,metadata))
    report=dict(url=URL, object_bytes=SIZE, etag=ETAG, tls=True, verified_range_responses=True, days=metadata,
                metadata_pages={str(start):checksum(page) for start,page in reader.pages.items()}, metadata_page_size=PAGE,
                study_plan_sha256=checksum((HERE/'PLAN.md').read_bytes()),script_sha256=checksum(Path(__file__).read_bytes()))
    (HERE/'source.json').write_text(json.dumps(report,indent=2)+'\n')
    print('complete',sum(r['length'] for r in metadata), sum(r['n'] for r in metadata),flush=True)

if __name__=='__main__': run()

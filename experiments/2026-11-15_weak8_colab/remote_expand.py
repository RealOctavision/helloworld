"""Acquire the official full corpus on Colab, then add training-only rows.
Existing evaluation cohorts are untouched. Signed redirect URLs are not logged.
"""
from pathlib import Path
import os,time,json,hashlib,shutil,subprocess,sys,concurrent.futures as cf
import requests
H=Path('/content/weak8');SIZE=68569320426;ETAG='14a4dce5fb0f4e6957f10709805148cc-8175';WIDTH=64*1024**2;PART=8*1024**2
url='https://liberouter.org/datazoo/download?bucket=cesnet-quicext-25&file=CESNET-QUICEXT-25.h5';dest=H/'ORIG.h5';partial=H/'ORIG.partial';journal=H/'ORIG_download_chunks.txt'
assert not (H/'frozen.json').exists(),'Do not add experiments after confirmation is released.'
if not (H/'orig_source.json').exists():
    allocated=partial.stat().st_blocks*512 if partial.exists() else 0
    free=shutil.disk_usage(H).free;print('ORIG_DISK_FREE_GIB',round(free/1024**3,1),flush=True)
    assert free>SIZE-allocated+35*1024**3,'Insufficient disk reserve for source and final evaluations'
    fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,SIZE)
    done={int(v) for v in journal.read_text().splitlines()} if journal.exists() else set();start=time.monotonic()
    def fetch(lo):
        hi=min(SIZE,lo+WIDTH)-1
        for attempt in range(5):
            try:
                with requests.get(url,headers={'Range':f'bytes={lo}-{hi}'},stream=True,timeout=(30,120)) as r:
                    r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{SIZE}'
                    assert r.headers['ETag'].strip('"')==ETAG,'Official object changed; do not mix versions'
                    pos=lo
                    for b in r.iter_content(1024**2):assert os.pwrite(fd,b,pos)==len(b);pos+=len(b)
                    assert pos==hi+1
                return lo
            except Exception:
                if attempt==4:raise RuntimeError('Public source chunk failed at offset '+str(lo)) from None
                time.sleep(2+attempt)
    offsets=list(range(0,SIZE,WIDTH))
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as pool,journal.open('a') as log:
            pending=[pool.submit(fetch,lo) for lo in offsets if lo not in done]
            for f in cf.as_completed(pending):
                lo=f.result();done.add(lo);log.write(str(lo)+'\n');log.flush()
                if len(done)%16==0 or len(done)==len(offsets):print('ORIG_DOWNLOAD',len(done),len(offsets),round(time.monotonic()-start,1),flush=True)
    finally:os.close(fd)
    assert len(done)==len(offsets)
    digest=hashlib.sha256();parts=[]
    with partial.open('rb') as file:
        while b:=file.read(PART):digest.update(b);parts.append(hashlib.md5(b,usedforsecurity=False).digest())
    multipart=hashlib.md5(b''.join(parts),usedforsecurity=False).hexdigest()+'-'+str(len(parts));assert multipart==ETAG,'Full multipart integrity check failed'
    partial.replace(dest);meta=dict(url=url,bytes=SIZE,server_etag=ETAG,computed_multipart_etag=multipart,multipart_part_bytes=PART,sha256=digest.hexdigest(),expected_rows=194296462,source='official CESNET DataZoo ORIG',method='HTTPS source, pinned ETag on every range, whole-object multipart verification; SHA256 recorded locally')
    (H/'orig_source.json').write_text(json.dumps(meta,indent=2)+'\n');print('ORIG_VERIFIED',meta['sha256'],flush=True)
p=subprocess.Popen([sys.executable,'-u','prepare_augmentation.py'],cwd=H,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
for line in p.stdout:print(line,end='',flush=True)
if p.wait():raise RuntimeError('Augmentation preparation failed')
print('ORIG_EXPANSION_READY',flush=True)

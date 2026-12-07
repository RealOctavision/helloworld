"""Verified public S and original source for a newly reserved evaluation."""
from pathlib import Path
import os,time,json,hashlib,shutil,concurrent.futures as cf
import requests
H=Path('/content/revision53');WIDTH=64*1024**2;PART=8*1024**2
while not (H/'XS.h5').exists():time.sleep(10)
for tag,filename,size,etag,sha in [('S','CESNET-QUICEXT-25-S.h5',8836727360,'5b1420613ebd84d05ea880de752ee6b4-1054',None),('ORIG','CESNET-QUICEXT-25.h5',68569320426,'14a4dce5fb0f4e6957f10709805148cc-8175','f35f4a49e398ab68823cf32f713ac79ca6cfc7e257e6049e761886851eda5c21')]:
 dest=H/f'{tag}.h5'
 if dest.exists():continue
 url='https://liberouter.org/datazoo/download?bucket=cesnet-quicext-25&file='+filename
 partial=dest.with_suffix('.partial');journal=H/(tag+'_chunks.txt');allocated=partial.stat().st_blocks*512 if partial.exists() else 0
 assert shutil.disk_usage(H).free>size-allocated+30*1024**3
 fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size);done=set(map(int,journal.read_text().splitlines())) if journal.exists() else set();start=time.monotonic()
 def fetch(lo):
  hi=min(size,lo+WIDTH)-1
  for attempt in range(5):
   try:
    with requests.get(url,headers={'Range':f'bytes={lo}-{hi}','If-Match':'"'+etag+'"'},stream=True,timeout=(30,120)) as r:
     r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{size}' and r.headers['ETag'].strip('"')==etag
     pos=lo
     for b in r.iter_content(1024**2):assert os.pwrite(fd,b,pos)==len(b);pos+=len(b)
     assert pos==hi+1
    return lo
   except Exception:
    if attempt==4:raise RuntimeError('Verified source chunk failed: '+tag+' '+str(lo)) from None
    time.sleep(2+attempt)
 offsets=list(range(0,size,WIDTH))
 try:
  with cf.ThreadPoolExecutor(4) as pool,journal.open('a') as log:
   futures=[pool.submit(fetch,lo) for lo in offsets if lo not in done]
   for future in cf.as_completed(futures):
    lo=future.result();done.add(lo);log.write(str(lo)+'\n');log.flush()
    if len(done)%32==0 or len(done)==len(offsets):print('DOWNLOAD',tag,len(done),len(offsets),round(time.monotonic()-start,1),flush=True)
 finally:os.close(fd)
 assert len(done)==len(offsets);digest=hashlib.sha256();parts=[]
 with partial.open('rb') as f:
  while b:=f.read(PART):digest.update(b);parts.append(hashlib.md5(b,usedforsecurity=False).digest())
 assert hashlib.md5(b''.join(parts),usedforsecurity=False).hexdigest()+'-'+str(len(parts))==etag
 assert sha is None or digest.hexdigest()==sha
 partial.replace(dest);(H/(tag+'_source.json')).write_text(json.dumps(dict(bytes=size,etag=etag,sha256=digest.hexdigest(),source=url),indent=2));print('VERIFIED',tag,digest.hexdigest(),flush=True)
print('EXTENDED_ACQUIRE_COMPLETE',flush=True)

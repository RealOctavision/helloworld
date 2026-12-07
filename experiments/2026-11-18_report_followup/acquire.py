"""Download the previously verified public data directly on the authorized VM."""
import subprocess, sys, os, time, hashlib, concurrent.futures as cf
from pathlib import Path
import requests
ROOT=Path('/content/revision53');ROOT.mkdir(exist_ok=True)
subprocess.run([sys.executable,'-m','pip','-q','install','tables','cesnet-models==0.4.1','xgboost==3.4.1','lightgbm','scikit-learn','matplotlib'],check=True)
sources=[('M',17656579930,'a7489b9e991a61cb310df05de2c4164cd0ed3a8075794a6416c1c51056d249cf'),('XS',3544625537,'6b323c4c53b7c9d0ec9011f895b3c5ba6b35247576e41ef19fe84ab8632810ab')]
for tag,size,expected in sources:
    dest=ROOT/f'{tag}.h5'
    if dest.exists():
        assert hashlib.file_digest(dest.open('rb'),'sha256').hexdigest()==expected
        continue
    url=f'https://liberouter.org/datazoo/download?bucket=cesnet-quicext-25&file=CESNET-QUICEXT-25-{tag}.h5'
    partial=dest.with_suffix('.partial');fd=os.open(partial,os.O_CREAT|os.O_RDWR,0o600);os.ftruncate(fd,size)
    width=64*1024**2;progress=[0];start=time.monotonic()
    def fetch(lo):
        hi=min(size,lo+width)-1
        for attempt in range(5):
            try:
                with requests.get(url,headers={'Range':f'bytes={lo}-{hi}'},timeout=(30,120),stream=True) as r:
                    r.raise_for_status();assert r.status_code==206 and r.headers['Content-Range']==f'bytes {lo}-{hi}/{size}'
                    p=lo
                    for b in r.iter_content(1024**2):
                        assert os.pwrite(fd,b,p)==len(b);p+=len(b)
                    assert p==hi+1
                return hi-lo+1
            except Exception:
                if attempt==4:raise
                time.sleep(2+attempt)
    try:
        with cf.ThreadPoolExecutor(max_workers=4) as pool:
            for n in pool.map(fetch,range(0,size,width)):
                progress[0]+=n
                if progress[0]%(512*1024**2)==0 or progress[0]==size:
                    print('DOWNLOAD',tag,round(progress[0]/size,3),round(time.monotonic()-start,1),flush=True)
    finally:os.close(fd)
    assert hashlib.file_digest(partial.open('rb'),'sha256').hexdigest()==expected
    partial.replace(dest);print('VERIFIED',tag,size,expected,flush=True)
print('ACQUIRE_COMPLETE',flush=True)

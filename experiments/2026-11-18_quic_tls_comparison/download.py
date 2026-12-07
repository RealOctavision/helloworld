"""Fetch public CESNET files. Range checks prevent treating an error page as data."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os, time
from urllib import request, parse, error

OUT = Path(__file__).resolve().parent / "public_data"
OUT.mkdir(exist_ok=True)

def fetch(bucket, name):
    url = "https://liberouter.org/datazoo/download"
    params = {"bucket": bucket, "file": name}
    def ranged(a, b):
        for attempt in range(5):
            try:
                req = request.Request(url + "?" + parse.urlencode(params), headers={"Range": f"bytes={a}-{b}"})
                with request.urlopen(req, timeout=120) as resp:
                    cr = resp.headers["Content-Range"]
                    assert resp.status == 206 and cr.startswith(f"bytes {a}-{b}/")
                    data = resp.read()
                    assert len(data) == b-a+1
                    return data, cr
            except (OSError, AssertionError):
                if attempt == 4: raise
                time.sleep(2**attempt)
    size = int(ranged(0,0)[1].split("/")[-1])
    dst = OUT / name
    if dst.is_file() and dst.stat().st_size == size: return
    part = dst.with_suffix(".partial")
    with part.open("wb") as f:
        f.truncate(size)
        def chunk(start):
            end = min(start+8*1024**2,size)-1
            data = ranged(start,end)[0]
            assert os.pwrite(f.fileno(),data,start) == len(data)
        with ThreadPoolExecutor(12) as pool:
            for i,_ in enumerate(pool.map(chunk,range(0,size,8*1024**2)),1):
                if i%40==0: print(name,i*8,"MiB",flush=True)
    part.replace(dst)
    print(name,size,flush=True)

if __name__ == "__main__":
    for name in ["mmv2_CESNET_QUIC22_Week44.pth","mmv1_CESNET_TLS22_Week40.pth"]:
        fetch("cesnet-models",name)
    fetch("cesnet-tls-year22","CESNET-TLS-Year22-XS.h5")

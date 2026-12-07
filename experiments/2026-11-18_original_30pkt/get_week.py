"""Fetch only the seven W46 CSV files from the original Zenodo ZIP; verify member CRCs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import struct
import sys
import time
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parent/"2026-10-01_autoloop"
sys.path.insert(0,str(ARCHIVE))
from download_quic22_week47 import unpack

def fetch(entry):
    out=HERE/"raw"/Path(entry["name"]).name
    receipt_path=out.with_suffix(".receipt.json")
    if receipt_path.exists() and out.exists():
        with out.open("rb") as f:
            assert hashlib.file_digest(f,"sha256").hexdigest()==json.loads(receipt_path.read_text())["sha256"]
        return
    record=json.loads((ARCHIVE/"current_runtime_results/cross_period_quic22/zenodo_record.json").read_text())
    meta=next(a for a in record["files"] if a["key"]=="cesnet-quic22.zip")
    assert meta["checksum"]=="md5:2d52ad44ddb22645a3464634fc54bb9c"
    def contents(first, last):
        for attempt in range(4):
            try:
                req=Request(meta["links"]["self"],headers={"Range":f"bytes={first}-{last}","User-Agent":"QUIC-capstone-research/1.0"})
                with urlopen(req,timeout=60) as r:
                    assert r.status==206 and r.headers["Content-Range"]==f"bytes {first}-{last}/{meta['size']}"
                    buf=r.read(last-first+2)
                    assert len(buf)==last-first+1
                    return buf
            except (OSError,ValueError,AssertionError):
                if attempt==3: raise
                time.sleep(2**attempt)
    first=entry["offset"]
    head=contents(first,first+4095)
    sig,ver,flags,method,_,_,_,_,_,n,e=struct.unpack("<4s5H3I2H",head[:30])
    assert sig==b"PK\x03\x04" and method==8 and not flags&1 and head[30:30+n].decode()==entry["name"]
    start=first+30+n+e
    block=32*1024**2
    last=start+entry["compressed"]-1
    receipt=unpack((contents(a,min(last,a+block-1)) for a in range(start,last+1,block)),entry,out)
    receipt_path.write_text(json.dumps(receipt,indent=2))
    print(out.name,"verified",flush=True)

if __name__=="__main__":
    (HERE/"raw").mkdir(exist_ok=True)
    entries=json.loads((ARCHIVE/"current_runtime_results/cross_period_quic22/archive_members.json").read_text())
    week=[e for e in entries if "/W-2022-46/" in e["name"] and e["name"].endswith(".csv.gz")]
    assert len(week)==7
    with ThreadPoolExecutor(7) as executor:
        list(executor.map(fetch,week))

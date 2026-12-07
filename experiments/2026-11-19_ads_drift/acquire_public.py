"""Resume verified byte ranges from the dataset publisher, without logging signed URLs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile
import time
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = json.loads((ROOT.parent / '2026-11-18_report_followup/remote/ORIG_source.json').read_text())
DEST = ROOT / 'cache/raw'
CHUNK = 32 << 20
SIZE = SOURCE['bytes']

def acquire(raw, index):
    first = index * CHUNK
    last = min(SIZE, first + CHUNK) - 1
    mark = DEST / f'{index:04d}.ok'
    if mark.exists():
        return
    with tempfile.TemporaryDirectory(dir=DEST) as temp:
        body = Path(temp) / 'bytes'
        header = Path(temp) / 'response'
        for attempt in range(6):
            result = subprocess.run(['curl', '-fsSL', '--connect-timeout', '20', '--max-time', '180',
                '--range', f'{first}-{last}', '-D', str(header), '-o', str(body), SOURCE['source']],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if result.returncode == 0 and body.stat().st_size == last-first+1:
                fields = header.read_text().lower().splitlines()
                if (f'content-range: bytes {first}-{last}/{SIZE}' in fields and
                        'etag: "'+SOURCE['etag']+'"' in fields):
                    offset = first
                    with body.open('rb') as src:
                        while block := src.read(1<<20):
                            assert os.pwrite(raw, block, offset) == len(block)
                            offset += len(block)
                    mark.touch()
                    return
            time.sleep(2+attempt)
    raise IOError(f'Could not verify public file range {index}')

def main():
    DEST.mkdir(exist_ok=True,parents=True)
    target=DEST/'ORIG.h5'
    if target.exists():
        return
    partial=DEST/'ORIG.partial'
    fd=os.open(partial,os.O_RDWR|os.O_CREAT,0o600)
    chunks=(SIZE+CHUNK-1)//CHUNK
    try:
        os.ftruncate(fd,SIZE)
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs=[pool.submit(acquire,fd,i) for i in range(chunks)]
            for n,result in enumerate(as_completed(jobs),1):
                result.result()
                if n%32==0:print('verified chunks',n,'of',chunks,flush=True)
    finally:
        os.close(fd)
    digest=hashlib.sha256()
    with partial.open('rb') as src:
        while block:=src.read(8<<20):digest.update(block)
    assert digest.hexdigest()==SOURCE['sha256']
    partial.replace(target)
    print('verified complete source',SIZE,flush=True)

def finish_later_ranges():
    # The initial connection pool can be slow over the intercontinental link.
    # Read from the opposite end without changing the verified byte range format.
    fd=os.open(DEST/'ORIG.partial',os.O_RDWR)
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            for _ in pool.map(lambda i:acquire(fd,i),reversed(range((SIZE+CHUNK-1)//CHUNK))):pass
    finally:
        os.close(fd)

if __name__=='__main__':
    if '--tail' in sys.argv:finish_later_ranges()
    else:main()

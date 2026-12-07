"""Resume an ETag-pinned range download of the original CESNET data."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib, json, os, shutil, time, threading
import requests

ROOT = Path(__file__).resolve().parent
metadata = ROOT/"ORIG_source.json"
if not metadata.exists():metadata = ROOT.parent / "2026-11-18_report_followup/remote/ORIG_source.json"
SOURCE = json.loads(metadata.read_text())
SIZE = SOURCE["bytes"]
CHUNK = 16 * 1024 ** 2
DEST = ROOT / "ORIG.h5"

def main():
    if DEST.exists():
        return
    partial = ROOT / "ORIG.partial"
    journal = ROOT / "source_chunks.txt"
    done = set(map(int, journal.read_text().split())) if journal.exists() and partial.exists() else set()
    assert shutil.disk_usage(ROOT).free > SIZE - len(done) * CHUNK + 15 * 1024 ** 3
    fd = os.open(partial, os.O_RDWR | os.O_CREAT, 0o600)
    os.ftruncate(fd, SIZE)
    direct = {}
    lock = threading.Lock()
    def url():
        with lock:
            if time.monotonic()-direct.get("at",-1e12)>240:
                with requests.get(SOURCE["source"],headers={"Range":"bytes=0-31"},stream=True,timeout=(20,60)) as response:
                    response.raise_for_status()
                    assert response.status_code==206 and response.headers["ETag"].strip('"')==SOURCE["etag"]
                    direct.update(at=time.monotonic(),url=response.url)
            return direct["url"]
    def fetch(span):
        lo=span[0];hi=min(span[-1]+CHUNK,SIZE)-1
        for attempt in range(7):
            try:
                headers = {"Range": f"bytes={lo}-{hi}", "If-Match": '"' + SOURCE["etag"] + '"'}
                with requests.get(url(), headers=headers, stream=True, timeout=(20, 90)) as r:
                    r.raise_for_status()
                    assert r.status_code == 206 and r.headers["Content-Range"] == f"bytes {lo}-{hi}/{SIZE}"
                    assert r.headers["ETag"].strip('"') == SOURCE["etag"]
                    pos = lo
                    for b in r.iter_content(1024 ** 2):
                        assert os.pwrite(fd, b, pos) == len(b)
                        pos += len(b)
                    assert pos == hi + 1
                return span
            except (requests.RequestException, AssertionError):
                if attempt == 6:
                    raise RuntimeError("Could not fetch range beginning "+str(lo)) from None
                with lock:direct["at"]=-1e12
                time.sleep(attempt + 1)
    start = time.monotonic()
    offsets = range(0, SIZE, CHUNK)
    try:
        spans=[]
        for lo in offsets:
            if lo in done:continue
            if not spans or len(spans[-1])==8 or spans[-1][-1]+CHUNK!=lo:spans.append([])
            spans[-1].append(lo)
        with ThreadPoolExecutor(12) as pool, journal.open("a") as log:
            tasks = [pool.submit(fetch, span) for span in spans]
            for future in as_completed(tasks):
                span=future.result()
                done.update(span)
                for lo in span:print(lo,file=log)
                log.flush()
                if len(done)//100!=(len(done)-len(span))//100:
                    print("parts", len(done), len(offsets), round(time.monotonic()-start), flush=True)
    finally:
        os.close(fd)
    with partial.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == SOURCE["sha256"]
    partial.replace(DEST)
    print("verified", SIZE, flush=True)

if __name__ == "__main__":
    main()

"""Fetch publicly licensed, preregistered archives only. No extraction/network execution."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
from plan_source import HERE, WORK, SETS, sha

def fetch(item):
    uid = item['uid']
    path = WORK/(uid+'.rar')
    if path.exists() and path.stat().st_size == item['bytes'] and sha(path) == item['sha256']:
        print('verified cached', uid, flush=True)
        return
    ds = item['dataset']
    assert ds in SETS[item['site']] and item['bytes'] <= 100_000_000
    url = f'https://data.mendeley.com/public-files/datasets/{ds}/files/{uid}/file_downloaded'
    assert url == item['url']
    req = Request(url, headers={'User-Agent':'capstone-ppi-public-eval/1','Accept-Encoding':'identity'})
    tmp = path.with_suffix('.partial')
    with urlopen(req, timeout=60) as r, tmp.open('wb') as f:
        assert r.status == 200 and urlsplit(r.url).scheme == 'https'
        size, h = 0, hashlib.sha256()
        while block := r.read(1024*1024):
            size += len(block)
            if size > item['bytes']:
                raise ValueError('Archive exceeded published length')
            h.update(block)
            f.write(block)
    if size != item['bytes'] or h.hexdigest() != item['sha256']:
        raise ValueError(f'Archive size/digest mismatch: {uid}')
    os.replace(tmp,path)
    print('verified',item['site'],uid,size,flush=True)

if __name__=='__main__':
    lock = json.loads((HERE/'source_lock.json').read_text())
    assert sha(HERE/'PROTOCOL.md') == lock['protocol']
    assert len(lock['sources']) == 18 and sum(v['bytes'] for v in lock['sources'])==932_798_686
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch,lock['sources']))

"""Download public-example score arrays, decisions and aggregate metrics from Colab."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip
import hashlib
import json
import os
import re
import tempfile
import time
import zipfile
from colab_cli.auth import AuthProvider
from colab_cli.common import state
from colab_cli.contents import ContentsClient

ROOT=Path(__file__).resolve().parent
STAGE=Path('/private/tmp/capstone_merged51_outputs')
STAGE.mkdir(exist_ok=True)
state.auth_provider=AuthProvider.OAUTH2
session=state.get_session('capstone-merged51-1122')
def fetch(name,path,attempts=4):
    for attempt in range(attempts):
        try:
            ContentsClient(session).download('/content/'+name,str(path))
            return True
        except FileNotFoundError:
            return False
        except Exception as e:
            if attempt+1==attempts:raise RuntimeError(name+': '+type(e).__name__) from None
            time.sleep(2**attempt)

def collect_part(part):
    prefix='m51_scores_'+part
    meta=STAGE/(prefix+'.json')
    if not fetch(meta.name,meta):return False
    info=json.loads(meta.read_text())
    lengths={'calibration':992158,'selection':3990508,'test':2371448,'spare':338001,'blind':556687}
    assert info['shape']==[lengths[part],51]
    def piece(item):
        name,digest=item
        assert re.fullmatch(prefix+r'_\d{3}\.gz',name)
        path=STAGE/name
        for tries in range(3):
            if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:return path
            fetch(name,path)
        raise ValueError('Invalid score chunk: '+name)
    folder=ROOT/'tree_cache';folder.mkdir(exist_ok=True)
    path=folder/(part+'.npy')
    if not path.exists() or hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=info['sha256']:
        tmp=folder/(part+'.received')
        with ThreadPoolExecutor(5) as pool,tmp.open('wb') as stream:
            for f in pool.map(piece,info['pieces']):
                stream.write(gzip.decompress(f.read_bytes()))
        assert hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()==info['sha256']
        tmp.replace(path)
    return True

def collect_seed(seed):
    name='m51_evaluated_'+seed+'.zip'
    path=STAGE/name
    if not fetch(name,path):return False
    allowed={'base.json','joint.json','training.json','reference_fit.json','test.json','blind.json','test_pred.npy','blind_pred.npy'}
    dst=ROOT/seed
    dst.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist())==allowed and z.testzip() is None
        for n in sorted(allowed):
            content=z.read(n)
            if n.endswith('.json'): assert json.loads(content)
            if n.endswith('_pred.npy'): assert content.startswith(b'\x93NUMPY')
            t=dst/(n+'.receiving'); t.write_bytes(content);t.replace(dst/n)
    (dst/'remote_receipt.json').write_text(json.dumps(dict(archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        files=sorted(allowed),weights_transferred=False)))
    return True

def main():
    jobs=['calibration','selection','spare','test','blind']
    pending=['816','817']
    while jobs or pending:
        for part in jobs.copy():
            if collect_part(part):
                jobs.remove(part);print('Verified public per-flow scores',part,flush=True)
        if not jobs:
            (ROOT/'tree_cache/received.json').write_text('{"source":"51-class shared Colab tree","columns":51}\n')
        for seed in pending.copy():
            if collect_seed(seed):
                pending.remove(seed);print('Verified predictions and metrics',seed,flush=True)
        if jobs or pending:time.sleep(25)
if __name__=='__main__':main()

"""Read only prespecified anonymous public PCAP members, with pacing and resumable receipts."""
import hashlib,json,struct,sys,time,zlib
from pathlib import Path,PurePosixPath
from urllib.error import HTTPError,URLError
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
A=ROOT/'experiments/2026-11-06_mixed20_paired_final/review/external_new_source/archive_extension'
sys.path.insert(0,str(A))
from index import read_range
WORK=Path('/private/tmp/capstone-vis-pages-v1')
S=json.loads((HERE/'source_lock.json').read_text())
ARCH={r['name']:r for r in json.loads((A/'indices.json').read_text()) if 'index_sha256' in r}
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
last=0.
def paced(url,start,size):
    global last
    time.sleep(max(0.,1.35-(time.monotonic()-last)))
    last=time.monotonic()
    return read_range(url,f'{start}-{start+size-1}',size)
def fetch(r,dest):
    off=r['offset']
    archive=ARCH[r['archive']]
    name=PurePosixPath(r['path'])
    assert str(name)==r['path'] and name.suffix.lower() in ('.pcap','.pcapng') and '..' not in name.parts
    compressed=r['compressed']
    assert 0<compressed<=4_000_000 and 0<r['raw_size']<=25_000_000
    encoded=str(name).encode()
    h,total=paced(archive['url'],off,30+len(encoded))
    assert total==archive['bytes'] and h[:4]==b'PK\x03\x04' and h[30:]==encoded
    n,e=struct.unpack_from('<HH',h,26)
    assert n==len(encoded) and struct.unpack_from('<H',h,8)[0]==r['compression']
    start=off+30+n+e
    chunks=[]
    for j in range(0,compressed,524288):
        piece,total2=paced(archive['url'],start+j,min(524288,compressed-j))
        assert total2==total
        chunks.append(piece)
    data=b''.join(chunks)
    if r['compression']==8:
        codec=zlib.decompressobj(-15)
        data=codec.decompress(data,r['raw_size']+1)
        assert codec.eof and not codec.unused_data and not codec.unconsumed_tail
    assert len(data)==r['raw_size'] and f'{zlib.crc32(data):08x}'==r['crc32']
    tmp=dest.with_suffix('.partial')
    tmp.write_bytes(data)
    tmp.replace(dest)
    return hashlib.sha256(data).hexdigest()
def run():
    assert digest(A/'indices.json')==S['indices'] and digest(HERE/'PLAN.md')==S['protocol']
    assert len(S['sources'])<=450 and sum(item['compressed'] for item in S['sources'])<=220_000_000
    WORK.mkdir(exist_ok=True)
    for rnd in range(3):
        failures=0
        for i,r in enumerate(S['sources']):
            path=WORK/f'{i:04}.pcap'
            receipt=WORK/f'{i:04}.json'
            rec=json.loads(receipt.read_text()) if receipt.exists() else {'attempts':[],'freeze':digest(HERE/'source_lock.json')}
            assert rec['freeze']==digest(HERE/'source_lock.json')
            if 'sha256' in rec:
                assert path.stat().st_size==r['raw_size'] and digest(path)==rec['sha256']
                continue
            if len(rec['attempts'])>=rnd+1:
                failures+=1
                continue
            try:
                rec['sha256']=fetch(r,path)
                rec['attempts'].append('verified')
            except (ValueError,AssertionError,HTTPError,URLError,TimeoutError,OSError,zlib.error,struct.error) as exc:
                rec['attempts'].append(type(exc).__name__+': '+str(exc)[:120])
                failures+=1
                if isinstance(exc,HTTPError) and exc.code==429:
                    time.sleep(max(60,int(exc.headers.get('Retry-After',60))))
            t=receipt.with_suffix('.tmp')
            t.write_text(json.dumps(rec)+'\n')
            t.replace(receipt)
            if i%25==0:print('pass',rnd+1,'idx',i,'failures',failures,flush=True)
        if not failures:break
        if rnd<2:time.sleep(65)
    print('delivery',len(list(WORK.glob('*.pcap'))),'of',len(S['sources']),flush=True)
if __name__=='__main__':run()

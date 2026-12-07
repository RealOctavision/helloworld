"""Bounded reads of public Zenodo ZIP members. Only aggregate metadata leaves the temporary work directory."""
import hashlib,io,json,re,ssl,struct,time,zipfile,zlib
from collections import Counter,defaultdict
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
HERE=Path(__file__).resolve().parent
WORK=Path('/private/tmp/capstone-napoli-appact-v1')
URL='https://zenodo.org/records/23158977/files/MIRAGE-AppAct-2024.zip'
TOTAL=6973763076
SSL=ssl.create_default_context(cafile='/etc/ssl/cert.pem')
def digest(b):return hashlib.sha256(b).hexdigest()
def write(p,d):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def get(start,end):
    assert 0<=start<=end<TOTAL and end-start<=12_100_000
    req=Request(URL+f'?download=1&range={start}-{end}',headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
    for attempt in range(3):
        try:
            with urlopen(req,timeout=45,context=SSL) as res:
                assert res.status==206 and res.headers['Content-Range']==f'bytes {start}-{end}/{TOTAL}'
                b=res.read(end-start+2)
                assert len(b)==end-start+1
                return b
        except HTTPError as e:
            if attempt==2 or e.code not in (429,500,502,503,504):raise
            time.sleep(max(5,min(90,int(e.headers.get('Retry-After',20)))))
def inventory():
    WORK.mkdir(exist_ok=True)
    tail=Path('/private/tmp/capstone-mirage-appact-zip-tail.bin').read_bytes()
    off=tail.rfind(b'PK\x06\x06');info=struct.unpack_from('<4sQ2H2I4Q',tail,off)
    disk,central,n,n_total,size,start=info[-6:]
    assert disk==central==0 and n==n_total and n<65535 and size<2_000_000
    end=struct.pack('<4s4H2IH',b'PK\x05\x06',0,0,n,n,size,0,0)
    cd=get(start,start+size-1)
    with zipfile.ZipFile(io.BytesIO(cd+end)) as z:
        files=z.infolist()
        assert len(files)==n
        buckets=defaultdict(list)
        for file in files:
            fields=file.filename.split('/')
            if len(fields)!=3 or not fields[-1].endswith('.json') or file.flag_bits&1 or file.compress_type!=8:continue
            if not (0<file.file_size<=150_000_000 and 0<file.compress_size<=12_000_000):continue
            buckets[fields[1]].append(dict(key=digest(('capstone-napoli-20261107|'+file.filename).encode()),
                     app=fields[1],file=file.filename,raw=file.file_size,size=file.compress_size,
                     offset=file.header_offset,crc=file.CRC))
    for v in buckets.values():v.sort(key=lambda r:r['key'])
    main=['Meet']
    assert main[0] in buckets
    selected=[];nmeet=0
    for row in buckets[main[0]]:
        if row['size']+nmeet>150_000_000:continue
        selected.append(row);nmeet+=row['size']
        if len(selected)>=100:break
    m=len(selected);other=0;count=0
    for i in range(8):
        for app,rows in sorted(buckets.items()):
            if app in main or len(rows)<=i or count>=100:continue
            row=rows[i]
            if row['size']+other>100_000_000:continue
            selected.append(row);other+=row['size'];count+=1
    write(WORK/'private_members.json',selected)
    rec=dict(url=URL,source_record='10.5281/zenodo.23158977',total=TOTAL,central_entries=n,
             source_central_sha=digest(cd),eligible={k:len(v) for k,v in buckets.items()},
             bounds=dict(meet_sessions=m,other_sessions=count,meet_bytes=nmeet,other_bytes=other),
             pilot=[0,m],protocol=digest((HERE/'PLAN.md').read_bytes()),
             files=[{k:v for k,v in r.items() if k!='file'} for r in selected])
    f=HERE/'source_lock.json'
    if f.exists():assert json.loads(f.read_text())==rec
    else:write(f,rec)
    print('selection',rec['bounds'],flush=True)
def fetch(i):
    rec=json.loads((HERE/'source_lock.json').read_text())
    row=json.loads((WORK/'private_members.json').read_text())[i]
    assert {k:v for k,v in row.items() if k!='file'}==rec['files'][i]
    name=row['file'].encode()
    dest=WORK/f'{i:04}.json'
    if dest.exists():
        b=dest.read_bytes()
    else:
        start=row['offset']
        header=get(start,start+29+len(name))
        nn,ex=struct.unpack_from('<HH',header,26)
        assert nn==len(name) and header[30:]==name and header[:4]==b'PK\x03\x04'
        assert struct.unpack_from('<H',header,8)[0]==8
        start+=30+nn+ex
        raw=get(start,start+row['size']-1)
        dec=zlib.decompressobj(-15);b=dec.decompress(raw,row['raw']+1)
        assert dec.eof and not dec.unused_data and not dec.unconsumed_tail
        assert len(b)==row['raw'] and zlib.crc32(b)==row['crc']
        dest.write_bytes(b)
        time.sleep(1.)
    assert len(b)==row['raw'] and zlib.crc32(b)==row['crc']
    return digest(b)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='index':inventory()
    else:
        rec=json.loads((HERE/'source_lock.json').read_text())
        for i in (rec['pilot'] if sys.argv[1]=='pilot' else range(len(rec['files']))):
            print('verified',i,fetch(i)[:12],flush=True)

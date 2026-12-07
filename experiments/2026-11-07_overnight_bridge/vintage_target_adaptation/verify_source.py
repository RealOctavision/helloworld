"""Check the two authorized public ZIP ranges, decompressing only to the original .csv.gz."""
from vintage_utils import *
import struct,zlib
from datetime import datetime,timezone

def seal():
    check()
    cp=load(W/'confidence_only/lock.json')['files']
    paths=[VINTAGE/'archive_members.json',VINTAGE/'archive_tail.bin',VINTAGE/'zenodo_record.json',
        VINTAGE/'servicemap.csv',SOURCE,MIX/'classes.json',W/'exposure_sources.csv',
        OLD/'evaluation/secondary_index/index_manifest.json',C/'PROTOCOL.md',C/'score_spec.md']
    paths += [ckpt(r,s) for s in [301,302] for r in ['champion','expanded_KD']]
    ff={str(p.relative_to(ROOT)):sha(p) for p in paths}
    for k,v in ff.items():
        if k in cp:assert cp[k]==v
    d={'files':ff,'protocol':sha(C/'PROTOCOL.md'),'score_spec':SPEC,'utc':datetime.now(timezone.utc).isoformat()}
    lock=C/'lock.json'
    if lock.exists():assert load(lock)['files']==ff
    else:dump(lock,d)
    print('Date / fit / evaluation protocols locked',len(ff),flush=True)

def unpack(split):
    week,day,n,salt=DAT[split]
    m=next(a for a in load(VINTAGE/'archive_members.json') if f'flows-{day}.csv.gz' in a['name'])
    orig=next(a for a in load(VINTAGE/'zenodo_record.json')['files'] if a['key']=='cesnet-quic22.zip')
    assert orig['size']==20952008298 and orig['checksum']=='md5:2d52ad44ddb22645a3464634fc54bb9c'
    url=orig['links']['self'];fp=C/(week+'.range');gz=C/f'flows-{day}.csv.gz'
    headers=(C/(week+'_http.txt')).read_text().lower()
    dec=zlib.decompressobj(-15);crc=packed=expanded=0
    with fp.open('rb') as f,gz.with_suffix('.building').open('wb') as g:
        sig,v,flags,method,mt,md,crc0,cp,ex,nl,el=struct.unpack('<4s5H3I2H',f.read(30))
        assert sig==b'PK\x03\x04' and flags==0 and method==m['method']==8
        assert cp==m['compressed'] and ex==m['size'] and f'{crc0:08x}'==m['crc32']
        assert f.read(nl).decode()==m['name']
        f.read(el)
        assert fp.stat().st_size==f.tell()+cp
        first=m['offset'];last=first+fp.stat().st_size-1
        assert f'content-range: bytes {first}-{last}/{orig["size"]}' in headers
        for chunk in iter(lambda:f.read(2**20),b''):
            out=dec.decompress(chunk);g.write(out);crc=zlib.crc32(out,crc);packed+=len(chunk);expanded+=len(out)
        out=dec.flush();g.write(out);crc=zlib.crc32(out,crc);expanded+=len(out)
    assert dec.eof and not dec.unused_data and not dec.unconsumed_tail
    assert packed==cp and expanded==ex and f'{crc:08x}'==m['crc32']
    gz.with_suffix('.building').replace(gz)
    dump(C/(week+'_source.json'),{'record':10728760,'url':url,'csv_gz':gz.name,'range':[first,last],
        'http_body_bytes':fp.stat().st_size,'range_sha256':sha(fp),'member':m,'gzip_sha256':sha(gz),
        'whole_zip_md5_record_only':orig['checksum'],'prior_seal':sha(C/'lock.json'),'utc':datetime.now(timezone.utc).isoformat()})
    print('Authenticated member',week,expanded,m['crc32'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='seal':seal()
    else:unpack(sys.argv[1])

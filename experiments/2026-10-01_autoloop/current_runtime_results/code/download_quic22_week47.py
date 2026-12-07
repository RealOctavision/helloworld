"""Fetch only seven Week47 ZIP members; verify their original CRC and sizes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time
import zlib


def unpack(chunks, entry, path):
    decoder=zlib.decompressobj(-15);crc=0;size=0;packed=0;sha=hashlib.sha256();started=time.monotonic()
    partial=path.with_suffix(path.suffix+'.partial')
    with partial.open('wb') as handle:
        for chunk in chunks:
            packed+=len(chunk);body=decoder.decompress(chunk)
            handle.write(body);size+=len(body);crc=zlib.crc32(body,crc);sha.update(body)
            if time.monotonic()-started>25:
                print('QUIC22_DOWNLOAD_PROGRESS',path.name,packed,entry['compressed'],flush=True);started=time.monotonic()
        body=decoder.flush();handle.write(body);size+=len(body);crc=zlib.crc32(body,crc);sha.update(body)
    assert decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail
    assert packed==entry['compressed'] and size==entry['size'] and f'{crc:08x}'==entry['crc32']
    partial.replace(path)
    return dict(path=path.name,bytes=size,sha256=sha.hexdigest(),zip_crc32=entry['crc32'],member=entry['name'])


def main(root):
    import requests
    out=root/'cross_period_quic22';raw=out/'raw';raw.mkdir(exist_ok=True)
    record=json.loads((out/'zenodo_record.json').read_text())
    archive=next(x for x in record['files'] if x['key']=='cesnet-quic22.zip')
    assert record['id']==10728760 and archive['checksum']=='md5:2d52ad44ddb22645a3464634fc54bb9c'
    entries=json.loads((out/'archive_members.json').read_text())
    selected=sorted([x for x in entries if '/W-2022-47/' in x['name'] and x['name'].endswith('.csv.gz')],key=lambda x:Path(x['name']).name)
    assert [Path(x['name']).name for x in selected]==[f'flows-202211{d}.csv.gz' for d in range(21,28)]
    receipts=[]
    for entry in selected:
        path=raw/Path(entry['name']).name;receipt_path=path.with_suffix('.receipt.json')
        if path.exists() and receipt_path.exists():
            receipt=json.loads(receipt_path.read_text())
            with path.open('rb') as handle:actual=hashlib.file_digest(handle,'sha256').hexdigest()
            assert actual==receipt['sha256'] and path.stat().st_size==entry['size']
            receipts.append(receipt);continue
        start=entry['offset'];end=start+4095
        with requests.get(archive['links']['self'],headers={'Range':f'bytes={start}-{end}'},timeout=(10,45)) as response:
            assert response.status_code==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{archive["size"]}'
            header=response.content;assert len(header)==4096
        sig,version,flags,method,mtime,mdate,crc,compressed,size,nlen,elen=struct.unpack('<4s5H3I2H',header[:30])
        assert sig==b'PK\x03\x04' and method==entry['method']==8 and not flags&1
        assert header[30:30+nlen].decode()==entry['name']
        start+=30+nlen+elen;end=start+entry['compressed']-1
        print('QUIC22_DOWNLOAD_START',path.name,entry['compressed'],flush=True)
        with requests.get(archive['links']['self'],headers={'Range':f'bytes={start}-{end}'},timeout=(10,60),stream=True) as response:
            assert response.status_code==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{archive["size"]}'
            receipt=unpack(response.iter_content(2*1024*1024),entry,path)
        receipt_path.write_text(json.dumps(receipt,indent=2));receipts.append(receipt)
        print('QUIC22_DOWNLOAD_COMPLETE',json.dumps(receipt),flush=True)
    (out/'download_receipts.json').write_text(json.dumps(dict(status='stage_complete',files=receipts,
        integrity='Official HTTPS record; exact member byte ranges; ZIP member CRC32 and sizes verified; local SHA256 recorded. Whole-archive MD5 not checked because other weeks were not downloaded.'),indent=2))
    print('QUIC22_WEEK47_DOWNLOAD_COMPLETE',len(receipts),flush=True)


def self_check():
    payload=b'known public fixture\n'*1000;encoder=zlib.compressobj(wbits=-15);packed=encoder.compress(payload)+encoder.flush()
    entry=dict(compressed=len(packed),size=len(payload),crc32=f'{zlib.crc32(payload):08x}',name='fixture')
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/'fixture.gz';receipt=unpack([packed[:5],packed[5:]],entry,path)
        assert path.read_bytes()==payload and receipt['sha256']==hashlib.sha256(payload).hexdigest()
        try:unpack([packed],dict(entry,crc32='00000000'),Path(directory)/'bad.gz')
        except AssertionError:pass
        else:raise AssertionError('Bad member checksum accepted')
    print('PASS: split DEFLATE stream, exact sizes, checksum failure prevents publication')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path);parser.add_argument('--self-check',action='store_true');args=parser.parse_args()
    if args.self_check:self_check()
    elif args.root:main(args.root)
    else:parser.error('--root required')

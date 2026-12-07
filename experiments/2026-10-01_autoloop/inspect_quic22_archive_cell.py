from pathlib import Path
import io,json,zipfile,requests,hashlib
root=Path('/content/quic_autoloop_20261001');out=root/'cross_period_quic22'
record=json.loads((out/'zenodo_record.json').read_text())
archive=next(x for x in record['files'] if x['key']=='cesnet-quic22.zip')
assert archive['checksum']=='md5:2d52ad44ddb22645a3464634fc54bb9c'
class ArchiveRange(io.RawIOBase):
    def __init__(self):
        self.position=0;self.size=archive['size'];self.tail=(out/'archive_tail.bin').read_bytes();self.requests=0
    def readable(self):return True
    def seekable(self):return True
    def tell(self):return self.position
    def seek(self,offset,whence=0):
        position=offset if whence==0 else self.position+offset if whence==1 else self.size+offset
        if position<0:raise ValueError('Negative offset')
        self.position=position;return position
    def read(self,n=-1):
        start=self.position;n=min(self.size-start,n if n>=0 else self.size-start)
        if n<=0:return b''
        if n>64*1024*1024:raise ValueError('Unexpected large range')
        end=start+n-1
        if start>=self.size-len(self.tail):body=self.tail[start-(self.size-len(self.tail)):end-(self.size-len(self.tail))+1]
        else:
            with requests.get(archive['links']['self'],headers={'Range':f'bytes={start}-{end}'},timeout=(10,45)) as response:
                assert response.status_code==206 and response.headers.get('Content-Range')==f'bytes {start}-{end}/{self.size}',response.headers
                body=response.content;assert len(body)==n
                self.requests+=1
        self.position+=len(body);return body
reader=ArchiveRange()
with zipfile.ZipFile(reader) as z:
    entries=[dict(name=x.filename,size=x.file_size,compressed=x.compress_size,method=x.compress_type,crc32=f'{x.CRC:08x}',offset=x.header_offset) for x in z.infolist()]
    (out/'archive_members.json').write_text(json.dumps(entries,indent=2))
service=next(x for x in record['files'] if x['key']=='servicemap.csv')
with requests.get(service['links']['self'],timeout=(10,25)) as response:
    response.raise_for_status();body=response.content
    assert len(body)==service['size'] and hashlib.md5(body).hexdigest()==service['checksum'].split(':')[1]
    (out/'servicemap.csv').write_bytes(body)
print('QUIC22_ARCHIVE_MEMBERS_BEGIN')
print(json.dumps(dict(entries=entries,range_requests=reader.requests,servicemap_header=body.decode().splitlines()[:3])))
print('QUIC22_ARCHIVE_MEMBERS_END')

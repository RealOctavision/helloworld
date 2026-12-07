"""Read selected public ZIP members with verified HTTP ranges and ZIP CRCs."""
import argparse,hashlib,io,json,re,subprocess,zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
class RemoteZipFile(io.RawIOBase):
    def __init__(self,url,size,cache):
        self.url=url;self.size=size;self.pos=0;self.cache=Path(cache);self.cache.mkdir(parents=True,exist_ok=True)
    def seekable(self):return True
    def readable(self):return True
    def tell(self):return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset+(self.pos if whence==1 else self.size if whence==2 else 0)
        if self.pos<0:raise ValueError('negative seek')
        return self.pos
    def read(self,n=-1):
        n=min(self.size-self.pos,n if n>=0 else self.size-self.pos)
        if n<=0:return b''
        block=262144
        start=self.pos//block*block if n<block else self.pos
        end=min(self.size,max(start+block,self.pos+n)) if n<block else self.pos+n
        stem=f'{start}-{end}';p=self.cache/(stem+'.bin')
        if not p.exists():
            head=self.cache/(stem+'.headers');tmp=self.cache/(stem+'.part')
            subprocess.run(['curl','-fLsS','--retry','3','--connect-timeout','20','--max-time','600',
                '--range',f'{start}-{end-1}','--max-filesize',str(end-start+1),'-D',str(head),self.url,'-o',str(tmp)],check=True)
            h=head.read_text().lower()
            assert f'content-range: bytes {start}-{end-1}/{self.size}' in h,h[-500:]
            assert tmp.stat().st_size==end-start
            tmp.rename(p)
        b=p.read_bytes()[self.pos-start:self.pos-start+n];assert len(b)==n;self.pos+=n;return b

def remote(name):
    meta=json.loads((HERE/'discovery'/f'{name}_zenodo.json').read_text());f=meta['files'][0]
    return zipfile.ZipFile(RemoteZipFile(f['links']['self'],f['size'],HERE/'range_cache'/name))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('--member');args=ap.parse_args()
    with remote(args.name) as z:
        rows=[dict(name=i.filename,bytes=i.file_size,compressed=i.compress_size,crc=i.CRC) for i in z.infolist()]
        (HERE/'discovery'/f'{args.name}_members.json').write_text(json.dumps(rows,indent=2)+'\n')
        print('members',len(rows),'uncompressed',sum(r['bytes'] for r in rows));print(json.dumps(rows[:12],indent=2))
        if args.member:
            data=z.read(args.member);p=HERE/'samples'/args.name/Path(args.member).name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data)
            print('saved',p,'sha256',hashlib.sha256(data).hexdigest())

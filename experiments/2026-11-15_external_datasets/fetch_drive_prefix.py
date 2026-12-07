"""Fetch a documented public Drive file, optionally a verified byte prefix."""
import hashlib,json,subprocess,urllib.parse
from html.parser import HTMLParser
from pathlib import Path

class DownloadForm(HTMLParser):
    def __init__(self):super().__init__();self.action=None;self.fields={}
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag=='form' and a.get('id')=='download-form':self.action=a.get('action')
        if tag=='input' and a.get('name'):self.fields[a['name']]=a.get('value','')

def fetch(file_id,path,total,prefix=32*1024*1024):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    count=min(total,prefix);audit=path.with_suffix('.download.json')
    if audit.exists():
        r=json.loads(audit.read_text());assert path.stat().st_size==count
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256'];return r
    url='https://drive.usercontent.google.com/download?'+urllib.parse.urlencode(dict(id=file_id,export='download'))
    for attempt in range(2):
        tmp=path.with_suffix('.part');head=path.with_suffix('.headers')
        subprocess.run(['curl','-fLsS','--retry','2','--max-time','300','--range',f'0-{count-1}',
            '--max-filesize',str(max(count,1_000_000)),'-D',str(head),url,'-o',str(tmp)],check=True)
        data=tmp.read_bytes()
        if data[:20].lower().startswith((b'<!doctype html',b'<html')):
            form=DownloadForm();form.feed(data.decode())
            assert form.action and form.action.startswith('https://drive.usercontent.google.com/'), 'Unexpected download response'
            url=form.action+'?'+urllib.parse.urlencode(form.fields);continue
        assert len(data)==count,(len(data),count)
        if count<total:assert f'content-range: bytes 0-{count-1}/{total}' in head.read_text().lower()
        tmp.rename(path)
        row=dict(file_id=file_id,total_bytes=total,downloaded_bytes=count,partial=count<total,sha256=hashlib.sha256(data).hexdigest())
        audit.write_text(json.dumps(row,indent=2)+'\n');return row
    raise RuntimeError('No downloadable public file after confirmation')

if __name__=='__main__':
    import sys
    print(json.dumps(fetch(sys.argv[1],sys.argv[2],int(sys.argv[3]))))

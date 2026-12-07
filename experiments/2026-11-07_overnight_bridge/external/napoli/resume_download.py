"""Retry the identical prespecified bytes in smaller ranges when a response body is cut short."""
import time,json
from urllib.error import URLError
import archive
raw_get=archive.get
def chunks(start,end):
    out=[]
    for a in range(start,end+1,900_000):
        b=min(end,a+899_999)
        for attempt in range(3):
            try:
                out.append(raw_get(a,b))
                break
            except (AssertionError,TimeoutError,URLError):
                if attempt==2:raise
                time.sleep(12*(attempt+1))
    value=b''.join(out)
    assert len(value)==end-start+1
    return value
if __name__=='__main__':
    source=json.loads((archive.HERE/'source_lock.json').read_text());archive.get=chunks
    for i in range(len(source['files'])):
        result=archive.fetch(i)
        if i%10==0 or i+1==len(source['files']):print('verified',i,result[:12],flush=True)

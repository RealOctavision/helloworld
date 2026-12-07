"""Recover completed L4 artifacts with per-part and final archive checks."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,json,tarfile,time,requests,sys,shutil
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient

state.auth_provider=AuthProvider.OAUTH2
H=Path(__file__).resolve().parent;O=H/'downloads';O.mkdir(exist_ok=True)
R=H/'remote';R.mkdir(exist_ok=True);c=ContentsClient(state.get_session('capstone-revision-20261118'))
request=requests.request
def bounded(*a,**kw):kw.setdefault('timeout',(15,120));return request(*a,**kw)
requests.request=bounded
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def fetch(name,target,sha=None,size=None):
    if target.exists() and (sha is None or digest(target)==sha) and (size is None or target.stat().st_size==size):return
    for attempt in range(5):
        try:
            temp=target.with_suffix(target.suffix+'.download');c.download('/content/revision53/exports/'+name,str(temp))
            if size is not None:assert temp.stat().st_size==size,'Part size mismatch'
            if sha is not None:assert digest(temp)==sha,'Part hash mismatch'
            temp.replace(target);return
        except (requests.RequestException,FileNotFoundError,AssertionError):
            print('RETRY',name,attempt+1,flush=True);time.sleep(min(2**attempt,10))
    raise RuntimeError('Cannot recover '+name)

fetch('complete.json',O/'complete.json');meta=json.loads((O/'complete.json').read_text());started=time.monotonic()
for name,archive in meta['archives'].items():
    parts=archive['parts']
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs=[pool.submit(fetch,p['name'],O/p['name'],p['sha256'],p['size']) for p in parts]
        for i,job in enumerate(as_completed(jobs),1):
            job.result()
            if i%10==0 or i==len(jobs):print('RECOVERED_PARTS',name,i,len(jobs),round(time.monotonic()-started,1),flush=True)
    target=O/archive['name']
    if not target.exists() or digest(target)!=archive['sha256']:
        temp=target.with_suffix(target.suffix+'.assembling')
        with temp.open('wb') as out:
            for p in parts:
                with (O/p['name']).open('rb') as f:shutil.copyfileobj(f,out)
        assert temp.stat().st_size==archive['size'] and digest(temp)==archive['sha256'];temp.replace(target)
    with tarfile.open(target) as t:
        for member in t.getmembers():
            path=Path(member.name)
            assert not path.is_absolute() and '..' not in path.parts and member.isfile(),'Unexpected archive entry'
        t.extractall(R,filter='data')
    print('ARCHIVE_VERIFIED',name,archive['size'],flush=True)
manifest=json.loads((R/'exports/file_manifest.json').read_text());bad=[]
for name,entry in manifest['files'].items():
    p=R/name
    if not p.exists() or p.stat().st_size!=entry['size'] or digest(p)!=entry['sha256']:bad.append(name)
assert not bad,bad
fresh=json.loads((R/'fresh/ready.json').read_text())
for name,sha in fresh['files_sha256'].items():assert digest(R/'fresh'/f'{name}.npy')==sha,name
shutil.copy2(R/'matched_analysis.json',H/'matched_analysis.json')
(H/'recovery_verified.json').write_text(json.dumps(dict(files=len(manifest['files']),archives=meta['archives'],fresh_inputs_verified=True,elapsed=time.monotonic()-started),indent=2)+'\n')
print('ALL_ARTIFACTS_RECOVERED',len(manifest['files']),round(time.monotonic()-started,1),flush=True)

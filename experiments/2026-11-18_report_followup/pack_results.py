"""Preserve finished remote results, fitted models and evaluation inputs."""
from pathlib import Path
import time,tarfile,json,hashlib,gzip
H=Path('/content/revision53');O=H/'exports';O.mkdir(exist_ok=True)
start=time.monotonic()
while not (H/'fresh_results/complete.json').exists() or not (H/'capacity_fresh/complete.json').exists() or not (H/'matched_analysis.json').exists():
    if time.monotonic()-start>7*3600:raise TimeoutError('Result packing waits exceeded seven hours')
    time.sleep(20)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
files=[]
for p in H.iterdir():
    if p.is_file() and p.suffix in ['.py','.json','.log','.npz']:files.append(p)
for p in (H/'matched').rglob('*'):
    if p.is_file() and (p.suffix in ['.json','.pt','.ubj'] or p.name in ['id.npy','y.npy','month.npy','day.npy','gh.npy','predictions.npy']):files.append(p)
files.extend(p for p in (H/'fresh_results').rglob('*') if p.is_file())
files.extend(p for p in (H/'capacity').rglob('*') if p.is_file())
files.extend(p for p in (H/'capacity_fresh').rglob('*') if p.is_file())
files.extend(p for p in (H/'fresh').iterdir() if p.is_file() and p.name not in ['X.npy','s.npy'])
manifest={'files':{str(p.relative_to(H)):{'size':p.stat().st_size,'sha256':digest(p)} for p in sorted(set(files))},'fresh_inputs_separate':True}
(O/'file_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n');files.append(O/'file_manifest.json')
archives={}
for name,paths in [('results',files),('fresh_inputs',[H/'fresh/X.npy',H/'fresh/s.npy'])]:
    path=O/(name+'.tar.gz')
    with tarfile.open(path,'w:gz',compresslevel=3) as t:
        for p in sorted(set(paths)):t.add(p,arcname=str(p.relative_to(H)),recursive=False)
    entries=[]
    with path.open('rb') as f:
        i=0
        while block:=f.read(8*1024*1024):
            part=O/f'{name}_{i:04d}.part';part.write_bytes(block);entries.append(dict(name=part.name,size=len(block),sha256=hashlib.sha256(block).hexdigest()));i+=1
    archives[name]={'name':path.name,'sha256':digest(path),'size':path.stat().st_size,'parts':entries}
    print('PACKED',name,path.stat().st_size,len(entries),flush=True)
(O/'complete.json').write_text(json.dumps(dict(archives=archives,elapsed=time.monotonic()-start),indent=2)+'\n');print('EXPORTS_COMPLETE',flush=True)

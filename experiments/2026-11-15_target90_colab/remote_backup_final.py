from pathlib import Path
import tarfile,hashlib,json
r=Path('/content/target90');assert (r/'final_complete.json').exists();assert (r/'bundle_verification.json').exists()
p=Path('/content/target90_final_results.tar.gz');files=[r/n for n in ['frozen_final.json','frozen_final.sha256','final.log','final_complete.json','bundle_verification.json']]
files += [f for f in (r/'final_test').rglob('*') if f.is_file() and f.suffix in ['.json','.csv','.npy']]
with tarfile.open(p,'w:gz',compresslevel=2) as t:
 for f in files:t.add(f,arcname=str(f.relative_to(r)))
print(json.dumps({'path':str(p),'bytes':p.stat().st_size,'files':len(files),'sha256':hashlib.file_digest(p.open('rb'),'sha256').hexdigest()}))

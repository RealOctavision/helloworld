from pathlib import Path
import tarfile,json,hashlib
r=Path('/content/target90');assert not r.exists()
v=json.loads(Path('/content/recovery_manifest.json').read_text());parts=sorted(Path('/content').glob('recover90_part_*'));assert len(parts)==v['parts']
p=Path('/content/recovery_bundle.tar.gz')
with p.open('wb') as out:
 for part in parts:out.write(part.read_bytes())
assert p.stat().st_size==v['bytes'] and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==v['sha256']
r.mkdir()
with tarfile.open(p) as t:t.extractall(r,filter='data')
(r/'recovery_manifest.json').write_text(json.dumps(v,indent=2)+'\n')
print(json.dumps({'restored':True,'bytes':v['bytes'],'sha256':v['sha256'],'completed_candidates':len(list((r/'runs').glob('*/complete.json'))),'tests_present':(r/'confirmation').exists()}))

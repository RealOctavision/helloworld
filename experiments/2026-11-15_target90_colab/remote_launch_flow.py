from pathlib import Path
import tarfile,hashlib,subprocess,sys,json
root=Path('/content/target90');assert not (root/'flow.pid').exists()
parts=sorted(Path('/content').glob('flow90_part_*'));assert len(parts)==15
bundle=Path('/content/flow90_training.tar.gz')
with bundle.open('wb') as out:
    for part in parts:out.write(part.read_bytes())
expected='ef091aea7e4a4e165376519693ca035ef9572505350d71eba678716aebdc4a05'
assert hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest()==expected
with tarfile.open(bundle) as t:t.extractall(root,filter='data')
log=(root/'flow.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_flow_campaign.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'flow.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid,bundle_sha256=expected)))

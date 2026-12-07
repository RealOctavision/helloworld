from pathlib import Path
import tarfile,hashlib,subprocess,sys,json
bundle=Path('/content/target90_training.tar.gz')
parts=sorted(Path('/content').glob('target90_part_*'))
assert len(parts)==31
with bundle.open('wb') as out:
    for part in parts:
        out.write(part.read_bytes())
assert hashlib.file_digest(bundle.open('rb'),'sha256').hexdigest()=='b503fb863d8a10aa6b128c7148aae983952f0059eb613fbd00b18a96bab98d21'
root=Path('/content/target90');assert not root.exists()
root.mkdir()
with tarfile.open(bundle) as t:t.extractall(root,filter='data')
log=(root/'campaign.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_campaign.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'pid').write_text(str(p.pid))
print(json.dumps(dict(pid=p.pid,root=str(root),bundle_sha256='b503fb863d8a10aa6b128c7148aae983952f0059eb613fbd00b18a96bab98d21')))

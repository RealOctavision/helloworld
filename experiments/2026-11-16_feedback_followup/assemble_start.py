from pathlib import Path
import hashlib,json,tarfile,subprocess,sys
h=Path('/content/review53');spec=json.loads(Path('/content/support_parts.json').read_text());out=Path('/content/support_complete.tar.gz')
with out.open('wb') as f:
 for x in spec['parts']:
  b=(Path('/content')/x['name']).read_bytes();assert hashlib.sha256(b).hexdigest()==x['sha256'];f.write(b)
assert hashlib.file_digest(out.open('rb'),'sha256').hexdigest()==spec['sha256']
with tarfile.open(out) as t:t.extractall(h,filter='data')
p=subprocess.Popen([sys.executable,'-u','/content/prepare_wait.py'],stdout=(h/'prepare.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('PREPARE_PID',p.pid,flush=True)

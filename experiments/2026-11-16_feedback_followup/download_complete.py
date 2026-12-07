from pathlib import Path
import json,hashlib,tarfile,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from colab_cli.common import state
from colab_cli.auth import AuthProvider
from colab_cli.contents import ContentsClient
state.auth_provider=AuthProvider.OAUTH2
H=Path(__file__).resolve().parent;D=H/'recovery';D.mkdir(exist_ok=True)
session=state.get_session('capstone-feedback-20261116')
ContentsClient(session).download('/content/review53/recovery/manifest.json',str(D/'manifest.json'));spec=json.loads((D/'manifest.json').read_text())
def download(row):
 assert row['name'].startswith('followup.part') and row['name'][13:].isdigit()
 path=D/row['name']
 if path.exists() and hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==row['sha256']:return path.name
 for attempt in range(3):
  try:
   ContentsClient(session).download('/content/review53/recovery/'+row['name'],str(path))
   assert path.stat().st_size==row['bytes'] and hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==row['sha256']
   return path.name
  except Exception:
   if attempt==2:raise
   time.sleep(2+attempt)
with ThreadPoolExecutor(max_workers=3) as pool:
 for f in as_completed([pool.submit(download,r) for r in spec['parts']]):print('RECOVERED',f.result(),flush=True)
archive=H/'followup_complete.tar.gz'
with archive.open('wb') as f:
 for row in spec['parts']:f.write((D/row['name']).read_bytes())
assert archive.stat().st_size==spec['bytes'] and hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()==spec['sha256']
with tarfile.open(archive) as t:t.extractall(H,filter='data')
print('ALL_ARTIFACTS_RECOVERED',spec['bytes'],spec['sha256'],flush=True)

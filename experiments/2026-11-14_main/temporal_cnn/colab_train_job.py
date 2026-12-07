import hashlib
from pathlib import Path
import shutil,subprocess,sys,threading,zipfile
archive=Path('/content/temporal_train_upload.zip')
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='9e61b3ce66e3441b1f959e3753e57c29a56f3a3a3468e867034696f039c15cf4'
work=Path('/content/capstone_temporal_20261115');work.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:z.extractall(work)
assert not (work/'tests').exists()
try:
 p=subprocess.Popen([sys.executable,str(work/'run.py'),'--device','cuda'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 timer=threading.Timer(7500,p.kill);timer.start()
 try:
  for line in p.stdout:print(line,end='',flush=True)
  code=p.wait()
 finally:timer.cancel()
finally:
 if (work/'training').exists():
  result=shutil.make_archive('/content/temporal_training_results','zip',work,'training')
  with open(result,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  print('RESULT_ARCHIVE',result,sha,flush=True)
if code:raise RuntimeError(f'Temporal training failed ({code}); partial results preserved')

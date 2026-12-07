import hashlib
from pathlib import Path
import shutil,subprocess,sys,threading,zipfile
work=Path('/content/capstone_temporal_20261115')
with (work/'training/selection.json').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='0ae7eab565a7dadbb73ffdfbc4a4c7e1cb0018052c1a9a7d1feb721a8d33b8c4'
archive=Path('/content/temporal_test_upload.zip')
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='5e0bc571682caef8c77168bd71a4d73e155f3cda5ca07aaad45d53736aa1ebf1'
assert not (work/'tests').exists()
with zipfile.ZipFile(archive) as z:z.extractall(work)
try:
 p=subprocess.Popen([sys.executable,str(work/'evaluate.py')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 timer=threading.Timer(1800,p.kill);timer.start()
 try:
  for line in p.stdout:print(line,end='',flush=True)
  code=p.wait()
 finally:timer.cancel()
finally:
 if (work/'evaluation').exists():
  result=shutil.make_archive('/content/temporal_evaluation_results','zip',work,'evaluation')
  with open(result,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  print('RESULT_ARCHIVE',result,sha,flush=True)
if code:raise RuntimeError(f'Frozen temporal evaluation failed ({code}); partial results preserved')

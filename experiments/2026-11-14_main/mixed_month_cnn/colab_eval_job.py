import hashlib
from pathlib import Path
import shutil,subprocess,sys,threading,zipfile
work=Path('/content/capstone_mixed_20261115')
with (work/'training/selection.json').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='0881357c893b806e4061f0bd337f2a159fee9f3835b0ee96b966494989e90b5d'
archive=Path('/content/mixed_test_upload.zip')
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='39520d27cbc0241fd84874a897309af3e5c5c7003b69a1b5ae6ec1fe35d8b863'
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
  result=shutil.make_archive('/content/mixed_evaluation_results','zip',work,'evaluation')
  with open(result,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
  print('RESULT_ARCHIVE',result,sha,flush=True)
if code:raise RuntimeError(f'Frozen mixed-month evaluation failed ({code}); partial results preserved')

"""Run four fixed-update fits; keep the existing n2000 results local."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

work=Path('/content/capstone_cnn_label_curve_20261114_v2');work.mkdir(exist_ok=False)
archives=[('/content/cnn_colab_upload.zip','a0c7764784609221aae334ab578b62a51a929876db5e72662d8ad3a2cff90d3f','base'),
          ('/content/cnn_label_curve_code.zip','d134f70170436a1d36497b961712e1f53d9a068ebbf0a7728d5f3039297d34a1','curve')]
for name,sha,subdir in archives:
    with open(name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    with zipfile.ZipFile(name) as z:z.extractall(work/subdir)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True),flush=True)
try:
    p=subprocess.Popen([sys.executable,str(work/'curve/run.py'),'--bundle',str(work/'base/cnn_bundle'),
        '--output',str(work/'results'),'--device','cuda','--max-seconds','7200'],
        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer=threading.Timer(7500,p.kill);timer.start()
    try:
        for line in p.stdout:print(line,end='',flush=True)
        code=p.wait()
    finally:timer.cancel()
finally:
    if (work/'results').exists():
        archive=shutil.make_archive('/content/cnn_label_curve_results','zip',work,'results')
        with open(archive,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        print('RESULT_ARCHIVE',archive,sha,flush=True)
if code:raise RuntimeError(f'Label curve failed ({code}); partial results preserved')

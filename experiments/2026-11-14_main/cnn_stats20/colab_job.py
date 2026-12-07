"""Train the paired comparison using the previously approved data archive."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

work=Path('/content/capstone_cnn_stats20_20261114')
work.mkdir(exist_ok=False)
archives=[('/content/cnn_colab_upload.zip','a0c7764784609221aae334ab578b62a51a929876db5e72662d8ad3a2cff90d3f','base'),
          ('/content/cnn_stats20_code.zip','6f8fd97233c84218e27b425977e8a8569d6dd3400f94857392f98df71a3576c0','fusion')]
for name,sha,subdir in archives:
    with open(name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    with zipfile.ZipFile(name) as z:z.extractall(work/subdir)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True),flush=True)
try:
    p=subprocess.Popen([sys.executable,str(work/'fusion/run.py'),'--bundle',str(work/'base/cnn_bundle'),
                        '--output',str(work/'results'),'--device','cuda','--max-seconds','7200'],
                        stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer=threading.Timer(7500,p.kill);timer.start()
    try:
        for line in p.stdout:print(line,end='',flush=True)
        code=p.wait()
    finally:timer.cancel()
finally:
    if (work/'results').exists():
        result=shutil.make_archive('/content/cnn_stats20_results','zip',work,'results')
        with open(result,'rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
        print('RESULT_ARCHIVE',result,sha,flush=True)
if code:raise RuntimeError(f'Paired training failed ({code}); partial results archived')

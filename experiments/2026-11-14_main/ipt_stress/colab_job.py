"""Execute the fixed-input stress comparison inside the task's Colab runtime."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

archive=Path('/content/ipt_stress_upload.zip')
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()=='ca0721200257c12d1be25a96657e097a7f624e0caa2ac10679f351fdb27e5b81'
work=Path('/content/capstone_ipt_stress_20261114')
work.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:z.extractall(work)
try:
    p=subprocess.Popen([sys.executable,str(work/'run.py'),'--device','cuda'],
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer=threading.Timer(1500,p.kill);timer.start()
    try:
        for line in p.stdout:print(line,end='',flush=True)
        code=p.wait()
    finally:timer.cancel()
finally:
    if (work/'results').exists():
        result=shutil.make_archive('/content/ipt_stress_results','zip',work,'results')
        print('RESULT_ARCHIVE',hashlib.file_digest(open(result,'rb'),'sha256').hexdigest(),flush=True)
if code:raise RuntimeError(f'Frozen inference failed ({code}); partial results archived')

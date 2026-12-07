"""Run with colab exec -s capstone-cnn-ipt-20261114 -f this_file --timeout 600."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

archive = Path('/content/cnn_colab_upload.zip')
assert hashlib.file_digest(archive.open('rb'),'sha256').hexdigest() == 'a0c7764784609221aae334ab578b62a51a929876db5e72662d8ad3a2cff90d3f'
work = Path('/content/capstone_cnn_20261114')
work.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
print(subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],text=True),flush=True)
command = [sys.executable,str(work/'cnn_comparison.py'),'--bundle',str(work/'cnn_bundle'),
           '--output',str(work/'cnn_development'),'--device','cuda','--max-seconds','7200']
try:
    # Explicitly forward child output through the notebook's IOPub stream.
    # Inheriting the kernel's OS file descriptor does not reliably do this.
    process = subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer = threading.Timer(7500,process.kill)
    timer.start()
    try:
        for line in process.stdout:
            print(line,end='',flush=True)
        returncode = process.wait()
    finally:
        timer.cancel()
finally:
    if (work/'cnn_development').exists():
        path = shutil.make_archive('/content/cnn_results_20261114','zip',work,'cnn_development')
        print('RESULT_ARCHIVE',path,hashlib.file_digest(open(path,'rb'),'sha256').hexdigest(),flush=True)
if returncode:
    raise RuntimeError(f'CNN runner failed with exit code {returncode}; partial results preserved')

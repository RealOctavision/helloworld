from pathlib import Path
import hashlib
import os
import subprocess
import sys
import zipfile

archive = Path('/content/flow_bias_code.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest() == os.environ['FLOW_CODE_SHA256']
work = Path('/content/flow_bias')
work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
subprocess.run([sys.executable,'-m','pip','install','--quiet','--no-deps','cesnet-models==0.4.1'],check=True)
with (work/'train.log').open('w') as log:
    job = subprocess.Popen([sys.executable,'-u','run.py'],cwd=work,stdout=log,
                           stderr=subprocess.STDOUT,start_new_session=True)
print('Training PID',job.pid)

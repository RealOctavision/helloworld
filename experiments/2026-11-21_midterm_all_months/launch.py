"""Execute on the Colab kernel after uploading the shards and the code archive."""
from pathlib import Path
import hashlib
import importlib.metadata
import subprocess
import sys
import zipfile

archive = Path('/content/midterm12_code.zip')
assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'cc3c861ba43308130ec80e79cff94fad7c2648d71f2990472eb3ed3ca8f73fed'
work = Path('/content/midterm12')
work.mkdir(exist_ok=True)
with zipfile.ZipFile(archive) as z:
    z.extractall(work)
try:
    version = importlib.metadata.version('cesnet-models')
except importlib.metadata.PackageNotFoundError:
    version = None
if version != '0.4.1':
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--quiet', '--no-deps', 'cesnet-models==0.4.1'], check=True)
with (work/'train.log').open('w', buffering=1) as log:
    job = subprocess.Popen([sys.executable, '-u', 'train.py'], cwd=work, stdout=log,
                           stderr=subprocess.STDOUT, start_new_session=True)
print('Training PID', job.pid, flush=True)

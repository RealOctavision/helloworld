import hashlib,importlib.metadata,json,platform,subprocess,sys,threading,zipfile,shutil
from pathlib import Path
try:version=importlib.metadata.version('cesnet-models')
except importlib.metadata.PackageNotFoundError:version=None
if version!='0.4.1':subprocess.run([sys.executable,'-m','pip','install','--quiet','cesnet-models==0.4.1'],check=True)
archive=Path('/content/group_distill_train.zip')
parts=sorted(Path('/content').glob('group_distill_train_part_*'))
assert len(parts)==10
with archive.open('wb') as f:
    for part in parts:
        with part.open('rb') as src:shutil.copyfileobj(src,f)
with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='912ded74af2b1db331d18d5b3afeb025aed8ec97cde56c9f1364f109c1acc108'
work=Path('/content/capstone_group_distill_20261115');work.mkdir(exist_ok=False)
with zipfile.ZipFile(archive) as z:z.extractall(work)
assert not (work/'tests').exists()
code=None
try:
    p=subprocess.Popen([sys.executable,'-u',str(work/'run.py'),'train'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer=threading.Timer(3300,p.kill);timer.start()
    try:
        for line in p.stdout:print(line,end='',flush=True)
        code=p.wait()
    finally:timer.cancel()
finally:
    if (work/'training').exists():
        out=shutil.make_archive('/content/group_distill_training_results','zip',work,'training')
        with open(out,'rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        print('RESULT_ARCHIVE',out,digest,flush=True)
if code:raise RuntimeError(f'Training failed: {code}; partial outputs preserved')

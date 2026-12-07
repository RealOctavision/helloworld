"""Separate remote evaluation; invoked only after training outputs are frozen locally."""
import hashlib,json,subprocess,sys,threading,zipfile,shutil
from pathlib import Path
import torch
TEST_ARCHIVE_SHA256 = '6596cfc7088e5f1b552a263daa9ae0ec74e6ca6ae5f3e6538f49200cee4a02d6'
SELECTION_SHA256 = 'acb22a60a8a99a2db8f2f1f8cfe98c9b504fe79991a5d11f21d04a45c706ffd2'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
work=Path('/content/capstone_group_distill_20261115')
assert SELECTION_SHA256 and sha(work/'training/selection.json')==SELECTION_SHA256
assert not (work/'tests').exists()
archive=Path('/content/group_distill_test.zip')
parts=sorted(Path('/content').glob('group_distill_test_part_*'));assert parts
with archive.open('wb') as f:
    for part in parts:
        with part.open('rb') as src:shutil.copyfileobj(src,f)
assert TEST_ARCHIVE_SHA256 and sha(archive)==TEST_ARCHIVE_SHA256
with zipfile.ZipFile(archive) as z:z.extractall(work)
assert json.loads((work/'tests/manifest.json').read_text())['selection_sha256']==SELECTION_SHA256
checks={}
for seed in [701,702]:
    initial=torch.load(work/f'bundle/initial_s{seed}.pt',map_location='cpu',weights_only=True)['model']
    final={a:torch.load(work/f'training/{a}_s{seed}/final.pt',map_location='cpu',weights_only=True)['model'] for a in ['raw_soft','group_soft']}
    for arm,s in final.items():
        assert initial.keys()==s.keys()
        changed=[k for k in s if not torch.equal(s[k],initial[k])]
        assert changed and all('running_' not in k and 'num_batches_tracked' not in k for k in changed)
        checks[f'{arm}_s{seed}']=dict(changed_tensors=len(changed),bn_buffers_unchanged=True)
    assert any(not torch.equal(final['raw_soft'][k],final['group_soft'][k]) for k in initial)
code=None
try:
    proc=subprocess.Popen([sys.executable,'-u',str(work/'run.py'),'eval'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
    timer=threading.Timer(900,proc.kill);timer.start()
    try:
        for line in proc.stdout:print(line,end='',flush=True)
        code=proc.wait()
    finally:timer.cancel()
finally:
    if (work/'evaluation').exists():
        (work/'evaluation/weight_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
        out=Path(shutil.make_archive('/content/group_distill_evaluation_results','zip',work,'evaluation'))
        i=0
        with out.open('rb') as f:
            while block:=f.read(16*1024*1024):
                Path(f'/content/group_distill_evaluation_part_{i:03d}').write_bytes(block);i+=1
        print('RESULT_ARCHIVE',json.dumps(dict(path=str(out),sha256=sha(out),bytes=out.stat().st_size,parts=i)),flush=True)
if code:raise RuntimeError(f'Evaluation failed: {code}; partial outputs preserved')

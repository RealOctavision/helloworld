import hashlib, json, os, pathlib, subprocess, sys, time, zipfile
from datetime import datetime, timezone

ROOT = pathlib.Path('/content/student_followup_20261102')
EXPECTED = '6f5efc473af0a888852cd160104c845b1c23829da4f58ebf82f107dbb312129a'
assert not ROOT.exists(), 'Refuse duplicate campaign/extraction'
raw = b''.join(pathlib.Path(f'/content/followup_part_{i}.bin').read_bytes() for i in range(25))
assert len(raw) == 51550889 and hashlib.sha256(raw).hexdigest() == EXPECTED
archive = pathlib.Path('/content/student_followup_training_bundle.zip')
archive.write_bytes(raw)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    names = z.namelist()
    assert len(names) == 29 and len(set(names)) == len(names)
    for name in names:
        p = pathlib.PurePosixPath(name)
        assert not p.is_absolute() and '..' not in p.parts
    z.extractall(ROOT)
hashes = json.loads((ROOT/'input_hashes.json').read_text())
for name, sha in hashes.items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == sha, name
import torch
assert torch.cuda.is_available(), 'CUDA required, CPU training prohibited'
assert 'A100' in torch.cuda.get_device_name(0)
print('INPUT_VERIFIED', json.dumps({'sha256':EXPECTED,'bytes':len(raw),'files':len(hashes),
    'device':torch.cuda.get_device_name(0),'utc':datetime.now(timezone.utc).isoformat()}), flush=True)
del raw
log = (ROOT/'campaign.log').open('w')
env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8')
proc = subprocess.Popen([sys.executable,'-u',str(ROOT/'campaign.py')],cwd=ROOT,
                        stdout=log,stderr=subprocess.STDOUT,env=env)
print('STARTED_PID', proc.pid, flush=True)
while proc.poll() is None:
    status_path=ROOT/'results/status.json'
    try:
        state=json.loads(status_path.read_text()) if status_path.exists() else {'state':'initializing'}
    except (OSError,json.JSONDecodeError):
        state={'state':'writing_status'}
    print('PROGRESS',json.dumps(state,ensure_ascii=False),flush=True)
    time.sleep(15)
log.close()
print('PROCESS_EXIT',proc.returncode,flush=True)
if (ROOT/'results/status.json').exists():
    print('FINAL_STATUS',(ROOT/'results/status.json').read_text(),flush=True)
print('LOG_TAIL',(ROOT/'campaign.log').read_text()[-6000:],flush=True)

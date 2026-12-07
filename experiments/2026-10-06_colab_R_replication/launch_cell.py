from pathlib import Path
import hashlib, zipfile, subprocess, sys, json, torch
archive_path = Path('/content/service20_R_replication.zip')
assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == 'edb875a21f6275e0b930278be33ccc1d282aca84a18a504ee30dd36346c49ed2'
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
root = Path('/content/service20_R_replication')
launch_path = root/'launch.json'
previous = json.loads(launch_path.read_text()) if launch_path.exists() else {}
cmdline = Path('/proc')/str(previous.get('pid',0))/'cmdline'
running = cmdline.exists() and b'run_followup.py' in cmdline.read_bytes()
s = json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
if running or s.get('status') == 'complete':
    print('Already running or complete; no duplicate launch.', s)
elif s.get('status') in ['deadline','failed']:
    print('Stopped safely; inspect checkpoints before any restart.', s)
else:
    with zipfile.ZipFile(archive_path) as z:
        assert all(n.startswith('service20_R_replication/') and '..' not in Path(n).parts for n in z.namelist())
        z.extractall('/content')
    with (root/'campaign.log').open('a') as log:
        proc = subprocess.Popen([sys.executable,'-u',str(root/'run_followup.py')],stdout=log,stderr=subprocess.STDOUT)
    launch_path.write_text(json.dumps({'pid':proc.pid,'fits':22,'gpu':torch.cuda.get_device_name(0)}))
    print('STARTED',proc.pid,'Tesla T4; 22 new fits, 16 reused models, maximum 60 minutes.')

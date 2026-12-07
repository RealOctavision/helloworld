from pathlib import Path
from datetime import datetime, timezone
import json, subprocess
root = Path('/content/service20_R_replication')
print('CHECKED:',datetime.now(timezone.utc).isoformat())
s = json.loads((root/'status.json').read_text()) if (root/'status.json').exists() else {}
print('STATUS:',json.dumps(s))
if s.get('current'):
    p = root/'results'/s['current']/'progress.json'
    if p.exists(): print('PROGRESS:',p.read_text())
if (root/'failure.json').exists(): print('FAILURE:',(root/'failure.json').read_text())
if (root/'campaign.log').exists(): print('LOG:', '\n'.join((root/'campaign.log').read_text().splitlines()[-4:]))
print(subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout)
if (root/'paired_temporal.json').exists(): print((root/'paired_temporal.json').read_text())
archive = Path('/content/service20_R_replication_results.zip')
if archive.exists(): print('ARCHIVE:',archive,archive.stat().st_size)

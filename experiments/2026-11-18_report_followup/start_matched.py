from pathlib import Path
import subprocess,sys,json
h=Path('/content/revision53');h.mkdir(exist_ok=True)
if (h/'started.json').exists():raise RuntimeError('Campaign already started')
p=subprocess.Popen([sys.executable,'-u','/content/run_matched.py'],stdout=(h/'campaign.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
(h/'started.json').write_text(json.dumps(dict(pid=p.pid)))
print('CAMPAIGN_PID',p.pid,flush=True)

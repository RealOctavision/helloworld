from pathlib import Path
import subprocess,sys,json
h=Path('/content/review53')
assert not (h/'campaign_started.json').exists()
p=subprocess.Popen([sys.executable,'-u','/content/run_campaign.py'],stdout=(h/'campaign.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
(h/'campaign_started.json').write_text(json.dumps(dict(pid=p.pid)))
print('CAMPAIGN_PID',p.pid,flush=True)

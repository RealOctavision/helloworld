from pathlib import Path
import json,os,signal,subprocess,sys,time
h=Path('/content/review53');s=h/'campaign_started.json';r=json.loads(s.read_text())
assert 'START_TASK' not in (h/'campaign.log').read_text(), 'Already running: do not interrupt training'
os.kill(r['pid'],signal.SIGTERM)
time.sleep(1)
p=subprocess.Popen([sys.executable,'-u','/content/run_campaign.py'],stdout=(h/'campaign.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
s.write_text(json.dumps(dict(pid=p.pid,reason='added past-only temporal tasks before first training')))
print('CAMPAIGN_RESTARTED_BEFORE_TRAINING',p.pid,flush=True)

from pathlib import Path
import subprocess,json
h=Path('/content/weak8');assert not (h/'frozen.json').exists()
with (h/'events_preparation.log').open('ab',buffering=0) as f:
 p=subprocess.Popen(['python3','-u',str(h/'prepare_events.py')],cwd=h,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
print('EVENT_PREPARATION_STARTED',p.pid)

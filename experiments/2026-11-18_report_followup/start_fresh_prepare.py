from pathlib import Path
import subprocess,sys
h=Path('/content/revision53')
p=subprocess.Popen([sys.executable,'-u','/content/prepare_fresh.py'],stdout=(h/'fresh_prepare.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('FRESH_PREPARE_PID',p.pid,flush=True)

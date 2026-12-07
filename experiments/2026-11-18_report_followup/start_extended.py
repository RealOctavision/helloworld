from pathlib import Path
import subprocess,sys
h=Path('/content/revision53')
p=subprocess.Popen([sys.executable,'-u','/content/acquire_extended.py'],stdout=(h/'extended_acquire.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('EXTENDED_ACQUIRE_PID',p.pid,flush=True)

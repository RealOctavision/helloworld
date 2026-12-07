from pathlib import Path
import subprocess,sys
h=Path('/content/review53');h.mkdir(exist_ok=True)
print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)
p=subprocess.Popen([sys.executable,'-u','/content/acquire.py'],stdout=(h/'acquire.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('ACQUIRE_PID',p.pid,flush=True)

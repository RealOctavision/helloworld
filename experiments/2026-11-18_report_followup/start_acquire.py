from pathlib import Path
import subprocess, sys
h=Path('/content/revision53');h.mkdir(exist_ok=True)
gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout
assert 'L4' in gpu or 'T4' in gpu, gpu
print(gpu,flush=True)
p=subprocess.Popen([sys.executable,'-u','/content/acquire.py'],stdout=(h/'acquire.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
print('ACQUIRE_PID',p.pid,flush=True)

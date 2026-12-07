from pathlib import Path
import subprocess,sys,json,tarfile
h=Path('/content/review53');h.mkdir(exist_ok=True)
with tarfile.open('/content/support_bundle.tar.gz') as t:t.extractall(h,filter='data')
print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)
log=(h/'acquire.log').open('ab',buffering=0)
p=subprocess.Popen([sys.executable,'-u','/content/acquire.py'],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print('ACQUIRE_PID',p.pid,flush=True)

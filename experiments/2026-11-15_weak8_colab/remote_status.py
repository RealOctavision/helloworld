import os,subprocess
from pathlib import Path
print('FILES',[(p.name,p.stat().st_size) for p in Path('/content/weak8').glob('*')],flush=True)
print(subprocess.run(['ps','-eo','pid,etime,args'],capture_output=True,text=True).stdout[-3500:],flush=True)

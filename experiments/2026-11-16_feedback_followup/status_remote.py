from pathlib import Path
import subprocess,json
h=Path('/content/review53')
for n in ['acquire.log','prepare.log','campaign.log']:
 p=h/n
 if p.exists():print(n,p.read_text(errors='replace')[-1800:],flush=True)
print(subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout,flush=True)

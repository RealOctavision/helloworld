from pathlib import Path
import os,json,subprocess
r=Path('/content/target90');print(json.dumps({'root_exists':r.exists(),'root_files':len(list(r.iterdir())) if r.exists() else 0,'content_names':[p.name for p in Path('/content').iterdir() if not p.name.startswith('.')],'uptime':Path('/proc/uptime').read_text().split()[0]}))
if r.exists():
 for n in ['tree','stats_tree','fresh','gates']:
  p=r/f'{n}.log';print(n,'logexists',p.exists(),'tail',p.read_text().splitlines()[-3:] if p.exists() else [])
p=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True);print('GPU',p.stdout.strip())

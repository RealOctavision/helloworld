from pathlib import Path
import subprocess,sys,json
root=Path('/content/target90');assert not (root/'fresh.pid').exists()
log=(root/'fresh.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_fresh_campaign.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'fresh.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))

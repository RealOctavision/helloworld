from pathlib import Path
import subprocess,sys,json
root=Path('/content/target90')
assert not (root/'selection.pid').exists()
log=(root/'full_selection.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_full_selection.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'selection.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))

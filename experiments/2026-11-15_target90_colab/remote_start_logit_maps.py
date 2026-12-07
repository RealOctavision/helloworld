from pathlib import Path
import subprocess,sys,json
root=Path('/content/target90');assert not (root/'maps.pid').exists()
code="""from pathlib import Path
import subprocess,sys
r=Path('/content/target90')
for arm in ['no_ipt','with_ipt']:
 p=r/'runs'/f'continue_mlp_30000_{arm}_s1815'
 subprocess.run([sys.executable,'-u',str(r/'fit_logit_map.py'),str(p)],cwd=r,check=True)
"""
(root/'run_maps.py').write_text(code)
log=(root/'maps.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_maps.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'maps.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))

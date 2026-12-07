from pathlib import Path
import subprocess,sys,json
root=Path('/content/target90');assert not (root/'stats.pid').exists()
code="""from pathlib import Path
import subprocess,sys,time
r=Path('/content/target90')
# Tiny dense models may run alongside the convolutional worker; record elapsed
# as wall time only, never use it as an isolated latency benchmark.
for arm in ['no_ipt','with_ipt']:
 subprocess.run([sys.executable,'-u',str(r/'train_stats.py'),'--arm',arm],cwd=r,check=True)
"""
(root/'run_stats.py').write_text(code);log=(root/'stats.log').open('w')
p=subprocess.Popen([sys.executable,'-u',str(root/'run_stats.py')],cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(root/'stats.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))

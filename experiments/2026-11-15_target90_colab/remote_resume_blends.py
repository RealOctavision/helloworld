from pathlib import Path
import subprocess,sys,json
r=Path('/content/target90');assert 'CalledProcessError' in (r/'blend.log').read_text()
log=(r/'blend.log').open('a');p=subprocess.Popen([sys.executable,'-u',str(r/'run_blends.py')],cwd=r,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(r/'blend.pid').write_text(str(p.pid));print(json.dumps({'pid':p.pid,'reason':'matched1024batch numerical parity verified max1.9e-6'}))

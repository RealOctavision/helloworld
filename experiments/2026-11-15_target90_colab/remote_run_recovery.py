"""Keep real training attached to an executing Colab cell, stream actual work."""
from pathlib import Path
import subprocess,sys,json,time
r=Path('/content/target90');assert not (r/'recovery.started').exists();(r/'recovery.started').write_text(str(time.time()))
log=(r/'recovery.log').open('w');p=subprocess.Popen([sys.executable,'-u',str(r/'recovery_driver.py')],cwd=r,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
(r/'recovery.pid').write_text(str(p.pid))
for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
code=p.wait();log.close()
if code:(r/'recovery.failed.json').write_text(json.dumps({'exit_code':code,'time':time.time()}))
assert code==0,code

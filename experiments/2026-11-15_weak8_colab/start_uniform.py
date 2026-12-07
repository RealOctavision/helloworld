from pathlib import Path
import subprocess,json
h=Path('/content/weak8');assert not (h/'frozen.json').exists() and not (h/'uniform_job.json').exists()
log=(h/'uniform.log').open('ab',buffering=0)
p=subprocess.Popen(['python3','-u',str(h/'remote_uniform.py')],cwd=h,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
(h/'uniform_job.json').write_text(json.dumps(dict(pid=p.pid,waits_for='depth_metadata.tar.gz'))+'\n')
print('UNIFORM_SCHEDULED',p.pid)

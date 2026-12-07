from pathlib import Path
import subprocess,json
h=Path('/content/weak8');assert not (h/'frozen.json').exists() and not (h/'depth_job.json').exists()
log=(h/'depth.log').open('ab',buffering=0)
p=subprocess.Popen(['python3','-u',str(h/'remote_depth.py')],cwd=h,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
(h/'depth_job.json').write_text(json.dumps(dict(pid=p.pid,waits_for='events_experiments.tar.gz'))+'\n')
print('DEPTH_SCHEDULED',p.pid)

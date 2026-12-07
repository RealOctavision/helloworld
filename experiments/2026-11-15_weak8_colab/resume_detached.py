from pathlib import Path
import subprocess,os,signal,time,json
h=Path('/content/weak8');assert not (h/'frozen.json').exists()
p=Path('/proc/72770')
if p.exists():
 argv=(p/'cmdline').read_bytes().split(b'\0')
 if b'experiment.py' in argv and b'no_ipt' in argv and b'train_augmented' in argv:
  os.kill(72770,signal.SIGTERM)
  for _ in range(20):
   if not p.exists() or (p/'stat').read_text().split()[2]=='Z':break
   time.sleep(.2)
  else:raise RuntimeError('Owned orphan still active; do not duplicate')
# The parent SSH process was already gone. Completed models are never retrained.
log=(h/'resumed.log').open('ab',buffering=0)
job=subprocess.Popen(['python3','-u',str(h/'remote_expanded.py')],cwd=h,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
(h/'detached_job.json').write_text(json.dumps(dict(pid=job.pid,reason='SSH disconnected; completed checkpoints reused; incomplete no-IPT tree restarted from fixed seed'))+'\n')
print('DETACHED_RUN_STARTED',job.pid)

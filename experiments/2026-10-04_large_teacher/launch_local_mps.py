"""Resume the approved local MPS experiment once, with a process lock and status."""
from datetime import datetime,timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

base=Path(__file__).resolve().parent
root=base/'local_MPS'
sys.path.insert(0,str(root))
import run_experiment as run

def main():
 audit=json.loads((root/'mps_migration/audit.json').read_text())
 if audit['status']!='complete':raise RuntimeError('Migration is not complete')
 lease=(root/'training.lock').open('a+')
 try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('The local MPS experiment is already running')
 lease.seek(0);lease.truncate();lease.write(str(os.getpid()));lease.flush()
 args=SimpleNamespace(root=root,device='mps',threads=2,seed=42,batch=512,
                      pretrain_epochs=30,finetune_epochs=50,student_epochs=60,
                      public_checkpoint=root/'public.pth',teachers_only=False)
 status=dict(status='starting',pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
             device='Apple M5 (Metal/MPS)',checkpoint_policy='atomic save after every completed epoch',
             root=str(root),log=str(root/'training_mps.log'),initial_epoch=14,
             limitations='CPU FP64 GeM; CUDA-to-MPS runtime/package migration recorded. MPS repeated runs are not bit-identical.')
 run.atomic_json(root/'runtime_status.json',status)
 awake=None
 try:
  run.configure_device('mps',2)
  awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
  status.update(status='running',caffeinate_pid=awake.pid)
  run.atomic_json(root/'runtime_status.json',status)
  result=run.run(args)
  status.update(status=result['status'],finished_utc=datetime.now(timezone.utc).isoformat())
 except BaseException as error:
  status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'failed',error=repr(error),finished_utc=datetime.now(timezone.utc).isoformat())
  raise
 finally:
  run.atomic_json(root/'runtime_status.json',status)
  if awake is not None and awake.poll() is None:
   awake.terminate();awake.wait(timeout=5)
  lease.close()
if __name__=='__main__':main()

"""Local wall-clock end of the approved campaign, independent of heartbeat cadence."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
DEADLINE=1791165929.


def record(**fields):
    p=HERE/'finalization_status.json';temp=p.with_suffix('.json.tmp')
    temp.write_text(json.dumps(dict(pid=os.getpid(),updated_unix=time.time(),**fields),indent=2)+'\n');temp.replace(p)


def main():
    guard=(HERE/'finalization_guard.lock').open('a+')
    try:fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('A finalization supervisor already exists')
    awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())])
    record(status='waiting_for_cutoff',cutoff_unix=DEADLINE-600,deadline_unix=DEADLINE)
    child=None
    try:
        while time.time()<DEADLINE-600:time.sleep(min(30,DEADLINE-600-time.time()))
        while time.time()<DEADLINE:
            status=json.loads((HERE/'status.json').read_text())
            if status.get('status')=='complete':break
            with (HERE/'campaign.lock').open('a+') as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:time.sleep(2);continue
                # The trainer will have stopped at TRAIN_DEADLINE. The child
                # takes the same lock, so a concurrent finalizer cannot duplicate work.
            with (HERE/'campaign.log').open('ab',buffering=0) as log:
                child=subprocess.Popen([sys.executable,'-u',str(HERE/'campaign.py'),'--finalize'],
                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                (HERE/'finalization_launch.json').write_text(json.dumps(dict(pid=child.pid,supervisor_pid=os.getpid(),started_unix=time.time()),indent=2)+'\n')
                record(status='evaluating',evaluation_pid=child.pid)
                child.wait(timeout=max(1,DEADLINE-time.time()+5))
                if child.returncode==0:break
                # A heartbeat may have won the lock in the short launch gap.
                if (HERE/'frozen_selection.json').exists():time.sleep(2)
                else:break
        for script in ['readout.py','report.py']:
            subprocess.run([sys.executable,str(HERE/script)],check=True)
        status=json.loads((HERE/'status.json').read_text())
        record(status='complete' if status.get('status')=='complete' else 'incomplete',
               campaign_status=status.get('status'),evaluation_exit_code=child.returncode if child else None)
    except BaseException as error:
        record(status='failed',error=repr(error));raise
    finally:
        if awake.poll() is None:awake.terminate();awake.wait(timeout=5)
        guard.close()


if __name__=='__main__':main()

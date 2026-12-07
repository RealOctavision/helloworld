"""Chain follow-ups without shadowing Python's standard-library queue module."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent
DEADLINE=1791165929.


def alive(pid):
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


def main(worker='prefix_campaign.py',parent=None,after=None):
    while after and time.time()<DEADLINE-600:
        dependency=HERE/after
        if dependency.exists() and json.loads(dependency.read_text())['status']=='development_phase_complete':break
        if parent and not alive(parent):
            print(json.dumps(dict(event='dependency_requires_recovery',dependency=after,parent=parent)),flush=True);return
        time.sleep(2)
    if time.time()>=DEADLINE-600:return
    lock=(HERE/'queue.lock').open('a+')
    while time.time()<DEADLINE-600:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(2)
    else:return
    lock.seek(0);lock.truncate();lock.write(str(os.getpid()));lock.flush()
    parent=parent or json.loads((HERE/'launch.json').read_text())['pid']
    awake=subprocess.Popen(['/usr/bin/caffeinate','-i','-w',str(os.getpid())])
    try:
        while time.time()<DEADLINE-600:
            state=json.loads((HERE/'status.json').read_text())
            if state['status']=='development_phase_complete':
                with (HERE/'campaign.lock').open('a+') as worker_lock:
                    try:
                        fcntl.flock(worker_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        break # Terminal status and released worker lock; a zombie PID is harmless.
                    except BlockingIOError:pass
            if not alive(parent):break
            time.sleep(2)
        if time.time()>=DEADLINE-600:return
        status=json.loads((HERE/'status.json').read_text())
        if status['status']!='development_phase_complete':
            print(json.dumps(dict(event='queue_requires_recovery',status=status)),flush=True);return
        if (HERE/'frozen_selection.json').exists():return
        summary_name={'prefix_campaign.py':'prefix_summary.json','representation_campaign.py':'representation_summary.json',
                      'optimization_campaign.py':'optimization_summary.json','privileged_campaign.py':'privileged_summary.json',
                      'semi_campaign.py':'semi_summary.json','prefix_representation_campaign.py':'prefix_representation_summary.json',
                      'budget_teacher_campaign.py':'budget_teacher_summary.json','volume_campaign.py':'volume_summary.json',
                      'robustness_campaign.py':'robustness_summary.json','benchmark_inference.py':'inference_benchmark_summary.json'}[worker]
        if (HERE/summary_name).exists():
            summary=json.loads((HERE/summary_name).read_text())
            if worker=='prefix_campaign.py' and len(summary['rows'])==135:return
            if worker!='prefix_campaign.py' and summary['status']=='development_phase_complete':return
        with (HERE/'campaign.log').open('ab',buffering=0) as out:
            child=subprocess.Popen([sys.executable,'-u',str(HERE/worker)],stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
            info=dict(pid=child.pid,worker=worker,started_unix=time.time(),dispatcher_pid=os.getpid())
            (HERE/'queued_launch.json').write_text(json.dumps(info,indent=2)+'\n')
            child.wait(timeout=max(1,DEADLINE-time.time()+1))
            print(json.dumps(dict(event='queued_phase_finished',exit_code=child.returncode)),flush=True)
    finally:
        if awake.poll() is None:awake.terminate();awake.wait(timeout=5)
        lock.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['prefix_campaign.py','representation_campaign.py','optimization_campaign.py','privileged_campaign.py','semi_campaign.py','prefix_representation_campaign.py','budget_teacher_campaign.py','volume_campaign.py','robustness_campaign.py','benchmark_inference.py'],default='prefix_campaign.py')
    parser.add_argument('--parent',type=int);parser.add_argument('--after',choices=['prefix_summary.json','representation_summary.json','optimization_summary.json','semi_summary.json','prefix_representation_summary.json','budget_teacher_summary.json','prefix_semi_summary.json','robustness_summary.json'])
    args=parser.parse_args();main(args.worker,args.parent,args.after)

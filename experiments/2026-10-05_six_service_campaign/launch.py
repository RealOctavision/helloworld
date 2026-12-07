"""Detach one authorized local worker; the worker owns the process lock."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone

HERE=Path(__file__).resolve().parent


def main(finalize=False):
    with (HERE/'campaign.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Campaign worker is already active; no duplicate launched')
    cmd=[sys.executable,'-u',str(HERE/'campaign.py')]
    if finalize:cmd.append('--finalize')
    with (HERE/'campaign.log').open('ab',buffering=0) as log:
        child=subprocess.Popen(cmd,cwd=HERE.parents[1],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    info=dict(pid=child.pid,command=cmd,started_utc=datetime.now(timezone.utc).isoformat(),log=str(HERE/'campaign.log'))
    (HERE/'launch.json').write_text(json.dumps(info,indent=2)+'\n');print(json.dumps(info),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--finalize',action='store_true');a=p.parse_args();main(a.finalize)

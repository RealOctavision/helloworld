"""Small fixed local queue; failures stop the queue for inspection."""
import argparse,json,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('file');p.add_argument('--wait-for');p.add_argument('--wait-timeout',type=float,default=21600);a=p.parse_args()
if a.wait_for:
    deadline=time.monotonic()+a.wait_timeout
    while not Path(a.wait_for).exists():
        if time.monotonic()>deadline:raise TimeoutError(a.wait_for)
        time.sleep(5)
for args in json.loads(Path(a.file).read_text()):
    name=args[args.index('--name')+1]
    print('QUEUE_START',name,flush=True)
    with (HERE/f'{name}.log').open('w') as f:
        subprocess.run([sys.executable,str(HERE/'train.py'),*args],stdout=f,stderr=subprocess.STDOUT,check=True)
    print('QUEUE_DONE',name,flush=True)

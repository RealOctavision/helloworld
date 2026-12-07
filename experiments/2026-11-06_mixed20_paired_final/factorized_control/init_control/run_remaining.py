"""Start remaining seeds as earlier jobs release cores; stop on a failed predecessor."""
import os
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE=Path(__file__).resolve().parent

def follow(pair):
    predecessor,seed=pair
    until=time.monotonic()+1800
    prev=HERE/'runs'/f's{predecessor}'/'done.json'
    while not prev.exists():
        if 'Traceback (most recent call last)' in (HERE/f's{predecessor}.log').read_text() or time.monotonic()>until:raise RuntimeError(f'predecessor {predecessor} failed or timed out')
        time.sleep(3)
    with (HERE/f's{seed}.log').open('w') as log:
        subprocess.run([sys.executable,str(HERE/'train_init.py'),'fit','--seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool: list(pool.map(follow,[(202,204),(203,205)]))
    subprocess.run([sys.executable,str(HERE/'train_init.py'),'seal'],check=True)

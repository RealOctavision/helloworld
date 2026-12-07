"""Finish the remaining local seeds and evaluate them as their dependencies become ready."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
ENV=dict(os.environ,MPLCONFIGDIR='/private/tmp/capstone-mpl-local')
def wait(path):
    while not path.is_file():
        time.sleep(15)

def run(log,*args):
    with (ROOT/(log+'.log')).open('a',buffering=1) as stream:
        subprocess.run([sys.executable,'-u',str(ROOT/args[0]),*args[1:]],env=ENV,stdout=stream,stderr=subprocess.STDOUT,check=True)
    print('Finished',log,flush=True)

def extra_seeds():
    wait(ROOT/'815/joint.json')
    for seed in ('816','817'):
        if not (ROOT/seed/'joint.json').is_file():
            run('train_'+seed,'train51.py','--device','mps','--seed',seed)

def evaluations():
    wait(ROOT/'tree.ubj')
    run('score_tree','score51.py','tree')
    for seed in ('815','816','817'):
        wait(ROOT/seed/'joint.json')
        run('score_'+seed,'score51.py','seed','--device','mps','--seed',seed)
        wait(ROOT/'reference/complete.json')
        run('rank_'+seed,'rank51.py','fit','--seed',seed)
    run('comparison','compare.py')

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2) as pool:
        train=pool.submit(extra_seeds);evaluate=pool.submit(evaluations)
        train.result();evaluate.result()

"""Reuse the exact compact training implementation, changing only the objective to CE."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
INIT=HERE.parent
sys.path.insert(0,str(INIT))
import train_init as source
from train_init import original,SEEDS
ARM='I_CE_50'


def read(path):return json.loads(path.read_text())


def freeze():
    lock=HERE/'design_lock.json'
    if lock.exists():raise FileExistsError(lock)
    original.write(lock,dict(utc=datetime.now(timezone.utc).isoformat(),arm=ARM,seeds=SEEDS,source_sha256={str(p.relative_to(original.ROOT)):original.sha(p) for p in [Path(__file__),HERE/'PROTOCOL.md',INIT/'training_lock.json',INIT/'train_init.py',INIT/'design_lock.json']}))


def fit(seed):
    assert (INIT/'evaluation_verified.json').is_file()
    design=read(HERE/'design_lock.json'); assert all(original.sha(original.ROOT/k)==h for k,h in design['source_sha256'].items())
    destination=HERE/'runs'/f's{seed}';destination.mkdir(exist_ok=True,parents=True)
    if (destination/'done.json').exists():raise FileExistsError(destination)
    kd=read(INIT/'training_lock.json')['outputs'][str(seed)]['I_KD_50']
    warm=source.PARENT/'runs'/f's{seed}'/'D0.pt'; assert original.sha(warm)==kd['initial_sha256']
    train=original.read_split('google_included20',f'main_seed{seed}',200);valid=original.read_split('google_included20','validation'); ref=read(INIT/'design_lock.json')['parent_states'][str(seed)]
    assert original.arrsha(train['id'])==ref['train_ids_sha256'] and original.arrsha(valid['id'])==ref['val_ids_sha256']
    x=torch.from_numpy(train['X']).float();y=torch.from_numpy(train['y']).long();vx=torch.from_numpy(valid['X']).float();vy=torch.from_numpy(valid['y']).long()
    result=source.train_arm(ARM,warm,seed,destination,x,y,None,vx,vy)
    for k in ['initial_sha256','steps','batch_indices_sha256','epochs','learning_rate','warmup','initial_val']: assert result[k]==kd[k]
    original.write(destination/'done.json',dict(**result,seed=seed,design_sha256=original.sha(HERE/'design_lock.json'),paired_KD_sha256=kd['sha256']))
    print(seed,result['epoch'],result['selected_val']['f1'],result['seconds'],flush=True)


def fit_one(s):
    with (HERE/f's{s}.log').open('w') as log:subprocess.run([sys.executable,str(Path(__file__).resolve()),'fit','--seed',str(s)],stdout=log,stderr=subprocess.STDOUT,check=True)


def seal():
    results={}
    for s in SEEDS:
        p=HERE/'runs'/f's{s}';r=read(p/'done.json');assert original.sha(p/f'{ARM}.pt')==r['sha256'] and original.sha(HERE/'design_lock.json')==r['design_sha256']; results[str(s)]=r
    original.write(HERE/'training_lock.json',dict(utc=datetime.now(timezone.utc).isoformat(),design_sha256=original.sha(HERE/'design_lock.json'),outputs=results))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','queue','fit','seal']);p.add_argument('--seed',type=int,choices=SEEDS);a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_default_dtype(torch.float32)
    if a.stage=='freeze':freeze()
    elif a.stage=='fit':fit(a.seed)
    elif a.stage=='seal':seal()
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(fit_one,SEEDS))
        seal()

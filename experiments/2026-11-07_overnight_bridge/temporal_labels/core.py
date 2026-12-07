import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUDIT = ROOT / 'experiments/2026-10-28_data_audit'
RESTART = ROOT / 'experiments/2026-10-30_midterm_restart'
SOURCE = ROOT / 'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
PUBLIC = ROOT / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
PUBLIC_SHA = 'dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
PROTOCOL_SHA = 'cb35b514afb73e61b7d5da940d5d2b494352e06bc8aeb00c28c15568782bbc61'
COHORT_KEY = 'google_included20'
ORIGINS = [202412,202501,202502]
MONTHS = [202410,202411,202412,202501,202502,202503,202504,202505]
SEEDS = [701,702]
ARMS = [('mix3',1000),('mix3',4000),('mix3',16000),('recent',4000)]
sys.path.insert(0,str(RESTART))
from data import canonical


def digest(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(p,obj):
    p=Path(p)
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)


def write_npz(p,**arrays):
    p=Path(p)
    tmp=p.with_suffix('.partial')
    with tmp.open('wb') as out:
        np.savez_compressed(out,**arrays)
    tmp.replace(p)


def write_csv(p,rows):
    p=Path(p)
    tmp=p.with_suffix('.partial')
    with tmp.open('w') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(p)


def cohorts():
    return json.loads((RESTART/'config.json').read_text())['cohorts'][COHORT_KEY]


def arm_name(origin,seed,arm,budget):
    return f'{origin}_{seed}_{arm}_{budget}'


def variants():
    for origin in ORIGINS:
        for seed in SEEDS:
            for arm,budget in ARMS:
                yield origin,seed,arm,budget,arm_name(origin,seed,arm,budget)


def query_months(origin):
    i=MONTHS.index(origin)
    return sorted(set(MONTHS[i+1:i+4]+[202504,202505]))


def raw_ppi(indices):
    src=np.load(AUDIT/'ppi.npy',mmap_mode='r')
    return canonical(src[indices].transpose(0,2,1))


def identity(ppi):
    return np.fromiter((hashlib.blake2b(v,digest_size=16).digest() for v in np.ascontiguousarray(ppi)),dtype='V16',count=len(ppi))

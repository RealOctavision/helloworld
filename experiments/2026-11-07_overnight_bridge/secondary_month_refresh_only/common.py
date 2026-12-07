from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
ROOT = HERE.parents[2]
SOURCE = ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5'
SOURCE_MANIFEST = ROOT/'side_experiments/2026-11-06_overnight53/data_m/expanded_manifest.json'
CONFIG = EXP/'all53/decision/selection.json'
DATA = EXP/'errors/hangouts53/data'
CERT = EXP/'secondary_route53/evaluation.json'
SAMPLES = (1103,2207,3313,4421,5527)
MONTHS = (202504,202505)
MODELS = ('teacher_fusion','student447_archived')
MODEL_SEEDS = (501,502)
H=15
sys.path.insert(0,str(EXP/'secondary_route53'))
from assess import order_by_hash


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):
    return json.loads(p.read_text())


def dump(name,value):
    path=HERE/name
    assert not path.exists(),path
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)


def csv_write(name,rows):
    with (HERE/name).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def start(month):
    return datetime(month//100,month%100,1,tzinfo=timezone.utc)


def canonical_ppi(x):
    a=np.array(x,dtype='<i4',order='C',copy=True)
    active=a[:,1]!=0
    a[:,0]=np.clip(a[:,0],0,65000)
    a[:,2]=np.clip(a[:,2],1,1500)
    a*=active[:,None,:]
    return a


def ppi_keys(x):
    a=canonical_ppi(x)
    return np.asarray([hashlib.blake2b(row,digest_size=16).digest() for row in a],dtype='V16')


def old_prior():
    frozen=read(CONFIG)
    manifest=read(SOURCE_MANIFEST)
    months=manifest['train_months']
    assert months == [202406,202407,202408,202410,202412,202501,202502]
    assert sha(SOURCE_MANIFEST) == frozen['bindings'][str(SOURCE_MANIFEST.relative_to(ROOT))]
    counts=np.array([manifest['source_train_population_counts'][str(m)] for m in months],dtype='f8')+1
    prior=(counts/counts.sum(1,keepdims=True)).mean(0)
    np.testing.assert_array_equal(np.log(prior),frozen['prior'])
    return prior

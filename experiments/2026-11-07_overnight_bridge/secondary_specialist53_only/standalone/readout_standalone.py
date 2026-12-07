"""Evaluate both actual deployed standalone students, in development-first order."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
D = STUDY.parent
DATA = D/'errors/hangouts53/data'
DEV = ('val202409','val202411')
TEST = ('xs_202504','xs_202505','fresh_s_may')
SEEDS=(501,502)
ARMS=('original','self','special','route','teacher')

def imported(name,file):
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def read(path):return json.loads(path.read_text())

def dump(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def write(name,rows):
    path=HERE/name;tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    tmp.replace(path)

def run(stage,seed):
    assert (HERE/'seed_501.json').is_file() and (HERE/'seed_502.json').is_file()
    if stage=='test': assert (HERE/'development_gate.json').is_file()
    trainer=imported('nongoogle_folded_model_training',HERE/'train.py')
    trainer.p.core.setup(1)
    spec=read(HERE/f'seed_{seed}.json')
    assert spec['prereg']==sha(HERE/'PLAN.md')
    models={a:trainer.load(seed,a) for a in ('self','special')}
    bindings=STUDY/f'bindings_{stage}.json'
    registry=read(bindings)
    assert sha(STUDY/'PLAN.md')==registry['protocol'] and sha(STUDY/'route.py')==registry['routing']
    out=HERE/'predictions';out.mkdir(exist_ok=True)
    for pop in (DEV if stage=='dev' else TEST):
        src=DATA/f'{pop}.npz';old=STUDY/f'predictions/{pop}_{seed}.npz'
        key=registry['panels'][f'{pop}_{seed}']
        assert sha(src)==key['source'] and sha(old)==key['output']
        binding={'plan_sha':sha(HERE/'PLAN.md'),'data_sha':key['source'],'row_reference_sha':key['output'],
                 'reference_binding_sha':sha(bindings),'fit_sha':sha(HERE/f'seed_{seed}.json'),
                 'self_model':spec['arms']['self']['final'],'special_model':spec['arms']['special']['final']}
        if stage=='test':binding['dev_gate_sha']=sha(HERE/'development_gate.json')
        with np.load(src) as raw, np.load(old) as arch:
            fields=('id','day','weight','y')
            for field in fields:np.testing.assert_array_equal(raw[field],arch[field])
            ids=raw['id'];x=raw['X']
            assert len(ids)==len(np.unique(ids)) and x.shape==(len(ids),3,30)
            preds={k:arch[v].astype('i2') for k,v in
                   [('original','student_base'),('route','student__nongoogle__blend__guard'),('teacher','teacher_base')]}
            for a,net in models.items():
                preds[a]=trainer.m.predict(net,x).astype('i2')
                if a=='self':np.testing.assert_array_equal(preds[a],preds['original'])
            f=out/f'{pop}_{seed}.npz';tmp=f.with_suffix('.tmp')
            with tmp.open('wb') as dest:np.savez_compressed(dest,id=ids,**preds,**binding)
            tmp.replace(f)
            print(stage,pop,seed,len(ids),'rowwise original/self parity verified',flush=True)

def gate():
    api=imported('specialist_standalone_ci_base',D/'secondary_month_refresh_only/CI.py')
    cells=[]
    for pop in DEV:
        for seed in SEEDS:
            file=HERE/f'predictions/{pop}_{seed}.npz'
            with np.load(file) as z,np.load(DATA/f'{pop}.npz') as src:
                np.testing.assert_array_equal(z['id'],src['id'])
                y=src['y'].astype('i8');weights=src['weight'];scores={}
                for arm in ('original','self','special'):
                    packed=y*53+z[arm]
                    cm=np.bincount(packed,weights=weights,minlength=53**2).reshape(1,53,53)
                    scores[arm]=api.columns(cm)[0,[0,1,4]]
                for arm in ('original','self'):
                    n,u,h=scores['special']-scores[arm]
                    cells.append(dict(pop=pop,seed=seed,contrast='special-'+arm,natural_pp=n,uniform_pp=u,
                        H_recall_pp=h,passed=bool(n>1e-10 and u>=-1e-10 and h>=-1e-10),prediction_sha=sha(file)))
    doc=dict(decision='candidate' if all(r['passed'] for r in cells) else 'retain_original',
             cells=cells,dev_only=True,plan=sha(HERE/'PLAN.md'),fit={str(s):sha(HERE/f'seed_{s}.json') for s in SEEDS})
    dump(HERE/'development_gate.json',doc);print(doc,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('dev','test','gate'))
    parser.add_argument('--seed',type=int,choices=SEEDS);opt=parser.parse_args()
    if opt.stage=='gate':gate()
    else:run(opt.stage,opt.seed)

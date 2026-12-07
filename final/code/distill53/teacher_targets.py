"""Select development examples and cache the original seven-model teacher's decisions."""
import argparse
import os
import sys

import numpy as np
from data import CACHE, OLD, TEACHER, LOCK, FlowSet, dump

sys.path.insert(0, str(OLD))
from motifs import pattern
os.environ['FEATS'] = '1'
sys.path.insert(0, str(TEACHER))
import train as expert
import reference

TRAIN = {'train':180000, 'trainplus':130000, 'spare':100000, 'fresh11k':85000}

def chunks(rows, size=8192):
    for start in range(0,len(rows),size):
        yield rows[start:start+size]

def signatures(data,rows):
    return np.concatenate([pattern(data.x[data.original(b)]) for b in chunks(rows)])

def choose():
    rng=np.random.default_rng(241153)
    held_keys, held_ids = [], []
    for name in ('valid','blind','test'):
        data=FlowSet(name)
        rows=np.arange(len(data.y))
        held_keys.append(signatures(data,rows))
        held_ids.append(np.asarray(data.id[data.original(rows)]))
    held_keys=np.unique(np.concatenate(held_keys))
    held_ids=np.unique(np.concatenate(held_ids))
    used_ids=[]
    record={}
    for name,n in TRAIN.items():
        data=FlowSet(name)
        rows=np.arange(len(data.y))
        sig=signatures(data,rows)
        ids=data.id[data.original(rows)]
        ok=~np.isin(sig,held_keys) & ~np.isin(ids,held_ids)
        if used_ids:
            ok &= ~np.isin(ids,np.concatenate(used_ids))
        pool=rows[ok]
        selected=np.sort(rng.choice(pool,min(n,len(pool)),replace=False))
        used_ids.append(ids[selected])
        np.save(CACHE/(name+'_rows.npy'),selected)
        record[name]={'available':len(rows),'eligible':len(pool),'selected':len(selected),
                      'support':np.bincount(data.y[selected],minlength=53).tolist()}
    dump(CACHE/'sampling.json',record)
    print('training selections', {k:v['selected'] for k,v in record.items()},flush=True)

class Teacher:
    def __init__(self):
        self.experts=expert.load_experts()
        self.memory=reference.Memory()
        self.ranker=reference.lgb.Booster(model_file=str(TEACHER/'reference/ranker.txt'))

    def predict(self, x,s,h,e,t,z):
        inputs=expert.Inputs(x,s,z,visible=(h,e,t))
        choice=LOCK['choice']
        delta=choice['class_weight']*expert.corrections(inputs,self.experts)
        delta+=choice['reference_weight']*reference.mem_delta(inputs,self.memory,self.ranker)
        return expert.decide(inputs,delta,(1.,choice['utility']),LOCK['base'])

def targets():
    teacher=Teacher()
    probe=FlowSet('blind')
    rows=np.linspace(0,len(probe.y)-1,2048,dtype=int)
    actual=teacher.predict(*probe.batch(rows),probe.z[rows])
    assert np.array_equal(actual,np.load(TEACHER/'blind_pred.npy',mmap_mode='r')[rows])
    for name in TRAIN:
        data=FlowSet(name)
        rows=np.load(CACHE/(name+'_rows.npy'))
        guesses=[teacher.predict(*data.batch(b),data.z[b]) for b in chunks(rows)]
        np.save(CACHE/(name+'_teacher.npy'),np.concatenate(guesses))
        print('teacher evaluated',name,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['choose','targets','all'])
    a=p.parse_args()
    if a.stage in ('choose','all'):choose()
    if a.stage in ('targets','all'):targets()

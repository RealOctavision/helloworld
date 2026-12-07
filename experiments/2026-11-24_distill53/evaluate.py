"""Evaluate reloaded, locked CPU packages on both complete evaluation splits."""
import argparse
import time
import numpy as np
from data import CACHE, HERE, CLASSES, TEACHER, FlowSet, array, dump
from serve import Classifier,configure

def scores(cm):
    support=cm.sum(1); pred=cm.sum(0)
    f=2*cm.diagonal()/np.maximum(support+pred,1)
    return dict(rows=int(cm.sum()),accuracy=float(cm.trace()/cm.sum()),macro_f1=float(f.mean()),
                f1=f.tolist(),support=support.tolist())

def run(name):
    if name=='hybrid':
        from hybrid import Hybrid
        model=Hybrid()
    else:model=Classifier(HERE/f'{name}.quicmodel')
    assert model.classes==CLASSES
    for part in ('test','blind'):
        d=FlowSet(part)
        cm=np.zeros((53,53),'i8');teacher_cm=cm.copy()
        tf=array(TEACHER,part+'_pred')
        assert len(tf)==len(d.y)
        matches=0
        start=time.perf_counter()
        for lo in range(0,len(d.y),8192):
            b=np.arange(lo,min(lo+8192,len(d.y)))
            p=model.predict(*d.batch(b),batch_size=512)
            y=d.y[b].astype('i8')
            cm+=np.bincount(y*53+p,minlength=53**2).reshape(53,53)
            teacher_cm+=np.bincount(y*53+tf[b],minlength=53**2).reshape(53,53)
            matches+=np.sum(p==tf[b])
            if lo and lo%(8192*64)==0:print('evaluated',name,part,lo,flush=True)
        student=scores(cm); teacher=scores(teacher_cm)
        dump(HERE/f'{name}_{part}.json',dict(student=student,teacher=teacher,classes=CLASSES,
                agreement=float(matches/len(d.y)),elapsed=time.perf_counter()-start))
        print('finished',name,part,student['macro_f1'],teacher['macro_f1'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');p.add_argument('--threads',type=int,default=4)
    a=p.parse_args();configure(a.threads)
    for name in a.names:run(name)

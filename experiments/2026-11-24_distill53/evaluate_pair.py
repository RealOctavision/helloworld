"""Evaluate both three-CNN outputs with exactly one backbone forward pass."""
import time
import numpy as np
from data import HERE, TEACHER, CLASSES, FlowSet, array, dump
from serve import Classifier, configure
from hybrid import ThreeReranker
from evaluate import scores

def main():
    configure(3)
    model=Classifier(HERE/'g3.quicmodel')
    reranker=ThreeReranker()
    for part in ('test','blind'):
        ds=FlowSet(part)
        ref=array(TEACHER,part+'_pred')
        cms={k:np.zeros((53,53),'i8') for k in ('g3','hybrid','teacher')}
        matches={'g3':0,'hybrid':0}
        start=time.perf_counter()
        for lo in range(0,len(ds.y),4096):
            rows=np.arange(lo,min(lo+4096,len(ds.y)))
            batch=ds.batch(rows)
            student,base=model.predict_with_base(*batch)
            pred=reranker.predict(*batch,base)
            if lo==0:
                assert np.array_equal(student[:32],model.predict(*(v[:32] for v in batch)))
                assert np.allclose(base[:32],model.base_scores(*(v[:32] for v in batch)),atol=.001,rtol=.001)
            y=ds.y[rows].astype('i8')
            for k,p in [('g3',student),('hybrid',pred),('teacher',ref[rows])]:
                cms[k]+=np.bincount(y*53+p,minlength=53**2).reshape(53,53)
                if k in matches:matches[k]+=np.sum(p==ref[rows])
            if lo and lo%(4096*64)==0:print('evaluated',part,lo,flush=True)
        for k in matches:
            obj=dict(student=scores(cms[k]),teacher=scores(cms['teacher']),classes=CLASSES,
                     agreement=float(matches[k]/len(ds.y)),combined_elapsed=time.perf_counter()-start)
            dump(HERE/f'{k}_{part}.json',obj)
            print('finished',k,part,obj['student']['macro_f1'],flush=True)
if __name__=='__main__':main()

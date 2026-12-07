"""Benchmark one loaded artifact per fresh process, using the same input rows."""
import argparse
import json
from pathlib import Path
import resource
import sys
import time
import numpy as np
from serve import Classifier,configure

def run(name,example):
    root=Path(__file__).resolve().parent
    configure(2)
    with np.load(example,allow_pickle=False) as f:
        values=tuple(f[k] for k in ('X','s','header','events','tls_type'))
    start=time.perf_counter()
    if name in ('teacher','dense_teacher','hybrid'):
        unpacked=Path(example).parent/('unpacked_'+('teacher' if name=='dense_teacher' else name))
        sys.path.insert(0,str(unpacked))
        from ranked import RankedClassifier
        if name=='dense_teacher':
            import runtime_rerank
            source=root.parent/'2026-11-21_macro95/reference'
            class DenseMemory:
                matrix=runtime_rerank.memory_matrix
                def __init__(self):
                    self.counts=np.load(source/'counts.npy',mmap_mode='r')
                    self.tot=self.counts.sum(2,dtype='u4')
                    self.prior=np.load(source/'prior.npy')
            runtime_rerank.CompactMemory=DenseMemory
        model=RankedClassifier(threads=2)
    elif name=='old':
        sys.path.insert(0,str(root.parent/'2026-11-19_app_classifier'))
        from predict import AppClassifier
        model=AppClassifier(root.parent/'2026-11-19_app_classifier/deploy/accurate.quicmodel')
        values=values[:2]
    else:model=Classifier(root/f'{name}.quicmodel')
    load=time.perf_counter()-start
    result={}
    for batch,n in [(1,100),(100,35)]:
        durations=[]
        for j in range(n+8):
            i=j*17%(len(values[0])-batch+1)
            inputs=tuple(v[i:i+batch] for v in values)
            begin=time.perf_counter_ns()
            model.predict(*inputs)
            elapsed=(time.perf_counter_ns()-begin)/1e6
            if j>=8:durations.append(elapsed)
        result[batch]=dict(median_ms=float(np.median(durations)),p95_ms=float(np.percentile(durations,95)),
                           rows_per_sec=batch*1000/float(np.median(durations)),rounds=n)
    obj=dict(wall_load_seconds=load,peak_process_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,
             cpu_threads=2,teacher_lightgbm_threads=3 if name in ('teacher','dense_teacher','hybrid') else None,latency=result)
    (root/f'{name}_benchmark.json').write_text(json.dumps(obj,indent=2)+'\n')
    print(name,obj,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('example');a=p.parse_args();run(a.name,a.example)

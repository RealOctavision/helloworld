"""Paired single-flow CPU timings on the actual packaged A/B state and same installed runtime."""
import csv
import platform
import time
from pathlib import Path
import numpy as np
import torch

import matrix as m
import package_teacher as pack
from threadpoolctl import threadpool_limits


def main():
    m.setup();out=m.HERE/'extended/deployment';rec=m.q.read(out/'receipt.json')
    with np.load(m.VAL) as a:
        ix=np.random.default_rng(11409).choice(len(a['id']),320,replace=False)
        ids=a['id'][ix];xx=a['X'][ix].astype('f4')
    rows=[];summary=[]
    for seed in m.SEEDS:
        models={}
        for family in ('baseline','champion'):
            path=out/f'{family}_{seed}.zip'
            spec=next(v for v in rec['rows'] if (v['seed'],v['family'])==(seed,family))
            assert m.q.sha(path)==spec['archive_sha']
            models[family]=pack.PackedTeacher(path)
        rng=np.random.default_rng(seed+9413)
        for i in range(64):
            for family in rng.permutation(list(models)):
                models[family].predict(xx[i:i+1])
        for rep in range(3):
            for i in rng.permutation(np.arange(64,len(xx))):
                for sequence,family in enumerate(rng.permutation(list(models))):
                    one=xx[i:i+1];model=models[family]
                    start=time.perf_counter_ns();p=model.predict(one);elapsed=time.perf_counter_ns()-start
                    rows.append(dict(seed=seed,repeat=rep,source_id=int(ids[i]),order=sequence,
                                     model=family,ns=elapsed,pred=int(p[0])))
        for family in models:
            local=[a for a in rows if a['seed']==seed and a['model']==family]
            ms=np.array([a['ns'] for a in local],dtype=float)/1e6
            summary.append(dict(seed=seed,model=family,n=len(ms),unique_inputs=len(set(a['source_id'] for a in local)),
                                mean_ms=float(ms.mean()),p50_ms=float(np.median(ms)),p95_ms=float(np.quantile(ms,.95)),
                                p99_ms=float(np.quantile(ms,.99))))
        print(seed,summary[-2:],flush=True)
    import csv
    with (out/'batch1_latency.csv').open('w',newline='') as fp:
        wr=csv.DictWriter(fp,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
    m.q.dump(out/'latency.json',dict(summary=summary,rows_sha=m.q.sha(out/'batch1_latency.csv'),
        script=m.q.sha(Path(__file__)),package_receipt=m.q.sha(out/'receipt.json'),machine=platform.machine(),
        macos=platform.mac_ver()[0],torch=str(torch.__version__),intra_threads=torch.get_num_threads(),
        methodology='Same 256 March validation PPI rows after 64 warmups per model/seed. Three randomized rounds. Baseline/champion execution order randomized per row. Model-state load, packet capture and transport excluded. Serialized model state / shared canonical PPI preparation+classifier only. Elapsed wall time of batch size 1 using the same PackedTeacher runtime, under concurrent experiments.'))


if __name__=='__main__':
    with threadpool_limits(limits=1):main()

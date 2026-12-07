"""Measure fixed-memory sensitivity to anonymization-key relabeling without changing its settings."""
from bounded_evaluation import apply
from bounded_history import hashed,replay
from history_guard import inputs
from history_tiny import inputs as tiny_inputs
from history_runtime import correction
from history_rows import D
from shared import *
def run(part):
    key='compact';h,d=inputs(part,key);q=tiny_inputs(part,key);cfg=json.loads((D/'compact_guard_lock.json').read_text())
    v=json.loads((D/'packed_lock.json').read_text())['picks']['under180k'];mode=json.loads((D/'compact_head_lock.json').read_text())['winner']['mode']
    with np.load(D/(key+'_head_'+mode+'.npz')) as f:state={k:f[k].astype('f4') for k in f}
    ix=np.linspace(0,len(d['top'])-1,128,dtype='i8');ref=correction(h,{k:d[k][ix] for k in ('host','group','start','top','scores')},cfg)
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');out=[]
    for seed in [0,7513,39071,125192,678913]:
        hs={**h};qs={**d}
        if seed:
            for k in ('host','group'):
                hs[k]=hashed(h[k],seed);qs[k]=hashed(d[k],seed)
            chk=correction(hs,{k:qs[k][ix] for k in ('host','group','start','top','scores')},cfg);assert np.array_equal(chk,ref)
        delta,_=replay(hs,qs,cfg['prior'],v['width'],v['half_life'],cfg['alpha'],v['precision'])
        pp=apply(q,delta,v['weight'],state);m=measure(y,pp)
        if seed==0:assert np.array_equal(pp,read(D,part+'_packed_under180k_pred'))
        out.append(dict(seed=seed,acc=m['accuracy'],f1=m['macro_f1']))
    dump(D/(part+'_salt_results.json'),dict(rows=len(y),seeds=out,same_host_equality=True,config=v))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(sys.argv[1])

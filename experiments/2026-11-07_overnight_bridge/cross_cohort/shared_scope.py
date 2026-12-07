"""Compare changing the output vocabulary with changing the model on identical, weighted flows."""
import sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;D=HERE.parent
sys.path[:0]=[str(D/'review'),str(D/'all53')]
import populations as ds
from confirm_readout import p,samples
from readout import StudentFamily
TASKS=('mixed20','nongoogle13','google20')
MODELS=('teacher_fusion','student447_archived')
def table(y,pr,w,n):
    # n indexes outside-prediction only; all true labels here are in the nominated task.
    cm=np.bincount(y*(n+1)+pr,weights=w,minlength=n*(n+1)).reshape(n,n+1)
    sup=cm.sum(1);b=cm/np.maximum(1e-20,sup[:,None]);cols=cm[:,:n].sum(0);tp=np.diag(cm[:,:n])
    nt=np.diag(b[:,:n])
    f1=2*tp/np.maximum(1e-20,sup+cols)
    return dict(natural=f1.mean(),uniform=(2*nt/np.maximum(1e-20,1+b[:,:n].sum(0))).mean(),accuracy=tp.sum()/sup.sum(),
                predicted_outside=cm[:,-1].sum()/sup.sum()), f1
def go(pop):
    p.core.setup(1)
    if pop=='April':bound=ds.binding();d=ds.load('S_April','all53')
    else:
        d=samples('fresh_s_may');d['x']=d['X'];bound=ds.sha(HERE/'SCOPE.md')
    y=d['y'].astype('i8');ids=d['id'];w=d['weight'];x=d['x']
    out=HERE/'shared_scope';out.mkdir(exist_ok=True)
    ss=[];services=[];outside=[]
    for seed in p.SEEDS:
        file=out/f'{pop}_{seed}.npz'
        if not file.exists():
            vals={}
            for model in MODELS:
                if model=='teacher_fusion':
                    both=p.fusion.make_pair_predictor(seed);_,q=both({'X':x});del both
                else:
                    family=StudentFamily('student447',seed);q=family.predict(x,['archived'])['archived'];family.close()
                vals[model]=q.argmax(1).astype('i2')
                for tag in TASKS:
                    code=np.array(ds.TASKS[tag]['codes']);vals[f'{model}_{tag}']=code[q[:,code].argmax(1)].astype('i2')
                del q
            with file.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,id=ids,freeze=bound,**vals)
            file.with_suffix('.tmp').replace(file)
        with np.load(file) as z:
            assert str(z['freeze'])==bound and np.array_equal(z['id'],ids)
            for tag in TASKS:
                names=ds.TASKS[tag]['classes'];code=np.array(ds.TASKS[tag]['codes']);n=len(names);use=np.isin(y,code);idx=np.full(53,n);idx[code]=np.arange(n)
                for m in MODELS:
                    for choice in ('free53','given_vocabulary'):
                        pr=idx[z[m if choice=='free53' else f'{m}_{tag}']]
                        feat,fs=table(idx[y[use]],pr[use],w[use],n)
                        key=dict(pop=pop,task=tag,model=m,seed=seed,mode=choice,rows=int(use.sum()),population=round(w[use].sum()))
                        ss.append({**key,**feat});services.extend({**key,'service':v,'f1':fs[i]} for i,v in enumerate(names))
                        if choice=='free53':
                            correct=pr<n
                            outside.append(dict(pop=pop,task=tag,model=m,seed=seed,all_rows=len(y),inside_rows=int(use.sum()),outside_rows=int((~use).sum()),
                                outside_as_known=w[~use&correct].sum()/w[~use].sum(),
                                inside_as_outside=w[use&~correct].sum()/w[use].sum(),
                                known_prediction_precision=w[use&correct].sum()/w[correct].sum()))
                # Cross-model fits are not paired by seed; each family's own seeds reported once.
                if seed!=p.SEEDS[0]:continue
                for predicted in sorted((HERE/f'{tag}_{pop}').glob('*.npz')):
                    special=int(predicted.stem)
                    with np.load(predicted) as specialized:
                        assert np.array_equal(specialized['id'],ids[use]) and np.array_equal(specialized['y'],idx[y[use]])
                        np.testing.assert_allclose(specialized['weight'],w[use])
                        for fam in ('teacher','prefix3'):
                            a=specialized[f'{fam}_0.0'];v,fs=table(idx[y[use]],a,w[use],n)
                            key=dict(pop=pop,task=tag,model=fam,seed=special,mode='trained_specialist',rows=int(use.sum()),population=round(w[use].sum()))
                            ss.append({**key,**v});services.extend({**key,'service':c,'f1':fs[j]} for j,c in enumerate(names))
    assert len(ss)==36 and len(outside)==12
    ds.csvout(out/f'{pop}_scores.csv',ss);ds.csvout(out/f'{pop}_services.csv',services);ds.csvout(out/f'{pop}_membership.csv',outside)
    print('held same examples',pop,len(ss),'rows',flush=True)
if __name__=='__main__':go(sys.argv[1])

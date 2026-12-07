"""Preselect frequency-aware decisions using training priors and Sept/Nov only."""
import sys
import numpy as np
import paired as p
from readout import StudentFamily

D=p.HERE/'decision'
H=p.core.CLASSES.index('google-hangouts')
LEVELS=(0.,.10,.20,.35,.50,.75,1.)
sys.path.insert(0,str(p.original.PREVIOUS/'evaluation'))
import confirm

def prior():
    source=p.original.OLD/'data_m/expanded_manifest.json'
    raw=p.core.read(source)
    assert raw['train_months']==p.core.TRAIN_MONTHS
    counts=np.array([raw['source_train_population_counts'][str(m)] for m in raw['train_months']],dtype='f8')+1
    return np.log((counts/counts.sum(1,keepdims=True)).mean(0))

def decision(logp, logprior, t, preserve):
    base=logp.argmax(1)
    if not t:return base
    scores=logp+t*logprior
    if preserve:
        scores[:,H]=-np.inf
        pred=scores.argmax(1)
        pred[base==H]=H
        return pred
    return scores.argmax(1)

def summary(d,pred):
    cm=np.bincount(d['y'].astype('i8')*53+pred,weights=d['weight'],minlength=53**2).reshape(53,53)
    n=cm.sum(1)
    u=cm/n[:,None]
    assert np.all(n>0)
    return dict(natural=float((2*cm.diagonal()/(n+cm.sum(0))).mean()),
                uniform=float((2*u.diagonal()/(1+u.sum(0))).mean()),
                hang_p=float(cm[H,H]/max(1e-12,cm[:,H].sum())),hang_r=float(cm[H,H]/n[H]))

def families(x,seed,choices):
    model=p.fusion.make_pair_predictor(seed)
    march,fusion=model({'X':x})
    yield 'teacher_march',march
    yield 'teacher_fusion',fusion
    del model,march,fusion
    for name in p.NAMES:
        family=StudentFamily(name,seed)
        labels=choices[name]['selected']
        outs=family.predict(x,list(dict.fromkeys(['archived',labels])))
        family.close()
        yield name+'_archived',outs['archived']
        if labels!='archived':yield name+'_'+labels,outs[labels]

def fit():
    p.core.setup(1)
    choices=p.core.read(p.HERE/'selection.json')['choices']
    priorlog=prior()
    lines=[]
    for seed in p.SEEDS:
        for m in p.original.MONTHS:
            d=p.core.load_data('val_'+str(m))
            for name,q in families(d['X'],seed,choices):
                lq=np.log(q.astype('f8').clip(1e-30))
                for t in LEVELS:
                    for keep in ((False,True) if t else (False,)):
                        v=summary(d,decision(lq,priorlog,t,keep))
                        lines.append(dict(name=name,seed=seed,month=m,t=t,preserve=keep,**v))
    confirm.write_csv(D/'dev.csv',lines)
    selected={}
    for name in sorted({r['name'] for r in lines}):
        group=[r for r in lines if r['name']==name]
        base={(r['seed'],r['month']):r for r in group if r['t']==0}
        selected[name]={}
        for role,guard in [('strict',.005),('relaxed',.02)]:
            ok=[]
            for t in LEVELS[1:]:
                for keep in (False,True):
                    cells=[r for r in group if r['t']==t and r['preserve']==keep]
                    diffs={k:[r[k]-base[r['seed'],r['month']][k] for r in cells] for k in ['uniform','natural','hang_p','hang_r']}
                    assert all(len(d)==4 for d in diffs.values())
                    if min(diffs['uniform'])>=-guard-1e-9 and min(diffs['natural'])>0 and min(diffs['hang_p']+diffs['hang_r'])>=-1e-9:
                        ok.append((min(diffs['natural']),float(np.mean(diffs['natural'])),-t,not keep))
            if ok:
                dn,avg,nt,free=max(ok)
                selected[name][role]=dict(t=-nt,preserve=not free,min_dev_gain=dn,mean_dev_gain=avg)
            else:selected[name][role]=dict(t=0.,preserve=False,min_dev_gain=0.,mean_dev_gain=0.)
    record=dict(selection=selected,prior=priorlog.tolist(),dev=p.core.sha(D/'dev.csv'),
                bindings={str(f.relative_to(p.ROOT)):p.core.sha(f) for f in [D/'PROTOCOL.md',p.HERE/'selection.json',p.HERE/'readout.py',p.HERE/'decisions.py',p.original.OLD/'data_m/expanded_manifest.json']})
    p.receipt('decision/selection.json',record)
    print(selected,flush=True)

if __name__=='__main__':fit()

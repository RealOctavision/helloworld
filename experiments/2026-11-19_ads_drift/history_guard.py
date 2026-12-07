"""Threshold only the transitions that affect the Google Ads/background confusion budget."""
from shared import *
from history_rows import D
from server_history import facts,history
from flow_history import dataset
from history_runtime import correction,distance
from itertools import product
def inputs(part,key):
    q=facts(part);h=history('blind','test');cfg=json.loads((P/'final_lock.json').read_text())['header_only']
    if key=='teacher':d=dataset(part)
    else:
        with np.load(D/(part+'_'+key+'_outputs.npz')) as f:d=dict(f)
        name=json.loads((P/'final_lock.json').read_text())[key]
        ix0=read(P/'cache/blind','id');ix1=read(folder('test'),'id');ok=~np.isin(ix1,ix0)
        h['pred']=np.concatenate([read(P/'cache/blind',name+'_pred'),read(P/'cache/test',name+'_pred')[ok]])
    q.update(d);return h,q
def directed(y,p):
    return np.column_stack([(y==i)&(p==j) for i,j in PAIRS])
def valid_rule(y,base,p,margin,fit,k):
    transitions=base.astype('i8')*53+p;effect=(p==y).astype('i4')-(base==y)
    cost=directed(y,p).sum(1)-directed(y,base).sum(1);rule=np.full(2809,1.e6)
    active=fit&(base!=p)&(np.isin(base,GROUP)|np.isin(p,GROUP))
    for tr in np.unique(transitions[active]):
        at=np.flatnonzero(active&(transitions==tr))
        if len(at)<8:continue
        gain=effect[at]-k*cost[at];best=0.
        for th in [2.4,1.2,.6,.25,.1,0.]:
            ok=margin[at]>th;score=gain[ok].sum()-.45*np.sqrt(np.square(gain[ok]).sum())
            if score>best:best=score;rule[tr]=th
    return rule
def result(base,p,margin,rule):
    act=np.isin(base,GROUP)|np.isin(p,GROUP)
    return np.where(act&(margin<=rule[base.astype('i8')*53+p]),base,p)
def run(part,key):
    path=D/(key+'_guard_lock.json');dev=part=='valid'
    if dev and path.exists():return
    h,q=inputs(part,key);top=q['top'];base=q['pred'];raw=q['scores'];rr=np.arange(len(top))
    if dev:
        train=np.bincount(read(P/'cache/train','y'),minlength=53)+1.;freq=train/train.sum()
        c=json.loads((D/'server_lock.json').read_text())['methods']['host'].copy()
        c.update(prior=freq.tolist(),time_guard=3600,focus=GROUP.tolist(),model=key)
        if key!='teacher':
            y=read(P/'cache/valid','y');cand=[]
            for a in [2,12]:
                c.update(alpha=a,weight=1.);d=correction(h,q,c)-raw
                for w in [0,.25,.55,.9,1.4,2.]:
                    p=top[rr,(raw+w*d).argmax(1)];m=measure(y,p);cand.append((m['accuracy'],m['macro_f1'],a,w))
            good=[r for r in cand if r[1]>=measure(y,base)['macro_f1']];_,_,a,w=max(good);c.update(alpha=a,weight=w)
    else:c=json.loads(path.read_text())
    z=correction(h,q,c);p=top[rr,z.argmax(1)];margin=distance(z,top,base);n=len(base)
    if dev:
        y=read(P/'cache/valid','y');protected=np.where(np.isin(base,GROUP)|np.isin(p,GROUP),base,p)
        sig=read(P/'cache/valid','ix');x=read(folder('valid'),'X')
        from reserve import keys
        fold=np.concatenate([keys(x[ids]).view('<u8').reshape(-1,2)[:,1]%3 for ids in np.array_split(sig,10)])
        oof=[('protected',None,protected),('unrestricted',None,p)]
        for k in [.5,1,2,4,12]:
            res=base.copy()
            for f in range(3):
                rule=valid_rule(y,base,p,margin,fold!=f,k);keep=fold==f
                res[keep]=result(base[keep],p[keep],margin[keep],rule)
            oof.append(('learned',k,res))
        before=directed(y,base).sum(0);m0=measure(y,base)['macro_f1']
        scores=[dict(mode=tag,penalty=k,accuracy=float((r==y).mean()),f1=measure(y,r)['macro_f1'],directions=directed(y,r).sum(0).tolist()) for tag,k,r in oof]
        eligible=[x for x in scores if np.all(x['directions']<=before) and x['f1']>=m0]
        win=max(eligible or scores[:1],key=lambda x:(x['accuracy'],x['f1']))
        rule=valid_rule(y,base,p,margin,np.ones(n,bool),win['penalty']) if win['mode']=='learned' else np.full(2809,1.e6 if win['mode']=='protected' else -1.)
        c.update(guard=rule.tolist(),chosen=win,validation_controls=scores,reference_directions=before.tolist())
        with path.open('x') as f:json.dump(c,f)
        print('guard fixed',key,win,flush=True);return
    y=read(D,part+'_y') if part.startswith('fresh') else read(P/'cache'/part,'y');day=(q['start']//86400).astype('i4')
    out={};ev=local_evaluation();available=np.isin(base,GROUP)|np.isin(p,GROUP)
    for k,v in {'base':base,'unrestricted':p,'protected':np.where(available,base,p),'chosen':result(base,p,margin,np.asarray(c['guard']))}.items():
        m=summarize(y,day,v,base);m.update(ev.number(y,v));out[k]=m;np.save(D/(part+'_'+key+'_'+k+'_pred.npy'),v)
    dump(D/(part+'_'+key+'_guard_results.json'),dict(rows=len(y),classes=len(np.unique(y)),days=len(np.unique(day)),metrics=out,history=len(h['end'])))
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):run(*sys.argv[1:])

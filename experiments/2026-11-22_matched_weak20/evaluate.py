"""Choose nonzero correction on development data, then replay both fixed arms."""
import csv
import json
import sys

import lightgbm as lgb
import numpy as np

from common import CACHE, Data, LABELS, ROOT, SEED, SOURCE, confusion, dump, read, scores, table, utility
from fit_pairs import ARMS, base_inputs


def load_json(name):
    return json.loads((ROOT/name).read_text())


def model_records():
    with (ROOT/'training.csv').open(encoding='utf-8-sig') as stream:
        return {(int(row['a']),int(row['b'])): row for row in csv.DictReader(stream)}


def adjustments(data, models, width=3):
    """For each of the next two candidates, signed residual favoring the incumbent."""
    top=data.top[:,:width].astype('i2')
    codes=np.minimum(top[:,:1],top[:,1:])*53+np.maximum(top[:,:1],top[:,1:])
    delta={arm:np.zeros(codes.shape,dtype='f4') for arm in ARMS}
    for (a,b),record in models.items():
        rows,ranks=np.where(codes==a*53+b)
        if not len(rows):
            continue
        boosters={arm:lgb.Booster(model_file=str(ROOT/'models'/arm/f'{a:02}_{b:02}.txt')) for arm in ARMS}
        for start in range(0,len(rows),16000):
            ix=rows[start:start+16000]
            j=ranks[start:start+16000]
            x,_=base_inputs(data,ix,a,b)
            sign=np.where(top[ix,0]==a,1,-1)
            for arm in ARMS:
                residual=boosters[arm].predict(x,raw_score=True,num_threads=3)
                delta[arm][ix,j]=sign*(residual-float(record[arm+'_center']))
    return codes,delta


def gates(codes,edges,models,rank):
    keys=[53*a+b for a,b in edges if (a,b) in models]
    return np.isin(codes[:,:rank-1],keys)


def predict(data,deltas,gate,scale):
    r=gate.shape[1]+1
    pred=data.top[:,0].copy()
    active=np.flatnonzero(gate.any(axis=1))
    for start in range(0,len(active),48000):
        ix=active[start:start+48000]
        g=gate[ix]
        d=.5*scale*deltas[ix,:r-1]*g
        odds=data.odds[ix,:r].copy()
        odds[:,0]+=d.sum(1)/g.sum(1)
        odds[:,1:]-=d
        u=utility(odds,data.top[ix,:r])
        u[:,1:]=np.where(g,u[:,1:],-np.inf)
        pred[ix]=data.top[ix,u.argmax(1)]
    return pred


def metrics(y,p,weak):
    cm=confusion(y,p)
    tp=cm.diagonal()
    fp=cm.sum(0)-tp
    fn=cm.sum(1)-tp
    return dict(rows=len(y),macro_f1=float(scores(cm).mean()),accuracy=float(tp.sum()/len(y)),
                weak_macro_f1=float(scores(cm)[weak].mean()),weak_fp=int(fp[weak].sum()),weak_fn=int(fn[weak].sum()))


def choose(six=False):
    run='six/' if six else ''
    p=load_json('protocol.json')
    data=Data('valid'); models=model_records()
    codes,deltas=adjustments(data,models,6 if six else 3)
    choices={}; grid=[]
    for cohort,weak in p['cohorts'].items():
        edges=[tuple(e) for e in p['edges'][cohort]]
        for rank in ([6] if six else p['rank_grid']):
            gate=gates(codes,edges,models,rank)
            for scale in p['scale_grid']:
                for arm in ARMS:
                    pred=predict(data,deltas[arm],gate,scale)
                    grid.append(dict(cohort=cohort,arm=arm,rank=rank,scale=scale,**metrics(data.y,pred,weak)))
        opt=lambda arm:max((g for g in grid if g['arm']==arm and g['cohort']==cohort),
                            key=lambda g:(g['macro_f1'],-g['weak_fp'],-g['rank'],-g['scale']))
        best=opt('matched')
        control=next(g for g in grid if all(g[k]==best[k] for k in ('cohort','rank','scale')) and g['arm']=='random')
        choices[cohort]=dict(baseline=metrics(data.y,data.top[:,0],weak),matched=best,random=control,
                             random_independent_validation=opt('random'))
        print(cohort,best['rank'],best['scale'],best['macro_f1'],flush=True)
    table(run+'validation_grid.csv',grid)
    dump(run+'frozen.json',choices)


def day_stats(y,p,day):
    n=int(day.max()+1)
    count=lambda key: np.bincount(key,minlength=n*53).reshape(n,53)
    ok=p==y
    return count(53*day[ok]+y[ok]), count(53*day+y)+count(53*day+p)


def matched_interval(y,preds,day):
    code=np.unique(day,return_inverse=True)[1]
    n=code.max()+1
    rng=np.random.default_rng(SEED)
    weights=rng.multinomial(n,np.full(n,1/n),size=1000)
    replicates={}
    for arm,pred in preds.items():
        tp,den=day_stats(y,pred,code)
        replicates[arm]=(2*(weights@tp)/np.maximum(1,weights@den)).mean(1)
    return {arm:np.quantile(100*(replicates['matched']-replicates[arm]),[.025,.975]).tolist()
            for arm in ('baseline','random')}


def final(part,six=False):
    run='six/' if six else ''
    p=load_json('protocol.json'); choice=load_json(run+'frozen.json')
    data=Data(part); models=model_records(); base=data.top[:,0]; y=data.y
    codes,deltas=adjustments(data,models,6 if six else 3)
    days=read(CACHE/part if part=='blind' else SOURCE/'test','day')[data.ix]
    results={}; services=[]; directions=[]
    cm0=confusion(y,base)
    for cohort,weak in p['cohorts'].items():
        edges=[tuple(e) for e in p['edges'][cohort]]
        rank=choice[cohort]['matched']['rank']
        scale=choice[cohort]['matched']['scale']
        gate=gates(codes,edges,models,rank)
        feasible=((data.top[:,1:rank]==y[:,None])&gate).any(1)
        oracle=np.where(feasible,y,base)
        any_rank_codes=53*np.minimum(y.astype('i2'),base)+np.maximum(y,base)
        broad=np.isin(any_rank_codes,[53*a+b for a,b in edges])
        preds={'baseline':base}
        preds.update({arm:predict(data,deltas[arm],gate,scale) for arm in ARMS})
        assert np.array_equal(base,read(ROOT.parent/'2026-11-21_macro95',part+'_pred'))
        # Bound each class independently. Every TP needs its true label to be
        # reachable. A wrong incumbent outside every gate is a compulsory FP.
        tp_max=np.bincount(y[(y==base)|feasible],minlength=53)
        fp_min=np.bincount(base[(y!=base)&~gate.any(1)],minlength=53)
        bound=np.mean(2*tp_max/np.maximum(1,np.bincount(y,minlength=53)+tp_max+fp_min))
        result=dict(rank=rank,scale=scale,independent_class_upper_bound=float(bound),trained_edges=sum(e in models for e in edges),
                    nominated_edges=len(edges),days=len(np.unique(days)),eligible=int(gate.any(1).sum()),
                    baseline_errors=int((y!=base).sum()),reachable_errors=int(feasible.sum()),
                    oracle_macro_f1=float(scores(confusion(y,oracle)).mean()),
                    unrestricted_rank_pair_oracle=float(scores(confusion(y,np.where(broad,y,base))).mean()),
                    matched_delta_intervals_pp=matched_interval(y,preds,days))
        cms={}
        for arm,pred in preds.items():
            m=metrics(y,pred,weak)
            m.update(fixed=int(((pred==y)&(base!=y)).sum()),new_errors=int(((pred!=y)&(base==y)).sum()),
                     changed_wrong_to_wrong=int(((pred!=y)&(base!=y)&(base!=pred)).sum()))
            result[arm]=m
            cms[arm]=confusion(y,pred)
            if arm!='baseline':
                np.save(ROOT/'cache'/part/(('six_' if six else '')+cohort+'_'+arm+'.npy'),pred)
        for i,label in enumerate(LABELS):
            row=dict(cohort=cohort,service=label,target=i in weak,support=int(cm0[i].sum()))
            for arm,cm in cms.items():
                tp=int(cm[i,i]);fp=int(cm[:,i].sum()-tp);fn=int(cm[i].sum()-tp)
                row.update({arm+'_'+key:val for key,val in dict(tp=tp,fp=fp,fn=fn,
                           precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=scores(cm)[i]).items()})
            row['delta_fp']=row['matched_fp']-row['baseline_fp']
            row['delta_fn']=row['matched_fn']-row['baseline_fn']
            row['delta_f1_pp']=100*(row['matched_f1']-row['baseline_f1'])
            services.append(row)
        for a,b in edges:
            for c,r in ((a,b),(b,a)):
                directions.append(dict(cohort=cohort,actual=LABELS[c],predicted=LABELS[r],trained=(a,b) in models,
                                       **{arm:int(cm[c,r]) for arm,cm in cms.items()}))
        results[cohort]=result
        print(part,cohort,result['baseline']['macro_f1'],result['matched']['macro_f1'],result['random']['macro_f1'],flush=True)
    table(run+part+'_services.csv',services); table(run+part+'_confusions.csv',directions)
    dump(run+part+'.json',results)


if __name__=='__main__':
    six='--six' in sys.argv[1:]
    if six:
        (ROOT/'six').mkdir(exist_ok=True)
    for part in (v for v in sys.argv[1:] if v!='--six'):
        if part=='select':
            choose(six)
        else:
            assert part in ('test','blind')
            final(part,six)

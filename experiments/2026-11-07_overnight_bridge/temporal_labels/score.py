"""Paired scores and day-cluster intervals. All contrasts are in percentage points."""
import itertools
import json
from collections import defaultdict

import numpy as np
from core import HERE, ROOT, MONTHS, SEEDS, ORIGINS, cohorts, digest, write_csv, write_json, write_npz

C = 20
METHODS = ['linear','prefix3_ce','prefix3_kd']
N_BOOT = 500


def all_scores(conf):
    true = conf.sum(axis=-1)
    pred = conf.sum(axis=-2)
    tp = np.diagonal(conf,axis1=-2,axis2=-1)
    def divide(a,b):
        return np.divide(a,b,out=np.zeros(np.broadcast_shapes(a.shape,b.shape)),where=b>0)
    f = divide(2*tp,true+pred)
    recall = divide(tp,true)
    precision = divide(tp,pred)
    uniform = divide(conf,true[...,None])
    uf = divide(2*np.diagonal(uniform,axis1=-2,axis2=-1),uniform.sum(-1)+uniform.sum(-2))
    return dict(macro_f1=f.mean(-1),uniform_macro_f1=uf.mean(-1),accuracy=divide(tp.sum(-1),true.sum(-1)),
                f1=f,recall=recall,precision=precision,uniform_f1=uf)


def bootstrap_weights(days,month):
    rng = np.random.default_rng([20261107,month,191])
    return rng.multinomial(days,np.full(days,1/days),size=N_BOOT)


def read_query(p,mode):
    month = int(p.stem.split('_')[-1])
    if mode=='query':
        source = HERE/'data'/f'query_{month}.npz'
        with np.load(source) as z:
            ids,y = z['id'],z['y'].astype('i8')
            pop,count = z['population'],z['support']
            day = (z['first']//86400).astype('i8')
        return ids,y,np.ones(len(y),bool),pop/count,day
    with np.load(HERE/'data'/f'common_{month}_mask.npz') as z:
        ids,y = z['id'],z['y'].astype('i8')
        mask = z['strict'] if mode=='common_strict' else np.ones(len(y),bool)
    return ids,y,mask,np.ones(C),None


def build_scores():
    rows,services = [],[]
    memory,confusions = {},{}
    labels = cohorts()['classes']
    for p in sorted((HERE/'predictions').glob('*.npz')):
        assert digest(p)==json.loads(p.with_suffix('.json').read_text())['sha256']
        month = int(p.stem.split('_')[-1])
        for mode in (['query'] if p.stem.startswith('query') else ['common_all','common_strict']):
            target_ids,y,m,weights,dates = read_query(p,mode)
            with np.load(p) as pred:
                np.testing.assert_array_equal(pred['id'],target_ids)
                y = y[m]
                population = np.bincount(y,minlength=C)*weights
                n = len(y)
                if dates is not None:
                    days,d = np.unique(dates[m],return_inverse=True)
                    B = bootstrap_weights(len(days),month)
                for model in [k for k in pred.files if k!='id']:
                    o,s,arm,budget,method = model.split('_',4)
                    o,s,budget = int(o),int(s),int(budget)
                    yhat = pred[model][m].astype('i8')
                    assert len(yhat)==n and yhat.max()<C
                    bins = y*C+yhat
                    sample_cm = np.bincount(bins,minlength=C*C).reshape(C,C)
                    cm = sample_cm*weights[:,None]
                    np.testing.assert_allclose(cm.sum(1),population)
                    result = all_scores(cm)
                    k = f'{mode}_{month}_{model}'
                    confusions[k] = sample_cm.astype('i4')
                    base = dict(mode=mode,target=month,origin=o,months_ahead=MONTHS.index(month)-MONTHS.index(o),
                                seed=s,arm=arm,budget=budget,method=method)
                    rows.append(dict(**base,n_sample=n,n_population=int(population.sum().round()),
                        **{k:float(result[k]) for k in ('macro_f1','uniform_macro_f1','accuracy')}))
                    services.extend(dict(**base,service=label,n_sample=int(sample_cm[c].sum()),
                        population=int(round(population[c])),precision=float(result['precision'][c]),
                        recall=float(result['recall'][c]),f1=float(result['f1'][c]),uniform_f1=float(result['uniform_f1'][c]))
                        for c,label in enumerate(labels))
                    boot = {}
                    if dates is not None:
                        by_day = np.bincount(d*C*C+bins,minlength=len(days)*C*C).reshape(len(days),C,C)
                        stacked = (B@by_day.reshape(len(days),-1)).reshape(-1,C,C)*weights[:,None]
                        assert np.all(stacked.sum(-1)>0)
                        rep = all_scores(stacked)
                        boot = {k:rep[k] for k in ('macro_f1','uniform_macro_f1','accuracy')}
                    memory[mode,month,o,s,arm,budget,method] = (result,boot)
    return rows,services,memory,confusions


def compare(memory):
    comparisons = []
    for (mode,month,origin,s,arm,budget,method) in memory:
        if s!=SEEDS[0]: continue
        tests = []
        if arm=='mix3':
            if budget==4000:
                tests.extend([('labels_4k_minus_1k',(origin,'mix3',1000,method)),
                              ('three_month_minus_recent_4k',(origin,'recent',4000,method))])
            if budget==16000:
                tests.append(('labels_16k_minus_4k',(origin,'mix3',4000,method)))
            if origin!=ORIGINS[0]:
                tests.append(('newer_minus_preceding_origin',(ORIGINS[ORIGINS.index(origin)-1],arm,budget,method)))
            if origin==ORIGINS[-1]:
                tests.append(('february_minus_december_origin',(ORIGINS[0],arm,budget,method)))
        if method=='prefix3_kd':
            tests.extend([('kd_minus_ce',(origin,arm,budget,'prefix3_ce')),('student_kd_minus_teacher',(origin,arm,budget,'linear'))])
        for contrast,(old_o,old_arm,old_b,old_method) in tests:
            d = [(memory[mode,month,origin,seed,arm,budget,method],
                  memory.get((mode,month,old_o,seed,old_arm,old_b,old_method))) for seed in SEEDS]
            if any(pair[1] is None for pair in d): continue
            for metric in ('macro_f1','uniform_macro_f1','accuracy'):
                values = [float(100*(a[0][metric]-b[0][metric])) for a,b in d]
                lo,hi = '',''
                if mode=='query':
                    bs = np.mean([100*(a[1][metric]-b[1][metric]) for a,b in d],axis=0)
                    lo,hi = map(float,np.quantile(bs,[.025,.975]))
                comparisons.append(dict(mode=mode,target=month,origin=origin,arm=arm,budget=budget,method=method,
                    compared_origin=old_o,compared_arm=old_arm,compared_budget=old_b,compared_method=old_method,
                    contrast=contrast,metric=metric,seed_701_pp=values[0],seed_702_pp=values[1],mean_pp=np.mean(values),
                    both_positive=all(v>0 for v in values),paired_day_q025_pp=lo,paired_day_q975_pp=hi))
    return comparisons


def main():
    scores,classes,memory,conf=build_scores()
    paired=compare(memory)
    # 3 cutoff months each have 5/4/3 targets, 2 seeds × 4 arms × 3 models.
    assert sum(r['mode']=='query' for r in scores)==(5+4+3)*24
    assert sum(r['mode']=='common_all' for r in scores)==48
    assert sum(r['mode']=='common_strict' for r in scores)==48
    assert len(classes)==20*len(scores) and len(conf)==len(scores)
    write_csv(HERE/'scores.csv',scores);write_csv(HERE/'service_scores.csv',classes)
    write_csv(HERE/'contrasts.csv',paired)
    write_npz(HERE/'confusions.npz',**conf)
    write_json(HERE/'scoring_receipt.json',dict(n_comparisons=len(paired),n_score_cells=len(scores),
        n_service_scores=len(classes),n_confusions=len(conf),query_day_bootstrap_draws=N_BOOT,
        details='Day clusters in same query month resampled identically across candidates and both fixed seeds. Population/sample per true class multiplier held fixed. Percentile intervals pointwise and conditional on temporal coverage/sampled flows; no familywise correction. Full old panel is exhaustive on those dataset rows.',
        files={n:digest(HERE/n) for n in ['scores.csv','service_scores.csv','contrasts.csv','confusions.npz','freeze.json']}))
    print('Scored',len(scores),'cells,',len(classes),'service rows,',len(paired),'paired contrasts.')


if __name__=='__main__':
    main()

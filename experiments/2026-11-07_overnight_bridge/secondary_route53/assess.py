"""Read only the named historical panels and compare fixed routing against count- and mass-matched policies."""
import csv
import json
from collections import defaultdict
import numpy as np
from cutoffs import BUDGETS, DATA, HERE, SEEDS, STUDENT, TEACHER, margin, sha, write

PANELS = ('xs_202504', 'xs_202505', 'fresh_s_may')
SALTS = (1103, 2207, 3313, 4421, 5527)
H = 15
SOURCE = {1:'google-www', 51:'google-background', 14:'youtube'}
N = 53
STUDY = HERE.parent/'all53'

def store_csv(name, rows):
    with (HERE/name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)

def order_by_hash(ids, salt):
    z = ids.astype('uint64') + np.uint64(salt) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z ^= z >> np.uint64(31)
    return np.lexsort((ids, z))

def cm_by_day(y, pred, dy, nd, weight):
    flat = dy*N*N + y*N + pred
    return np.bincount(flat, weights=weight, minlength=nd*N*N).reshape(nd, N*N)

def score(cms):
    true = cms.sum(-1)
    guess = cms.sum(-2)
    tp = cms.diagonal(axis1=-2, axis2=-1)
    norm = cms/np.maximum(true[:,:,None], 1e-100)
    all_present = np.all(true>0, axis=1)
    natural = np.where(all_present, (2*tp/np.maximum(true+guess, 1e-100)).mean(1), np.nan)
    equal = np.where(all_present, (2*norm.diagonal(axis1=-2, axis2=-1)/np.maximum(1+norm.sum(-2), 1e-100)).mean(1), np.nan)
    mass = true.sum(1)
    summary = dict(natural=100*natural, uniform=100*equal, accuracy=100*tp.sum(1)/mass,
                   H_precision=np.divide(100*tp[:,H], guess[:,H], out=np.full(len(cms),np.nan),where=guess[:,H]>0),
                   H_recall=np.divide(100*tp[:,H], true[:,H], out=np.full(len(cms),np.nan),where=true[:,H]>0),
                   H_FP_per_100k=1e5*(guess[:,H]-tp[:,H])/mass)
    for i,name in SOURCE.items():
        summary[name+'_FP_per_100k'] = 1e5*cms[:,i,H]/mass
    return summary

def series(cm, draws, teacher=None, frac=None):
    pieces = defaultdict(list)
    for start in range(0,len(draws),64):
        mult = draws[start:start+64]
        counts = mult @ cm
        if teacher is not None:
            prob = frac[start:start+64, None]
            counts = (1-prob)*counts+prob*(mult @ teacher)
        scores = score(counts.reshape(-1,N,N))
        for name,values in scores.items():
            pieces[name].append(values)
    return {name:np.concatenate(parts) for name,parts in pieces.items()}

def metrics_1(cm, raw, rate, raw_rate, policy, y, s, t, w, routed):
    vals = {k:float(v[0]) for k,v in score(cm.reshape(1,N,N)).items()}
    out = dict(n=len(y), mass=float(w.sum()), call_count=(round(len(y)*raw_rate) if policy!='mass_matched_expectation' else len(y)*raw_rate),
               call_pct=100*raw_rate, weighted_calls=float(rate*w.sum()), weighted_call_pct=rate*100,
               **vals, raw_H_true=raw[H].sum(), raw_H_tp=raw[H,H], raw_H_fp=raw[:,H].sum()-raw[H,H],
               weighted_H_tp=cm[H,H], weighted_H_fp=cm[:,H].sum()-cm[H,H])
    fix = (s!=y)&(t==y)
    harm = (s==y)&(t!=y)
    wrong_change = (s!=y)&(t!=y)&(s!=t)
    for nm,mask in [('corrected',fix),('harmed',harm),('different_error',wrong_change)]:
        out['raw_'+nm] = np.sum(mask*routed)
        out['weighted_'+nm] = np.sum(w*mask*routed)
    assert np.isclose(np.sum(w*(s==y))+out['weighted_corrected']-out['weighted_harmed'],np.trace(cm),rtol=1e-10)
    return out

def append_service(rows, key, cm, raw, labels):
    diag = cm.diagonal()
    true = cm.sum(1)
    pred = cm.sum(0)
    norm = cm/true[:, None]
    for i in range(N):
        rows.append(dict(**key,service=labels[i],actual=raw[i].sum(),predicted=raw[:,i].sum(),correct=raw[i,i],
                         weighted_actual=true[i],weighted_correct=diag[i],weighted_fp=pred[i]-diag[i],
                         precision=100*diag[i]/pred[i] if pred[i]>0 else None,recall=100*diag[i]/true[i],
                         f1=200*diag[i]/(true[i]+pred[i]),uniform_f1=200*norm[i,i]/(1+norm[:,i].sum())))

def run():
    plan = json.loads((HERE/'cutoffs.json').read_text())
    assert plan['code'] == sha(HERE/'cutoffs.py') and plan['protocol'] == sha(HERE/'PLAN.md')
    for path,expected in plan['files'].items(): assert sha(DATA/path)==expected
    archive = json.loads((STUDY/'complete.json').read_text())
    tax = HERE.parents[2]/'side_experiments/2026-11-06_overnight53/data_m/expanded_manifest.json'
    labels = json.loads(tax.read_text())['classes']
    assert len(labels)==N and labels[H]=='google-hangouts' and all(labels[i]==name for i,name in SOURCE.items())
    scores, detail, dates, services = [], [], [], []
    receipt = {'cutoffs_sha256':sha(HERE/'cutoffs.json'),'script':sha(HERE/'assess.py'),'populations':{}}
    for pop in PANELS:
        source = DATA/f'{pop}.npz'
        with np.load(source) as z:
            ids,y,w,days = (z[key] for key in ('id','y','weight','day'))
        y=y.astype('i8')
        assert len(ids)==len(np.unique(ids)) and len(np.unique(y))==N and w.min()>0
        dnames,dy = np.unique(days,return_inverse=True); nd=len(dnames)
        day_mass=np.bincount(dy,weights=w,minlength=nd)
        rng=np.random.default_rng(2026110716)
        draws=np.r_[np.ones((1,nd),dtype='i8'),rng.multinomial(nd,np.full(nd,1/nd),1000)]
        sampled_mass=draws@day_mass
        orders={s:order_by_hash(ids,s) for s in SALTS}
        dist=defaultdict(list)
        receipt['populations'][pop]={'data':sha(source),'n':len(y),'days':nd,'scores':{}}
        for seed in SEEDS:
            src=DATA/f'{pop}_{seed}.npz'
            with np.load(src) as z:
                np.testing.assert_array_equal(z['id'],ids)
                sq=z[STUDENT]; tq=z[TEACHER]
            confidence=margin(sq);s=sq.argmax(1);t=tq.argmax(1)
            ref_file=STUDY/f'predictions/{pop}_{seed}.npz'
            assert sha(ref_file)==archive['predictions'][ref_file.name]
            with np.load(ref_file) as ref:
                np.testing.assert_array_equal(ref['id'],ids)
                np.testing.assert_array_equal(s,ref[STUDENT]);np.testing.assert_array_equal(t,ref[TEACHER])
            receipt['populations'][pop]['scores'][str(seed)]={'prob':sha(src),'archived_labels':sha(ref_file)}
            cm_s=cm_by_day(y,s,dy,nd,w); cm_t=cm_by_day(y,t,dy,nd,w)
            raw_s=cm_by_day(y,s,dy,nd,None).sum(0).reshape(N,N); raw_t=cm_by_day(y,t,dy,nd,None).sum(0).reshape(N,N)
            baseline=series(cm_s,draws); teacher=series(cm_t,draws)
            for budget in (0,*BUDGETS,100):
                if budget==0:ask=np.zeros(len(y),bool)
                elif budget==100:ask=np.ones(len(y),bool)
                else:ask=confidence<=plan['cutoffs'][str(seed)][str(budget)]
                pred=np.where(ask,t,s)
                calls=np.bincount(dy,weights=w*ask,minlength=nd)
                rate_draw=(draws@calls)/sampled_mass; rate=rate_draw[0]
                raw=cm_by_day(y,pred,dy,nd,None).sum(0).reshape(N,N)
                cm=cm_by_day(y,pred,dy,nd,w)
                act=series(cm,draws)
                key=dict(population=pop,seed=seed,nominal=budget,policy='margin')
                result=metrics_1(cm.sum(0).reshape(N,N),raw,rate,ask.mean(),'margin',y,s,t,w,ask)
                scores.append(dict(**key,**result))
                append_service(services,key,cm.sum(0).reshape(N,N),raw,labels)
                for i,nm in SOURCE.items():
                    detail.append(dict(**key,source=nm,fp_count=raw[i,H],fp_mass=cm.sum(0).reshape(N,N)[i,H],fp_total_p100k=result[nm+'_FP_per_100k']))
                if budget not in BUDGETS: continue
                num_calls=ask.sum()
                ex=series(cm_s,draws,cm_t,rate_draw)
                key['policy']='mass_matched_expectation'
                expected_cm=(1-rate)*cm_s.sum(0).reshape(N,N)+rate*cm_t.sum(0).reshape(N,N)
                expected_raw=(1-rate)*raw_s+rate*raw_t
                scores.append(dict(**key,**metrics_1(expected_cm,expected_raw,rate,rate,key['policy'],y,s,t,w,rate)))
                lengths=[]
                for salt,order in orders.items():
                    ask_rand=np.zeros(len(y),bool);ask_rand[order[:num_calls]]=True
                    assert ask.sum()==ask_rand.sum()
                    p_rand=np.where(ask_rand,t,s)
                    raw_rand=cm_by_day(y,p_rand,dy,nd,None).sum(0).reshape(N,N)
                    rand_cm=cm_by_day(y,p_rand,dy,nd,w)
                    rate_rand=w[ask_rand].sum()/w.sum()
                    key['policy']=f'count_matched_hash_{salt}'
                    val=metrics_1(rand_cm.sum(0).reshape(N,N),raw_rand,rate_rand,ask_rand.mean(),key['policy'],y,s,t,w,ask_rand)
                    scores.append(dict(**key,**val))
                    lengths.append(series(rand_cm,draws))
                rand_avg={k:np.mean([m[k] for m in lengths],axis=0) for k in act}
                for name,ref in [('minus_student',baseline),('teacher_minus_route',teacher),
                                 ('minus_population_matched_random',ex),('minus_mean_count_matched_hash',rand_avg)]:
                    for metric,arr in act.items():
                        delta=ref[metric]-arr if name=='teacher_minus_route' else arr-ref[metric]
                        dist[budget,name,metric].append(delta)
                dist[budget,'achieved','weighted_call_pct'].append(rate_draw*100)
        for (budget,comparison,metric),pair in dist.items():
            assert len(pair)==2
            for seed,values in zip([*SEEDS,'mean2'],[*pair,np.mean(pair,axis=0)]):
                finite=values[1:][np.isfinite(values[1:])]
                lo,hi=np.quantile(finite,[.025,.975]) if len(finite)>100 else (np.nan,np.nan)
                dates.append(dict(population=pop,nominal=budget,seed=seed,contrast=comparison,metric=metric,point=values[0],low=lo,high=hi,finite_resamples=len(finite)))
        print('done',pop,len(scores),flush=True)
    store_csv('scores.csv',scores);store_csv('sources.csv',detail);store_csv('services.csv',services);store_csv('paired_dates.csv',dates)
    receipt['outputs']={f:sha(HERE/f) for f in ('scores.csv','sources.csv','services.csv','paired_dates.csv')}
    write(HERE/'evaluation.json',receipt)

if __name__=='__main__':
    run()

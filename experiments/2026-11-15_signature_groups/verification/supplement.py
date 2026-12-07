"""Post-hoc audit; no model training or recipe selection. Outputs stay in verification/."""
import hashlib, itertools, json, sys, time
from pathlib import Path
import numpy as np

V=Path(__file__).resolve().parent; H=V.parent
sys.path.insert(0,str(H))
import adapt as A
import explore as E
K=20
def norm(p): return p/p.sum(1,keepdims=True)
def summary(d):
    d=np.array(d); m=d.mean(); h=2.776445105*d.std(ddof=1)/np.sqrt(len(d))
    return dict(mean=float(m), descriptive_t95=[float(m-h),float(m+h)], wins=int((d>0).sum()), per_seed=d.tolist())
def calibration(p,y):
    confidence=p.max(1); correct=p.argmax(1)==y; b=np.minimum((confidence*15).astype(int),14)
    ece=sum(abs(float(correct[b==j].sum())-float(confidence[b==j].sum())) for j in range(15))/len(y)
    return dict(nll=float(-np.log(p[np.arange(len(y)),y]+1e-12).mean()), ece15=float(ece), accuracy=float(correct.mean()))
def alternate_groups(ev):
    srv=((ev['qp'].astype(np.int16)&31)>0)&(ev['X'][:,1]<0)
    a=np.take_along_axis(np.where(srv,ev['X'][:,2],0),np.argsort(~srv,axis=1,kind='stable'),1)[:,:12]
    g=A.groups(ev['X'],ev['qp'])
    return g, {'total':np.unique(a.sum(1),return_inverse=True)[1],
               'sizes_first':np.unique(np.stack([g,ev['X'][:,2,0]],1),axis=0,return_inverse=True)[1]}, srv

result={}; oldchecks=json.loads((H/'checks.json').read_text())
for month,target in [(202501,202504),(202407,202410),(202503,202504)]:
    start=time.perf_counter(); key=f'{month}->{target}'
    ev=dict(np.load(A.C/f'prepared/eval_{target}.npz')); val=dict(np.load(A.C/f'prepared/val_{month}.npz'))
    y=ev['y']; g,gs,srv=alternate_groups(ev); f=lambda p:A.macro_f1(y,p.argmax(1))[0]
    exp=json.loads((H/f'explore_{month}_{target}.json').read_text())
    r={'per_seed':{},'calibration':{},'precision_against_original_predictions':{},'label_union':[],
       'group_stats':dict(n=len(y), groups=int(g.max()+1), missing_signature=int((~srv.any(1)).sum()),
                         truncated_after12=int((srv.sum(1)>12).sum()), days=np.unique(ev['day']).tolist()),
       'ranking_non_oracle':sorted([(k,v['mean']) for k,v in exp.items() if not k.startswith('oracle')],key=lambda x:-x[1])}
    PR={s:E.load(month,s,'raw',val) for s in range(801,806)}
    for s in range(801,806):
        pr=PR[s]; pa=E.load(month,s,'drop_long',val); prod=norm(pr*pa); nextseed=801+(s-800)%5
        rawpair=norm(pr*PR[nextseed])
        scores={'two_raw_product':f(rawpair),'two_raw_mean':f(pr+PR[nextseed]),'raw_drop_mean':f(pr+pa),
                'method':exp['group_em(raw×A)']['per_seed'][s-801],
                'raw_drop_product':exp['ensemble raw×A']['per_seed'][s-801],
                'method_total_key':f(A.em_group(prod,gs['total'])),
                'method_sizes_first_key':f(A.em_group(prod,gs['sizes_first'])),
                'global_product':f(A.em_global(prod)[0])}
        r['per_seed'][str(s)]=scores
        vprob={}; T={}
        for arm in ['raw','drop_long']:
            L=np.load(H/f'logits/{month}_{s}_{arm}.npz'); z=L['val'].astype(float)
            T[arm]=float(A.fit_temperature(z,val['y'])); vprob[arm]=A.softmax(z/T[arm])
            old=np.load(A.C/f'evaluation/{month}_{s}_{arm}_pred.npz')
            assert np.array_equal(old['id'],ev['id']) and np.array_equal(old['y'],y)
            pred=L['eval'].argmax(1)
            r['precision_against_original_predictions'][f'{s}_{arm}']={
                'changed':int((pred!=old['pred']).sum()),
                'f1_delta':float(A.macro_f1(y,pred)[0]-A.macro_f1(y,old['pred'])[0])}
        pv=norm(vprob['raw']*vprob['drop_long']); Tp=A.fit_temperature(np.log(pv+1e-300),val['y'])
        r['calibration'][str(s)]={'temperatures':T,'raw':calibration(vprob['raw'],val['y']),
            'drop':calibration(vprob['drop_long'],val['y']), 'product':calibration(pv,val['y']),
            'product_joint_temperature':float(Tp),'recalibrated_product':calibration(A.softmax(np.log(pv+1e-300)/Tp),val['y'])}
        t1=np.load(A.C/f'prepared/train_{month}_s{s}.npz');t2=np.load(A.C/f'prepared/train_{month}_s{nextseed}.npz')
        assert np.bincount(t1['y'],minlength=20).tolist()==[200]*20
        assert not np.intersect1d(t1['id'],val['id']).size and not np.intersect1d(t1['id'],ev['id']).size
        r['label_union'].append(int(np.union1d(t1['id'],t2['id']).size))
        if s==801:
            shuffled=np.random.default_rng(161115).permutation(g)
            r['seed801_negative_control']={'shuffled_groups':f(A.em_group(prod,shuffled)),
                'recalibrated_product_group':f(A.em_group(A.softmax(np.log(prod+1e-300)/Tp),g))}
        print(key,s,scores,flush=True)
    keys=list(r['per_seed']['801'])
    r['means']={k:float(np.mean([row[k] for row in r['per_seed'].values()])) for k in keys}
    r['comparisons']={
        'method_minus_two_raw':summary([row['method']-row['two_raw_product'] for row in r['per_seed'].values()]),
        'method_minus_same_ensemble':summary([row['method']-row['raw_drop_product'] for row in r['per_seed'].values()]),
        'method_minus_two_raw_mean':summary([row['method']-row['two_raw_mean'] for row in r['per_seed'].values()])}
    r['daily_minus_two_raw_mean_difference']=oldchecks[key]['means']['daily']-r['means']['two_raw_product']
    r['all_ten_raw_pairs']=[{'seeds':[a,b],'product':f(PR[a]*PR[b]),'mean':f(PR[a]+PR[b])} for a,b in itertools.combinations(range(801,806),2)]
    r['seconds']=time.perf_counter()-start; result[key]=r
    (V/'supplement.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')

# Verify label independence of prediction arrays in every non-oracle variant.
rng=np.random.default_rng(20261115); n=240
pr=norm(rng.random((n,K))); pa=norm(rng.random((n,K))); g=np.repeat(np.arange(12),20)
captured=[]; original_metric=A.macro_f1
def capture(y,pred,K=20):
    captured.append(pred.copy()); return original_metric(y,pred,K)
A.macro_f1=capture
try:
    E.variants(pr,pa,g,np.arange(n)%K); first=captured[:]; captured.clear()
    E.variants(pr,pa,g,rng.permutation(np.arange(n)%K)); second=captured[:]
finally: A.macro_f1=original_metric
assert len(first)==12
checks={'non_oracle_predictions_unchanged_after_label_permutation':[bool(np.array_equal(a,b)) for a,b in zip(first[:10],second[:10])],
        'oracle_prediction_changes':[int((a!=b).sum()) for a,b in zip(first[10:],second[10:])]}
assert all(checks['non_oracle_predictions_unchanged_after_label_permutation'])
(V/'label_invariance.json').write_text(json.dumps(checks,indent=2)+'\n')

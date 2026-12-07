"""Evaluate once on historical strict XS rows beginning on day 8 or later."""
from common import *
from assess import score as cm_score

def decide(q,prior,t):
    raw=q.argmax(1)
    z=np.log(q.astype('f8').clip(1e-30))+t*np.log(prior)
    z[:,H]=-np.inf
    result=z.argmax(1).astype('u1')
    result[raw==H]=H
    np.testing.assert_array_equal(result==H,raw==H)
    return result


def point(y,w,pred):
    ix=y.astype('i8')*53+pred
    cm=np.bincount(ix,weights=w,minlength=53**2).reshape(53,53)
    raw=np.bincount(ix,minlength=53**2).reshape(53,53)
    result={k:float(v[0]) for k,v in cm_score(cm[None,...]).items()}
    assert np.isfinite(list(result.values())).all()
    result.update(raw_H_tp=int(raw[H,H]),raw_H_fp=int(raw[:,H].sum()-raw[H,H]),raw_H_support=int(raw[H].sum()))
    tp=cm.diagonal();u=cm/cm.sum(1,keepdims=True)
    svc=dict(natural_F1=200*tp/(cm.sum(0)+cm.sum(1)),uniform_F1=200*u.diagonal()/(1+u.sum(0)),
             precision=100*tp/np.maximum(cm.sum(0),1e-12),recall=100*tp/cm.sum(1),
             support=raw.sum(1),population_mass=cm.sum(1))
    return result,svc


def score():
    assert not (HERE/'scoring.json').exists()
    purchase=read(HERE/'purchases.json')
    assert purchase['order_sha']==sha(HERE/'order.json')
    cfg=read(CONFIG);arch=read(EXP/'all53/complete.json')
    assert arch['decision_lock']==sha(CONFIG)==purchase['old_prior_sha']
    prior=old_prior()
    service_names=read(ROOT/'side_experiments/2026-11-05_all_services/inventory.json')['classes']
    if isinstance(service_names,list) and isinstance(service_names[0],dict):
        service_names=[v['service'] for v in service_names]
    assert len(service_names)==53 and service_names[H]=='google-hangouts'
    provenance=read(CERT)['populations']
    output={};scores=[];services=[];gates=[];dayrows=[]
    for month in MONTHS:
        pop=f'xs_{month}'; src=DATA/f'{pop}.npz'
        assert sha(src)==provenance[pop]['data']
        with np.load(src) as z:
            cut=int((start(month)+timedelta(days=7)).timestamp()//86400)
            orig_ids=z['id'];orig_day=z['day']
            idx=np.flatnonzero(orig_day>=cut)
            suffix_id=orig_ids[idx]
            keys=ppi_keys(z['X'][idx])
            prior_by_salt={0:prior};qids=[];qkeys=[]
            for salt in SAMPLES:
                f=HERE/f'paid_{month}_{salt}.npz'
                assert sha(f)==purchase['months'][str(month)]['paid'][f.name]
                with np.load(f) as paid:
                    np.testing.assert_array_equal(paid['prior'],prior)
                    prior_by_salt[salt]=paid['posterior'];qids.append(paid['id']);qkeys.append(paid['ppi_key'])
            id_match=np.isin(suffix_id,np.unique(np.concatenate(qids)))
            feat_match=np.isin(keys,np.unique(np.concatenate(qkeys)))
            keep=~(id_match|feat_match)
            count_before=len(idx);idx=idx[keep]
            day=orig_day[idx];y=z['y'][idx];w=z['weight'][idx]
            ids=orig_ids[idx]
            assert len(np.unique(ids))==len(ids) and not np.any(day<cut) and len(np.unique(y))==53
        pdict=dict(id=ids,day=day,y=y,w=w)
        for seed in MODEL_SEEDS:
            ref_path=EXP/f'all53/predictions/{pop}_{seed}.npz'
            score_file=DATA/f'{pop}_{seed}.npz'
            assert sha(ref_path)==arch['predictions'][ref_path.name]
            assert sha(score_file)==provenance[pop]['scores'][str(seed)]['prob']
            with np.load(score_file) as cache, np.load(ref_path) as ref:
                np.testing.assert_array_equal(cache['id'],orig_ids)
                np.testing.assert_array_equal(ref['id'],orig_ids)
                for role in MODELS:
                    q=cache[role][idx]
                    np.testing.assert_allclose(q.sum(1),1,rtol=1e-5,atol=1e-6)
                    selected=cfg['selection'][role]['strict']
                    t=selected['t']
                    assert selected['preserve'] and t==(.20 if role==MODELS[0] else .10)
                    inds=[]
                    for salt,prob in prior_by_salt.items():
                        pred=decide(q,prob,t)
                        key=f'{role}_{seed}_{salt}'
                        pdict[key]=pred
                        if not salt:
                            np.testing.assert_array_equal(pred,ref[role+'__strict'][idx])
                            base=pred
                        else:np.testing.assert_array_equal(pred==H,base==H)
                        sw=(pred!=base)
                        fixes=sw&(pred==y);harms=sw&(base==y)
                        stat,svc=point(y,w,pred)
                        ident=dict(month=month,model=role,seed=seed,salt=salt,cost=256 if salt else 0)
                        record=dict(**ident,n=len(ids),weighted_mass=float(w.sum()),**stat,changed_count=int(sw.sum()),
                                    changed_weight_percent=float(100*w[sw].sum()/w.sum()),corrected_count=int(fixes.sum()),harmed_count=int(harms.sum()),
                                    corrected_weight=float(w[fixes].sum()),harmed_weight=float(w[harms].sum()))
                        scores.append(record);inds.append(record)
                        services.extend(dict(**ident,service=service_names[i],service_index=i,**{k:float(a[i]) for k,a in svc.items()}) for i in range(53))
                    baseline=inds[0]
                    ng=[r['natural']-baseline['natural'] for r in inds[1:]]
                    ug=[r['uniform']-baseline['uniform'] for r in inds[1:]]
                    gates.append(dict(month=month,model=role,seed=seed,mean_natural_delta_pp=float(np.mean(ng)),
                         mean_uniform_delta_pp=float(np.mean(ug)),passed=bool(np.mean(ng)>0 and np.mean(ug)>=-.30),
                         per_draw_natural_delta_pp=ng,per_draw_uniform_delta_pp=ug))
        f=HERE/f'outcome_{month}.npz'
        np.savez_compressed(f,**pdict)
        output[str(month)]=dict(raw_suffix_n=count_before,post_mask_n=len(ids),distinct_days=len(np.unique(day)),
             acquired_id_match=int(id_match.sum()),acquired_canonical_hash_match=int(feat_match.sum()),suffix_sha=sha(f),
             original_panel_sha=sha(src),query_and_test_ids_disjoint=not id_match.any(),raw_H_preserved_all=True)
        print(month,output[str(month)],flush=True)
        for di in np.unique(day):
            sel=day==di
            dayrows.append(dict(month=month,day=datetime.fromtimestamp(int(di)*86400,timezone.utc).date().isoformat(),
                                raw_n=int(sel.sum()),weighted_mass=float(w[sel].sum()),classes_present=len(np.unique(y[sel]))))
    for name,data in [('scores.csv',scores),('service_rows.csv',services),('evaluation_days.csv',dayrows)]:
        csv_write(name,data)
    dump('scoring.json',dict(asof=stamp(),plan=sha(HERE/'PLAN.md'),script=sha(HERE/'score.py'),purchase=sha(HERE/'purchases.json'),
          panels=output,gate=gates,both_models_months_seeds_all_pass=all(r['passed'] for r in gates),
          files={n:sha(HERE/n) for n in ('scores.csv','service_rows.csv','evaluation_days.csv')}))

if __name__=='__main__':
    score()

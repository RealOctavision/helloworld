"""Descriptive census + previously frozen prediction joins. No training/model selection."""
from pathlib import Path
import csv,hashlib,json,sys,time
import numpy as np
from scipy.stats import ks_2samp,rankdata

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
OLD=ROOT/'experiments/2026-10-30_midterm_restart';SAME=ROOT/'experiments/2026-10-31_same_month_evaluation'
sys.path.insert(0,str(OLD))
from data import canonical,contains,exact_keys,read_split,digest
COHORTS={'google_included20':SAME/'google_included20','non_google13':SAME/'non_google13','google_only20':SAME}
MONTHS=['202501','202504','202505'];MODELS=[f'M{i}'for i in range(6)];SEEDS=list(range(201,206))
def dump(p,o):p.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def csvout(p,rr):
    if not rr:return
    with p.open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rr[0]));w.writeheader();w.writerows(rr)
def auc(a,b):
    r=rankdata(np.r_[a,b]);return float((r[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b)))
def main():
    started=time.perf_counter();man=json.loads((HERE/'manifest.json').read_text());assert man['completed']
    meta=np.load(HERE/'meta.npy',mmap_mode='r');features=np.load(HERE/'features.npy',mmap_mode='r');cache=np.load(HERE/'cache_rows.npy',mmap_mode='r')
    ppi=np.load(ROOT/'experiments/2026-10-28_data_audit/ppi.npy',mmap_mode='r');F={s:i for i,s in enumerate(man['features'])}
    classes={int(k):v for k,v in man['services'].items()};cfg=json.loads((OLD/'config.json').read_text())
    idorder=np.argsort(meta['id']);sortedids=meta['id'][idorder]
    def locate(ids):
        j=np.searchsorted(sortedids,ids);assert np.all(j<len(sortedids)) and np.array_equal(sortedids[j],ids)
        return idorder[j]
    census=[];positions=[];groups={}
    for mo,month in enumerate(man['months']):
        for c,service in classes.items():
            ii=np.flatnonzero((meta['month']==mo)&(meta['app']==c));groups[service,month]=ii
            if not len(ii):continue
            z=features[ii];q=np.quantile(z,[.1,.5,.9],axis=0)
            for k,name in enumerate(man['features']):
                census.append(dict(service=service,month=month,n=len(ii),feature=name,p10=float(q[0,k]),median=float(q[1,k]),p90=float(q[2,k]),mean=float(z[:,k].mean(dtype='float64'))))
            x=ppi[cache[ii]];valid=x[:,:,1]!=0
            for packet in range(30):
                ok=valid[:,packet];n=int(ok.sum())
                if not n:continue
                a=x[ok,packet]
                positions.append(dict(service=service,month=month,packet=packet+1,support=n,
                    size_median=float(np.median(a[:,2])),size_p10=float(np.quantile(a[:,2],.1)),size_p90=float(np.quantile(a[:,2],.9)),
                    ipt_median_ms=float(np.median(a[:,0])),ipt_p90_ms=float(np.quantile(a[:,0],.9)),reverse_fraction=float((a[:,1]==-1).mean())))
        print(json.dumps(dict(stage='census',month=month,seconds=round(time.perf_counter()-started,1))),flush=True)
    csvout(HERE/'census.csv',census);csvout(HERE/'packet_positions.csv',positions)
    shifts=[]
    # KS magnitude is descriptive; no p-value claim from millions of correlated records.
    for service in classes.values():
        jan=features[groups[service,'202501']]
        for month in ['202504','202505']:
            later=features[groups[service,month]]
            for k,name in enumerate(man['features']):
                shifts.append(dict(service=service,month=month,feature=name,jan_n=len(jan),later_n=len(later),
                    ks=float(ks_2samp(jan[:,k],later[:,k],method='asymp').statistic),jan_median=float(np.median(jan[:,k])),later_median=float(np.median(later[:,k]))))
    csvout(HERE/'monthly_shift.csv',shifts)
    confusion=[];performance=[];strata=[];errorfeatures=[];cases=[];overlaps=[];transfers=[];sources={}
    evaldir=HERE/'evaluation_joins';evaldir.mkdir(exist_ok=True)
    for cohort,folder in COHORTS.items():
        result=json.loads((folder/'results.json').read_text());pr=json.loads((folder/'protocol.json').read_text())
        assert result['completed'] and result['protocol_sha256']==digest(folder/'protocol.json')
        sources[str((folder/'results.json').relative_to(ROOT))]=digest(folder/'results.json')
        cs=pr['classes'];codes=cfg['cohorts'][cohort]['codes'];C=len(cs)
        refs=[read_split(cohort,f'main_seed{s}',200)for s in SEEDS]
        refs += [read_split(co,sp)for co in COHORTS for sp in ['development_seed101','development_seed102','validation']]
        exkeys=np.unique(np.concatenate([exact_keys(r['X'])for r in refs]));exids=np.unique(np.concatenate([r['id']for r in refs]));del refs
        for month in MONTHS:
            if month=='202501':
                d=dict(np.load(folder/'january_holdout.npz'));keep=np.ones(len(d['id']),bool)
            else:
                d=read_split(cohort,f'evaluation_{month}');keep=~(contains(exact_keys(d['X']),exkeys)|np.isin(d['id'],exids))
            y=d['y'][keep];ids=d['id'][keep];ii=locate(ids);z=features[ii];n=len(ids)
            predictions=np.empty((6,5,n),dtype='u1')
            for mi,model in enumerate(MODELS):
                for si,seed in enumerate(SEEDS):
                    rec=next(r for r in result['records']if(r['model'],r['seed'],r['month'],r['group'])==(model,seed,month,'nonoverlap'))
                    p=dict(np.load(ROOT/rec['source_prediction']));assert np.array_equal(p['id'],d['id'])and np.array_equal(p['y'],d['y'])
                    preds=p['predicted_label'][keep];predictions[mi,si]=preds
                    cm=np.bincount(y*C+preds,minlength=C*C).reshape(C,C)
                    assert np.array_equal(cm,np.asarray(rec['uniform']['confusion']))
            correct=predictions==y[None,None,:]
            np.savez_compressed(evaldir/f'{cohort}_{month}.npz',id=ids,y=y,feature_row=ii,predictions=predictions)
            for label,service in enumerate(cs):
                mask=y==label;nn=int(mask.sum());assert nn>0
                for mi,model in enumerate(MODELS):
                    recalls=correct[mi,:,mask].mean(0) # boolean advanced index -> [n,seed]
                    assert recalls.shape==(5,)
                    performance.append(dict(cohort=cohort,service=service,month=month,model=model,n=nn,recall=float(recalls.mean()),sd=float(recalls.std(ddof=1))))
                    pc=np.bincount(predictions[mi,:,mask].ravel(),minlength=C)/(5*nn)
                    for target in np.argsort(-pc):
                        if target!=label and pc[target]>0:
                            confusion.append(dict(cohort=cohort,service=service,month=month,model=model,target=cs[target],fraction=float(pc[target]),n=nn))
                    if mi not in [2,3,5]:continue
                    for lo,hi in [(1,5),(6,10),(11,20),(21,29),(30,30)]:
                        s=mask&(z[:,0]>=lo)&(z[:,0]<=hi);support=int(s.sum())
                        if support:
                            v=correct[mi][:,s].mean(1);strata.append(dict(cohort=cohort,service=service,month=month,model=model,length=f'{lo}-{hi}',n=support,recall=float(v.mean()),sd=float(v.std(ddof=1))))
                tc=correct[2][:,mask];sc=correct[5][:,mask]
                transfers.append(dict(cohort=cohort,service=service,month=month,n=nn,teacher_correct_student_wrong=float((tc&~sc).mean()),
                    both_wrong=float((~tc&~sc).mean()),student_correct_teacher_wrong=float((~tc&sc).mean()),both_correct=float((tc&sc).mean()),
                    same_wrong=float(((predictions[2][:,mask]==predictions[5][:,mask])&~tc&~sc).mean())))
                # Error associations for seed201 only; do not treat as causation.
                if month in ['202501','202504']:
                    for mi in [2,5]:
                        good=mask&correct[mi,0];bad=mask&~correct[mi,0]
                        if min(good.sum(),bad.sum())>=20:
                            for k in list(range(33)):
                                aa=z[good,k];bb=z[bad,k]
                                errorfeatures.append(dict(cohort=cohort,service=service,month=month,model=MODELS[mi],feature=man['features'][k],good_n=len(aa),bad_n=len(bb),good_median=float(np.median(aa)),bad_median=float(np.median(bb)),ks=float(ks_2samp(aa,bb,method='asymp').statistic)))
                    # One main cohort per service to avoid confusing different label universes.
                    primary='google_only20'if service.startswith(('google-','firebase-'))or service=='youtube'else 'non_google13'
                    if cohort==primary:
                        categories={'both_correct':correct[2,0]&correct[5,0], 'teacher_only':correct[2,0]&~correct[5,0], 'both_wrong':~correct[2,0]&~correct[5,0]}
                        for cat,cc in categories.items():
                            candidates=np.flatnonzero(mask&cc)
                            if not len(candidates):continue
                            # Fixed RNG selection, never pick visually pleasing/confident extremes.
                            rng=np.random.default_rng(20261101+codes[label]*100+int(month[-2:])*10+list(categories).index(cat))
                            j=int(rng.choice(candidates));raw=ppi[cache[ii[j]]];length=int((raw[:,1]!=0).sum())
                            cases.append(dict(cohort=cohort,service=service,month=month,category=cat,category_support=len(candidates),source_id=int(ids[j]),
                                M2=cs[int(predictions[2,0,j])],M5=cs[int(predictions[5,0,j])],seed=201,
                                features={name:float(z[j,k])for k,name in enumerate(man['features'][:33])},packets=raw[:length].astype(int).tolist()))
            print(json.dumps(dict(stage='prediction_join',cohort=cohort,month=month,n=n,seconds=round(time.perf_counter()-started,1))),flush=True)
        # True cross-label exact equality, on all raw rows in each month for actual final labels.
        for month in MONTHS:
            rows=np.concatenate([groups[s,month]for s in cs]);labels=np.concatenate([np.full(len(groups[s,month]),j,dtype='i4')for j,s in enumerate(cs)])
            xx=canonical(ppi[cache[rows]].transpose(0,2,1))
            for k in [5,30]:
                v=np.ascontiguousarray(xx[:,:,:k]).reshape(len(xx),3*k).view(f'V{12*k}').ravel()
                _,inverse,counts=np.unique(v,return_inverse=True,return_counts=True)
                low=np.full(len(counts),C,dtype='i4');high=np.full(len(counts),-1,dtype='i4');np.minimum.at(low,inverse,labels);np.maximum.at(high,inverse,labels)
                bad=low!=high
                for j,s in enumerate(cs):
                    m=labels==j;overlaps.append(dict(cohort=cohort,service=s,month=month,prefix=k,n=int(m.sum()),conflicting_fraction=float(bad[inverse[m]].mean())))
    for fn,rr in [('performance.csv',performance),('confusion.csv',confusion),('length_strata.csv',strata),('error_associations.csv',errorfeatures),('teacher_student_cases.csv',transfers),('exact_conflicts.csv',overlaps)]:csvout(HERE/fn,rr)
    dump(HERE/'examples.json',cases)
    pair_probes(confusion,cfg,classes,groups,features,man)
    dump(HERE/'analysis_status.json',dict(completed=True,elapsed_seconds=time.perf_counter()-started,service_count=33,
        census_rows=len(census),case_count=len(cases),prediction_confusion_matches=270,source_results=sources,
        caveats=['Post-hoc descriptive analysis; no held-out model improvement claim.','Raw census includes repeated patterns; nonoverlap evaluation is separate.',
                 'Feature AUC selects a single rank feature on January at most2000/class; correlations, multiplicity and cohort context remain.',
                 'Per-flow input perturbations/architecture evidence do not prove causality; controlled retraining is still needed.']))
    print(json.dumps(dict(done=True,seconds=time.perf_counter()-started,examples=len(cases))),flush=True)

def pair_probes(confusion,cfg,classes,groups,features,man):
    # Top April student confusions, probed using univariate feature ranks. Descriptive only.
    pairs={}
    for cohort in COHORTS:
        for s in cfg['cohorts'][cohort]['classes']:
            rr=[r for r in confusion if(r['cohort'],r['month'],r['model'],r['service'])==(cohort,'202504','M5',s)]
            if rr:
                top=max(rr,key=lambda r:float(r['fraction']));key=tuple(sorted((s,top['target'])));pairs[key]=True
    assert len(pairs)>0
    probes=[];sampled={}
    for s in classes.values():
        for mo in MONTHS:
            ix=groups[s,mo];rng=np.random.default_rng(20261101);ix=ix[rng.permutation(len(ix))[:2000]];sampled[s,mo]=features[ix]
    for (s,t)in pairs:
        ja,jb=sampled[s,'202501'],sampled[t,'202501']
        candidates=list(range(19))+list(range(21,26))+list(range(35,len(man['features'])))
        aa=[auc(ja[:,k],jb[:,k])for k in candidates]
        for category,kk in [('PPI',list(range(19))),('full_flow',list(range(21,26))+list(range(35,len(man['features']))))]:
            k=max(kk,key=lambda k:abs(aa[candidates.index(k)]-.5));direction=1 if aa[candidates.index(k)]>=.5 else -1
            for month in MONTHS:
                a,b=sampled[s,month],sampled[t,month];v=auc(a[:,k],b[:,k]);v=v if direction==1 else 1-v
                probes.append(dict(service=s,target=t,feature_group=category,feature=man['features'][k],month=month,n_a=len(a),n_b=len(b),oriented_auc=v,
                                   direction=direction,median_a=float(np.median(a[:,k])),median_b=float(np.median(b[:,k]))))
    csvout(HERE/'pair_feature_probes.csv',probes)
    dump(HERE/'pair_probe_status.json',dict(completed=True,pairs=len(pairs),rows=len(probes),sample_cap_per_service=2000))

if __name__=='__main__':
    if '--pairs-only' in sys.argv:
        man=json.loads((HERE/'manifest.json').read_text());meta=np.load(HERE/'meta.npy',mmap_mode='r');features=np.load(HERE/'features.npy',mmap_mode='r')
        classes={int(k):v for k,v in man['services'].items()};groups={(s,mo):np.flatnonzero((meta['app']==c)&(meta['month']==man['months'].index(mo)))for c,s in classes.items()for mo in MONTHS}
        cfg=json.loads((OLD/'config.json').read_text());confusion=list(csv.DictReader((HERE/'confusion.csv').open(encoding='utf-8-sig')))
        pair_probes(confusion,cfg,classes,groups,features,man)
    else:main()

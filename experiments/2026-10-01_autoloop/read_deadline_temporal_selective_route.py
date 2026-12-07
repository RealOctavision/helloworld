"""Three validation-fixed handoff budgets, reusing the frozen entropy gate study."""
import argparse,csv,statistics
from pathlib import Path
import numpy as np
import runner
from read_deadline_temporal_existing_gate import LOCAL,ROOT,READ,SHA,read_npz,accepted_flips

QUANTILES=[.3,.5,.7]


def route(old,new,score,accept_threshold,handoff_threshold):
    assert old.shape==new.shape==score.shape and score.ndim==1
    assert np.isfinite(score).all() and np.isfinite([accept_threshold,handoff_threshold]).all()
    assert handoff_threshold>=accept_threshold and (old>=0).all() and (new>=0).all()
    accepted=score>=accept_threshold
    handoff=accepted&(score<=handoff_threshold)
    pred=np.where(handoff,new,old)
    pred[~accepted]=-1
    assert np.array_equal(pred>=0,accepted)
    return pred,handoff,accepted


def main():
    out=ROOT/'deadline_temporal_selective_route_readout';out.mkdir(exist_ok=False)
    refpath=ROOT/'deadline_temporal_existing_gate_readout/summary.json'
    receipt=READ(LOCAL/'deadline_temporal_existing_gate_backup_manifest.json')
    assert SHA(refpath)==receipt['files'][str(refpath.relative_to(LOCAL))]['sha256']
    reference=READ(refpath);assert reference['status']=='stage_complete' and len(reference['rows'])==12
    runner.legacy.CLASSES=READ(ROOT/'evaluation/open_set_manifest.json')['classes']
    sources={str(refpath.relative_to(LOCAL)):SHA(refpath)};calibrations={}
    for name in ['runner.py','pilot_train.py']:
        assert SHA(LOCAL/name)==reference['plan']['source_sha256'][name]
        sources[name]=SHA(LOCAL/name)
    for seed in [42,43,44]:
        oldpath=ROOT/f'deadline500_entropy_control/seed{seed}/summary.json'
        vp=oldpath.parent/'validation_predictions.npz'
        for p in [oldpath,vp]:
            key=str(p.relative_to(LOCAL));assert SHA(p)==reference['plan']['source_sha256'][key];sources[key]=SHA(p)
        old=READ(oldpath);v=read_npz(vp);assert len(v['id'])==4000 and (v['y']>=0).all()
        threshold=old['calibration']['thresholds']['entropy']
        assert threshold==float(np.quantile(v['entropy'],.1,method='lower'))
        budgets=[]
        for q in QUANTILES:
            upper=float(np.quantile(v['entropy'],q,method='lower'))
            _,handoff,_=route(v['pred'],v['pred'],v['entropy'],threshold,upper)
            budgets.append(dict(quantile=q,handoff_threshold=upper,validation_handoff_fraction=float(handoff.mean()),validation_upper_ties=int((v['entropy']==upper).sum())))
        calibrations[seed]=dict(accept_threshold=threshold,temperature=old['calibration']['temperature'],budgets=budgets)
    plan=dict(seeds=[42,43,44],deadline_ms=500,candidate_conditions=36,new_neural_fits=0,new_scalar_fits=0,new_model_forwards=0,
        quantiles=QUANTILES,calibrations=calibrations,source_sha256=sources,reader_sha256=SHA(Path(__file__)),
        protocol='Original entropy >= frozenFebruaryq10 accepts. Of acceptedflows, entropy <= Februaryq30/q50/q70 uses temporalclass, others keeporiginalclass. Allthree budgets reported; inclusive deterministic thresholds; no evaluation-label tuning.',
        cost='1+handofffraction is flow-equivalent modelcalls, not measured latency. Fullcascade means handoff allacceptedrows. Bothmodelweights stillrequired.',
        limitations=['Adaptive alreadyobserved CESNET cohorts, not fresh externalvalidation.','Acceptedknown accuracy/F1 only; unknown flows nevercount ascorrectlyclassified. Rejection rates unchangedbyconstruction and outputmask checked.','Three seeds andequal-month averaging, no significance claim.','Known/outside/artificial50:50 handoff rates are cohort-specific; not a deployment mixture estimate.'])
    runner.atomic_json(out/'plan.json',plan);rows=[]
    for base in reference['rows']:
        seed=base['seed'];cohort=base['cohort'];paths=list(base['source_predictions']);assert len(paths)==2
        assert paths[0].startswith('deadline500_entropy_control/')
        for p,h in base['source_predictions'].items():assert SHA(ROOT/p)==h
        old,new=[read_npz(ROOT/p) for p in paths]
        assert all(np.array_equal(old[k],new[k]) for k in ['id','y'])
        y=old['y'];known=y>=0;assert len(y)==200000 and len(np.unique(old['id']))==len(y)
        threshold=calibrations[seed]['accept_threshold'];accepted=old['entropy']>=threshold;keep=known&accepted
        assert known.sum()==100000 and min(np.bincount(y[keep],minlength=20))>0
        assert float(accepted[known].mean())==base['variants']['original']['flat']['known_retention']
        assert float(accepted[~known].mean())==base['variants']['original']['group']['operating']['unknown_false_accept']
        variants={}
        configs=[('original',old['pred'],np.zeros(len(y),bool)),('hybrid',new['pred'],accepted)]
        candidates={}
        for budget in calibrations[seed]['budgets']:
            name=f"q{round(100*budget['quantile'])}";pred,handoff,mask=route(old['pred'],new['pred'],old['entropy'],threshold,budget['handoff_threshold'])
            assert np.array_equal(mask,accepted);configs.append((name,pred,handoff));candidates[name]=budget
        for name,pred,handoff in configs:
            metric=runner.metrics(y[keep],pred[keep])
            if name in ['original','hybrid']:assert metric==base['variants'][name]['accepted_known_metrics']
            known_rate=float(handoff[known].mean());outside_rate=float(handoff[~known].mean())
            flat=dict(accepted_accuracy_fixed=metric['accuracy'],accepted_macro_f1_fixed=metric['macro_f1'],known_retention=float(accepted[known].mean()),named_far_fixed=base['variants']['original']['flat']['named_far_fixed'],outside_far_fixed=float(accepted[~known].mean()),handoff_known=known_rate,handoff_unknown=outside_rate,handoff_artificial5050=float(handoff.mean()),model_calls_known=1+known_rate,model_calls_unknown=1+outside_rate,model_calls_artificial5050=1+float(handoff.mean()))
            variants[name]=dict(flat=flat,accepted_known_metrics=metric,accepted_flips=accepted_flips(y,old['pred'],pred,accepted))
            if name in candidates:
                variants[name]['calibration']=candidates[name]
                variants[name]['remaining_fullcascade_flips']=accepted_flips(y,pred,new['pred'],accepted)
                assert np.array_equal(pred[~accepted],np.full((~accepted).sum(),-1))
        rows.append(dict(seed=seed,cohort=cohort,source_predictions=base['source_predictions'],variants=variants,acceptance_unchanged=True))
        print('SELECTIVE_ROUTE_RESULT',seed,cohort,{k:round(100*(v['flat']['accepted_accuracy_fixed']-variants['original']['flat']['accepted_accuracy_fixed']),4) for k,v in variants.items()},flush=True)
    means=[];seed_means=[];paired=[]
    for period,cohorts in [('2025_MarchMay',['202503','202504','202505']),('2022_Week47',['QUIC22_Week47'])]:
        for model in ['original','q30','q50','q70','hybrid']:
            sm=[]
            for seed in [42,43,44]:
                group=[r['variants'][model]['flat'] for r in rows if r['seed']==seed and r['cohort'] in cohorts];assert len(group)==len(cohorts)
                item=dict(period=period,model=model,seed=seed,**{k:statistics.mean(g[k] for g in group) for k in group[0]});sm.append(item);seed_means.append(item)
            means.append(dict(period=period,model=model,**{k:statistics.mean(s[k] for s in sm) for k in group[0]}))
        for model in ['q30','q50','q70','hybrid']:
            for metric in ['accepted_accuracy_fixed','accepted_macro_f1_fixed']:
                gains=[]
                for seed in [42,43,44]:
                    a=next(s for s in seed_means if s['period']==period and s['model']==model and s['seed']==seed)
                    b=next(s for s in seed_means if s['period']==period and s['model']=='original' and s['seed']==seed);gains.append(100*(a[metric]-b[metric]))
                paired.append(dict(period=period,model=model,metric=metric,mean_gain_pp=statistics.mean(gains),seed42_gain_pp=gains[0],seed43_gain_pp=gains[1],seed44_gain_pp=gains[2]))
    assert len(rows)==12 and len(means)==10 and len(seed_means)==30 and len(paired)==16
    runner.atomic_json(out/'summary.json',dict(status='stage_complete',plan=plan,rows=rows,means=means,seed_means=seed_means,paired=paired))
    for name,data in [('means.csv',means),('seed_means.csv',seed_means),('paired.csv',paired)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    print('SELECTIVE_ROUTE_COMPLETE',36,flush=True)


def self_check():
    old=np.array([0,1,2,3,4,5]);new=old+1;score=np.array([.1,.2,.4,.4,.6,.9])
    pred,handoff,accepted=route(old,new,score,.2,.4)
    assert pred.tolist()==[-1,2,3,4,4,5] and handoff.tolist()==[False,True,True,True,False,False]
    assert np.array_equal(pred>=0,accepted)
    assert (route(old,new,score,.95,1.)[0]==-1).all()
    assert np.array_equal(route(old,new,score,0.,1.)[0],new)
    y=np.array([0,1,2,-1,4,5]);flip=accepted_flips(y,old,pred,accepted)
    assert flip['old_right_new_wrong']==2 and flip['net_correct']==-2
    print('PASS: inclusive ties, rejected sentinel, conditional handoff, endpoints, unknown exclusion')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-check',action='store_true');a=p.parse_args();self_check() if a.self_check else main()

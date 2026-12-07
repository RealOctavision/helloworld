import itertools
from w47_utils import *

def ratio(a,b):return float(a/b) if b else ''

def metrics(y,pr,labels):
    n=len(labels)
    assert len(y)>0 and min(y)>=0 and max(pr)<n
    conf=np.bincount(y*n+pr,minlength=n*n).reshape(n,n)
    supp=conf.sum(1);alert=conf.sum(0);tp=conf.diagonal();obs=supp>0
    row=conf/np.maximum(1,supp[:,None])
    udiag=row.diagonal();uden=row.sum(1)+row.sum(0)
    f=np.divide(2*tp,supp+alert,out=np.zeros(n,'f8'),where=(supp+alert)>0)
    uf=np.divide(2*udiag,uden,out=np.zeros(n,'f8'),where=uden>0)
    agg=dict(n=int(len(y)),observed_classes=int(obs.sum()),output_classes=n,correct=int(tp.sum()),
        sample_macro_f1=float(f[obs].mean()),service_uniform_macro_f1=float(uf[obs].mean()),sample_accuracy=float(tp.sum()/len(y)),
        min_observed_support=int(supp[obs].min()),classes_under_10=int(((supp<10)&obs).sum()),alerts_for_absent_truth=int(alert[~obs].sum()))
    svc=[dict(service=label,truth=int(supp[i]),alerts=int(alert[i]),tp=int(tp[i]),fp=int(alert[i]-tp[i]),fn=int(supp[i]-tp[i]),
        precision=ratio(tp[i],alert[i]),recall=ratio(tp[i],supp[i]),f1=float(f[i]) if obs[i] else '',
        service_uniform_f1=float(uf[i]) if obs[i] else '') for i,label in enumerate(labels)]
    return agg,svc,conf

def main():
    ss=[];services=[];hm=[];hs=[];days=[];cms={};pair=[];unsupported=[]
    obj=load(HERE/'design.json')
    assert obj['design_sha256']==sha(HERE/'design.npz') and load(HERE/'exposure.json')['mask_sha256']==sha(HERE/'masks.npz')
    s=load(VINTAGE/'policy.json');lut={v:k for k,v in s['app_codes'].items()}
    with np.load(HERE/'design.npz') as d:
        ids=d['id'];day=d['day'];prior=d['known'];elig=d['deployable'];y20=d['y20'];y53=d['y53']
        source_names=np.array([lut[int(a)] for a in d['app']],dtype='U48')
    with np.load(HERE/'masks.npz') as z:
        np.testing.assert_equal(ids,z['id']);strict=z['strict']
    cov=[]
    for view,mask in [('deployable',elig),('strict',strict)]:
        for stratum,g in [('both',np.ones(len(ids),bool)),('old_known20',prior),('old_outside',~prior)]:
            keep=mask&g;known=keep&(y53>=0);mix=keep&(y20>=0)
            cov.append(dict(view=view,stratum=stratum,eligible=int(keep.sum()),mixed_mapped=int(mix.sum()),
                mixed_classes=len(np.unique(y20[mix])),mapped53=int(known.sum()),classes53=len(np.unique(y53[known])),
                unmapped53=int((keep&(y53<0)).sum()),source_label_count=len(np.unique(source_names[keep])),hang_truth=int((keep&(source_names=='google-hangouts')).sum())))
    probabilities={}
    for role,seed in itertools.chain(itertools.product(['champion','expanded_KD'],[301,302]),itertools.product(['fusion','student447'],[501,502])):
        p=HERE/f'pred_{role}_{seed}.npz'
        rec=load(p.with_suffix('.json'));assert sha(p)==rec['sha256'] and rec['freeze']==sha(HERE/'lock.json')
        task=rec['task'];labs=names(task);yy=y20 if task=='mixed20' else y53
        with np.load(p) as z:
            ix=z['rows'];np.testing.assert_equal(z['id'],ids[ix])
            np.testing.assert_equal(ix,np.flatnonzero(elig&((yy>=0) if task=='mixed20' else True)))
            for oper in ['raw','natural'] if task=='mixed20' else ['raw']:
                pr=np.full(len(ids),-1,'i2');pr[ix]=z[oper]
                probabilities[role,seed,oper]=pr
                base=dict(task=task,role=role,seed=seed,operating=oper)
                for view,mask in [('deployable',elig),('strict',strict)]:
                    for group,g in [('both',np.ones(len(ids),bool)),('old_known20',prior),('old_outside',~prior)]:
                        key=dict(**base,view=view,stratum=group);keep=mask&g&(yy>=0)
                        a,b,c=metrics(yy[keep],pr[keep],labs)
                        ss.append(dict(**key,**a));services.extend(dict(**key,**v) for v in b)
                        cms[f'{role}_{seed}_{oper}_{view}_{group}']=c
                        if task=='all53':
                            h=labs.index('google-hangouts');every=mask&g
                            truth=source_names=='google-hangouts';alarm=pr==h
                            tp=int((keep&truth&alarm).sum());all_alarm=int((every&alarm).sum());mapped_alarm=int((keep&alarm).sum())
                            tp_truth=int((keep&truth).sum());unknown=int((every&alarm&(yy<0)).sum())
                            hm.append(dict(**key,source_n=int(every.sum()),mapped_n=int(keep.sum()),hang_truth=tp_truth,tp=tp,
                                mapped_alerts=mapped_alarm,unmapped_w47_alerts=unknown,all_alerts=all_alarm,
                                fp_mapped=mapped_alarm-tp,fp_all_w47_tags=all_alarm-tp,fn=tp_truth-tp,
                                ppv_mapped=ratio(tp,mapped_alarm),ppv_all_w47_tags=ratio(tp,all_alarm),recall=ratio(tp,tp_truth)))
                            if group=='both':
                                unseen=every&(yy<0)
                                for raw_name in np.unique(source_names[unseen]):
                                    predictions,counts=np.unique(pr[unseen&(source_names==raw_name)],return_counts=True)
                                    unsupported.extend(dict(**key,unmapped_w47_name=str(raw_name),predicted_ext25_service=labs[int(i)],
                                        forced_alerts=int(n)) for i,n in zip(predictions,counts))
                            vals,cts=np.unique(source_names[every&alarm],return_counts=True)
                            hs.extend(dict(**key,source_service=str(v),mapped_to_ext53=v in labs,hang_alerts=int(k)) for v,k in zip(vals,cts))
                        if view=='strict' and group=='both':
                            for t in np.unique(day):
                                for subset,part in [('day',day==t),('leave_one_day_out',day!=t)]:
                                    k=keep&part
                                    a,_,_=metrics(yy[k],pr[k],labs)
                                    days.append(dict(**key,day=int(t),subset=subset,**a))
    for t in ['mixed20','all53']:
        y=y20 if t=='mixed20' else y53;labs=names(t)
        roles=['champion','expanded_KD'] if t=='mixed20' else ['fusion','student447']
        seeds=[301,302] if t=='mixed20' else [501,502]
        for a in seeds:
            for op in (['raw','natural'] if t=='mixed20' else ['raw']):
                keep=strict&(y>=0)
                p1=probabilities[roles[0],a,op][keep];p2=probabilities[roles[1],a,op][keep];yy=y[keep]
                vals=[metrics(yy,p,labs)[0] for p in [p1,p2]]
                pair.append(dict(task=t,seed=a,operating=op,n=int(keep.sum()),teacher_only_correct=int(((p1==yy)&(p2!=yy)).sum()),
                    student_only_correct=int(((p1!=yy)&(p2==yy)).sum()),agreement=float(np.mean(p1==p2)),
                    gap_teacher_minus_student_sample_macro_pp=100*(vals[0]['sample_macro_f1']-vals[1]['sample_macro_f1']),
                    gap_teacher_minus_student_uniform_pp=100*(vals[0]['service_uniform_macro_f1']-vals[1]['service_uniform_macro_f1'])))
    for name,rows in [('summary',ss),('services',services),('hangouts',hm),('hangouts_origins',hs),('days',days),('cohort_coverage',cov),('paired_models',pair),('unsupported_53_outputs',unsupported)]:
        table(HERE/f'{name}.csv',rows)
    save(HERE/'confusion.npz',**cms)
    dump(HERE/'score_receipt.json',dict(score_rows=len(ss),service_rows=len(services),day_rows=len(days),h_rows=len(hm),
        files={f:sha(HERE/f) for f in ['summary.csv','services.csv','hangouts.csv','hangouts_origins.csv','days.csv','cohort_coverage.csv','paired_models.csv','confusion.npz','unsupported_53_outputs.csv','lock.json','masks.npz']},
        metric='Unweighted after fixed sampler and exclusions, averaged only across nonempty actual classes; all predictions retained. No inverse inclusion or population estimates.'))
    print('Scored',len(ss),len(services),len(days),flush=True)

if __name__=='__main__':main()

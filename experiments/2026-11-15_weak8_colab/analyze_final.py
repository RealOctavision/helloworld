"""Local analysis of frozen predictions; no learning or threshold changes."""
from pathlib import Path
import numpy as np,json,csv
H=Path(__file__).resolve().parent;P=H.parent/'2026-11-15_target90_colab';C=53
classes=json.loads((H/'assets/classes_manifest.json').read_text())['classes']
weak=[49,20,9,30,13,45,10,8];google=[i for i,c in enumerate(classes) if c.startswith('google-') or c in ['youtube','firebase-crashlytics','chrome-remotedesktop']]
def f1(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1);den=cm.sum(-1)+cm.sum(-2)
    return np.divide(2*tp,den,out=np.zeros_like(tp,dtype='f8'),where=den>0)
def daycm(y,p,days):
    _,d=np.unique(days,return_inverse=True);n=d.max()+1
    return np.bincount(d.astype('i8')*C*C+y.astype('i8')*C+p,minlength=n*C*C).reshape(n,C,C)
def csvout(name,rows):
    with (H/name).open('w') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    frozen=json.loads((H/'frozen.json').read_text());overview=[];services=[];months=[];intervals=[];confusions=[]
    cohorts=['confirmation','natural_confirmation']
    if all((H/'evaluation/reference'/track/'metrics.json').exists() for track in frozen['models']):cohorts.append('reference')
    else:print('REFERENCE_NOT_RECOVERED: report completed fresh cohorts only',flush=True)
    for cohort in cohorts:
        data=P/'confirmation' if cohort=='reference' else H/'data'/cohort;y=np.load(data/'y.npy');day=np.load(data/'day.npy')
        for track,r in frozen['models'].items():
            folders={'new':H/'evaluation'/cohort/track,'legacy':P/'final_test/confirmation'/track if cohort=='reference' else H/'legacy'/cohort/track}
            metrics={};cms={}
            for version,folder in folders.items():
                result=json.loads((folder/'metrics.json').read_text());m=result['overall'];metrics[version]=m
                pred=np.load(folder/'predictions.npy');assert len(y)==len(pred)==m['rows'];cm=daycm(y,pred,day);assert np.array_equal(cm.sum(0),m['confusion']);cms[version]=cm
                raw=result.get('raw_macro_f1')
                if raw is None and (folder/'raw_metrics.json').exists():raw=json.loads((folder/'raw_metrics.json').read_text())['macro_f1']
                overview.append(dict(cohort=cohort,track=track,version=version,rows=len(y),macro_f1_pct=100*m['macro_f1'],accuracy_pct=100*m['accuracy'],weak8_f1_pct=float(100*np.mean(np.array(m['f1'])[weak])),google25_f1_in53_pct=float(100*np.mean(np.array(m['f1'])[google])),raw_macro_f1_pct=100*raw if raw is not None else '',selected_on_validation=frozen['deployment'][track]['source']==version,target90=m['macro_f1']>=.9))
                for month,mm in result['by_month'].items():months.append(dict(cohort=cohort,track=track,version=version,month=month,rows=mm['rows'],supported_classes=sum(v>0 for v in mm['support']),fixed53_macro_f1_pct=100*mm['macro_f1'],supported_macro_f1_pct=100*mm['supported_macro_f1'],accuracy_pct=100*mm['accuracy']))
                if track=='whole_flow_with_ipt':
                    aggregate=cm.sum(0)
                    for c in weak:
                        for direction,v in [('FN',aggregate[c].copy()),('FP',aggregate[:,c].copy())]:
                            v[c]=0
                            for j in np.argsort(-v)[:5]:
                                if v[j]:confusions.append(dict(cohort=cohort,version=version,service=classes[c],direction=direction,other=classes[j],count=int(v[j]),fraction_of_errors=float(v[j]/v.sum())))
            for c,s in enumerate(classes):
                a=metrics['legacy'];b=metrics['new']
                services.append(dict(cohort=cohort,track=track,service=s,support=b['support'][c],legacy_precision_pct=100*a['precision'][c],new_precision_pct=100*b['precision'][c],legacy_recall_pct=100*a['recall'][c],new_recall_pct=100*b['recall'][c],legacy_f1_pct=100*a['f1'][c],new_f1_pct=100*b['f1'][c],delta_pp=100*(b['f1'][c]-a['f1'][c])))
            n=len(cms['new']);rng=np.random.default_rng(20261115);w=rng.multinomial(n,np.full(n,1/n),size=1000).astype('f8')
            boot={k:f1((w@cm.reshape(n,-1).astype('f8')).reshape(-1,C,C)) for k,cm in cms.items()}
            for c in range(C):
                point=services[-C+c];assert point['service']==classes[c] and point['track']==track and point['cohort']==cohort
                delta_ci=np.quantile(100*(boot['new'][:,c]-boot['legacy'][:,c]),[.025,.975]);new_ci=np.quantile(100*boot['new'][:,c],[.025,.975])
                point.update(delta_low95_pp=float(delta_ci[0]),delta_high95_pp=float(delta_ci[1]),new_f1_low95_pct=float(new_ci[0]),new_f1_high95_pct=float(new_ci[1]))
            for group,ix in [('all53',list(range(53))),('weak8',weak)]:
                delta=100*(boot['new'][:,ix].mean(1)-boot['legacy'][:,ix].mean(1));ci=np.quantile(delta,[.025,.975]);new_ci=np.quantile(100*boot['new'][:,ix].mean(1),[.025,.975]);old_ci=np.quantile(100*boot['legacy'][:,ix].mean(1),[.025,.975])
                intervals.append(dict(cohort=cohort,track=track,group=group,delta_pp=float(100*(np.mean(np.array(metrics['new']['f1'])[ix])-np.mean(np.array(metrics['legacy']['f1'])[ix]))),low95_pp=float(ci[0]),high95_pp=float(ci[1]),new_low95_pct=float(new_ci[0]),new_high95_pct=float(new_ci[1]),legacy_low95_pct=float(old_ci[0]),legacy_high95_pct=float(old_ci[1]),days=n,replicates=1000,note='paired resampling of capture days; fixed models, excludes training-seed uncertainty'))
            print('ANALYZED',cohort,track,metrics['legacy']['macro_f1']*100,metrics['new']['macro_f1']*100,flush=True)
    for name,rows in [('overall_results.csv',overview),('service_results.csv',services),('month_results.csv',months),('weak8_after_confusions.csv',confusions)]:csvout(name,rows)
    (H/'uncertainty.json').write_text(json.dumps(intervals,indent=2)+'\n')
    print('FINAL_ANALYSIS_COMPLETE',flush=True)
if __name__=='__main__':main()

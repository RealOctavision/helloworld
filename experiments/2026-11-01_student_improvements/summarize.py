"""Paired seed summaries; report all interventions, not only winners."""
from pathlib import Path
import json,csv,sys
import numpy as np
from evaluate import metrics
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];DIAG=ROOT/'experiments/2026-11-01_flow_diagnosis'
def csvout(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    p=json.loads((HERE/'protocol.json').read_text());ev=json.loads((HERE/'evaluation/results.json').read_text());assert ev['completed']and len(ev['records'])==495
    new=ev['records'];old=[];fits=[];selections={}
    for co,c in p['cohorts'].items():
        selections[co]=json.loads((HERE/'recovered'/co/'kd_selection.json').read_text())
        for f in sorted((HERE/'recovered'/co).glob('*/metrics.json')):fits.append(json.loads(f.read_text()))
        for mo in ['202501','202504','202505']:
            d=np.load(DIAG/'evaluation_joins'/f'{co}_{mo}.npz')
            for mi in range(6):
                for si,seed in enumerate(p['seeds']):old.append(dict(cohort=co,month=mo,variant=f'original_M{mi}',kd=False,seed=seed,**metrics(d['y'],d['predictions'][mi,si],len(c['classes']))))
    allrows=new+old;groups={}
    for r in allrows:groups.setdefault((r['cohort'],r['month'],r['variant'],r['kd']),[]).append(r)
    summary=[];paired=[];services=[];motifs=[]
    fields=['macro_f1','uniform_macro_f1','balanced_accuracy','accuracy']
    for (co,mo,v,kd),rr in groups.items():
        assert len(rr)==5
        z=dict(cohort=co,month=mo,variant=v,kd=kd,n=rr[0]['n'])
        for field in fields:
            values=[r[field]for r in rr];z[field+'_mean']=float(np.mean(values));z[field+'_sd']=float(np.std(values,ddof=1))
        summary.append(z)
        if not v.startswith('original_'):
            for ref in ['baseline','original_M3','original_M5','original_M2']:
                base={r['seed']:r for r in groups[co,mo,ref,False]}
                for field in ['uniform_macro_f1','macro_f1','balanced_accuracy']:
                    delta=np.array([r[field]-base[r['seed']][field]for r in sorted(rr,key=lambda r:r['seed'])])*100
                    paired.append(dict(cohort=co,month=mo,variant=v,kd=kd,reference=ref,metric=field,mean_pp=float(delta.mean()),sd_pp=float(delta.std(ddof=1)),min_pp=float(delta.min()),max_pp=float(delta.max()),positive_seeds=int((delta>0).sum()),seed_differences_pp=delta.tolist()))
        for i,s in enumerate(p['cohorts'][co]['classes']):
            values=[r['recall'][i]for r in rr];services.append(dict(cohort=co,month=mo,variant=v,kd=kd,service=s,n=rr[0]['support'][i],recall_mean=float(np.mean(values)),recall_sd=float(np.std(values,ddof=1)),f1_mean=float(np.mean([r['per_class_f1'][i]for r in rr]))))
        if rr[0].get('motifs'):
            for mr in rr[0]['motifs']:
                values=[next(t['recall']for t in r['motifs']if(t['rule'],t['service'])==(mr['rule'],mr['service']))for r in rr]
                motifs.append(dict(cohort=co,month=mo,variant=v,kd=kd,rule=mr['rule'],service=mr['service'],n=mr['n'],recall_mean=float(np.mean(values)),recall_sd=float(np.std(values,ddof=1))))
    fitgroups={}
    for r in fits:fitgroups.setdefault((r['cohort'],r['variant'],r['kd']),[]).append(r)
    fit_summary=[]
    for (co,v,kd),rr in fitgroups.items():
        fit_summary.append(dict(cohort=co,variant=v,kd=kd,parameters=rr[0]['parameters'],epochs=rr[0]['epochs'],selected_epoch_mean=float(np.mean([r['selected_epoch']for r in rr])),
            validation_f1_mean=float(np.mean([r['validation']['macro_f1']for r in rr])),train_accuracy_mean=float(np.mean([r['training']['accuracy']for r in rr])),last_train_accuracy_mean=float(np.mean([r['last_training']['accuracy']for r in rr])),fit_seconds_sum=float(sum(r['elapsed_seconds']for r in rr))))
    for name,rows in [('monthly_summary.csv',summary),('paired_differences.csv',paired),('service_results.csv',services),('motif_results.csv',motifs),('training_summary.csv',fit_summary)]:csvout(HERE/name,rows)
    result=dict(completed=True,fits=len(fits),monthly_evaluations=len(new),baseline_reference_evaluations=len(old),summary=summary,paired_differences=paired,training=fit_summary,kd_selections=selections,
                limitations=p['limits']+[p['legacy_teacher_limitation']],validation_overlap_correction=p['validation_overlap_correction'])
    (HERE/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(dict(fits=len(fits),evaluations=len(new),selected={co:r['selected']for co,r in selections.items()})))
if __name__=='__main__':main()

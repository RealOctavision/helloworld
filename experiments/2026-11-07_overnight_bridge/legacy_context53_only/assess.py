"""Evaluate the single fixed pair over the same flows and paired UTC dates."""
import csv
import sys
import numpy as np
from packet_teacher import HERE, STUDY, ROOT, OLD, LEGACY, sha, read, write

sys.path.insert(0,str(OLD/'evaluation'))
import confirm
H=15
def csvout(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def equal_classes_metrics(cm):
    # Every row has total weight 1, regardless of the actual month's service prevalence.
    row=cm.sum(axis=-1,keepdims=True)
    b=np.divide(cm,row,out=np.zeros_like(cm),where=row>0)
    tp=b[...,H,H]; fp=b[..., :, H].sum(axis=-1)-tp
    predicted=tp+fp
    return np.stack([np.divide(tp,predicted,out=np.zeros_like(tp),where=predicted>0),
                     tp,fp*100000/b.sum(axis=(-2,-1))],axis=-1)
def run():
    receipt=read(HERE/'join_receipt.json')
    assert sha(HERE/'joined.npz')==receipt['joined_sha']
    input_path=STUDY/'unseen_april/s_202504.npz'
    assert sha(input_path)==receipt['s_april_sha']
    with np.load(input_path) as z:d={k:z[k] for k in ('id','y','day','weight')}
    with np.load(HERE/'joined.npz') as z:joined={k:z[k] for k in z.files}
    assert np.array_equal(d['id'],joined['id'])
    y,w,day=d['y'],d['weight'],d['day']
    names=read(STUDY/'unseen_april/sample.json')['names']; assert names[H]=='google-hangouts'
    rows=[]; services=[]; coverage=[]; intervals=[]
    daymap=confirm.uncertainty.draws_for(day,'april_s',202504)
    iv,draws=daymap
    extended_names=(*confirm.uncertainty.NAMES,'uniform_hang_precision','uniform_hang_recall','uniform_hang_fp_per_100k')
    points={};boot={}
    for n,mask in [('all',np.ones(len(y),bool)),('true_H',y==H),('true_google_www',y==1),
                   ('true_google_background',y==51),('true_youtube',y==14)]:
        wtot=w[mask].sum()
        row=dict(group=n,raw=int(mask.sum()),weighted=wtot)
        for key in ('known','has_h_history','veto'):
            yes=mask&joined[key]
            row[key+'_raw']=int(yes.sum());row[key+'_weighted']=w[yes].sum()
            row[key+'_weighted_percent']=100*w[yes].sum()/wtot
        coverage.append(row)
    for seed in (501,502):
        base=joined[f'base{seed}'];guard=joined[f'guard{seed}']
        moved=base!=guard
        assert np.all((~moved)|((base==H)&(guard!=H)&joined['veto']))
        for model,p in [('packet_1p5',base),('old_destination_veto',guard)]:
            point,_=confirm.metrics(y,p,w)
            cell=iv*53*53+y*53+p
            daycm=np.bincount(cell,weights=w,minlength=draws.shape[1]*53*53).reshape(draws.shape[1],-1)
            cm=daycm.sum(0).reshape(1,53,53)
            extra=equal_classes_metrics(cm)[0]
            original=[point[k] for k in confirm.uncertainty.NAMES]
            points[seed,model]=np.r_[original,extra]
            ref=confirm.uncertainty.resample(y,p,w,daymap,H,point)
            extra_boot=[]
            for i in range(0,len(draws),64):
                extra_boot.append(equal_classes_metrics((draws[i:i+64]@daycm).reshape(-1,53,53)))
            boot[seed,model]=np.column_stack([ref,np.concatenate(extra_boot)])
            t=(p==H)&(y==H); f=(p==H)&(y!=H); miss=(p!=H)&(y==H)
            row=dict(seed=seed,model=model,rows=len(y),weighted_total=w.sum(),days=len(np.unique(day)),
                     raw_tp=t.sum(),raw_fp=f.sum(),raw_fn=miss.sum(),raw_tn=(~(t|f|miss)).sum(),
                     weighted_tp=w[t].sum(),weighted_fp=w[f].sum(),weighted_fn=w[miss].sum(),
                     raw_removed_from_base=np.sum(base!=p),raw_removed_true=np.sum((base!=p)&(y==H)),
                     raw_veto_reassigned_to_correct_class=np.sum((base!=p)&(y==p)),
                     unknown_destination_h=int(((y==H)&~joined['known']).sum()),
                     unknown_destination_correct_h=int((t&~joined['known']).sum()))
            row.update(zip(extended_names,points[seed,model]));rows.append(row)
            for category,service in enumerate(names):
                if category==H:continue
                actual=y==category; fp=actual&(p==H)
                services.append(dict(seed=seed,model=model,source=service,raw_true=actual.sum(),
                                     raw_h_fp=fp.sum(),weighted_true=w[actual].sum(),weighted_h_fp=w[fp].sum(),
                                     h_fp_per100k_total=1e5*w[fp].sum()/w.sum(),
                                     h_fp_per100k_source=1e5*w[fp].sum()/w[actual].sum()))
    for seeds in [(501,),(502,),(501,502)]:
        diffs=np.mean([points[s,'old_destination_veto']-points[s,'packet_1p5'] for s in seeds],axis=0)
        paired=np.mean([boot[s,'old_destination_veto']-boot[s,'packet_1p5'] for s in seeds],axis=0)
        conf=np.quantile(paired,[.025,.975],axis=0)
        for metric,delta,low,high in zip(extended_names,diffs,*conf):
            scale=1 if 'per_100k' in metric else 100
            intervals.append(dict(seed='_'.join(map(str,seeds)),metric=metric,
                                  delta=delta*scale,lower95=low*scale,upper95=high*scale,
                                  units='alarms_per100k' if scale==1 else 'percentage_points',
                                  paired_utc_days=draws.shape[1],draws=len(draws)))
    csvout('scores.csv',rows);csvout('coverage.csv',coverage);csvout('fp_by_source.csv',services);csvout('paired_intervals.csv',intervals)
    write(HERE/'completion.json',dict(posthoc_readout=True,candidate_selection=False,rows=len(y),seeds=[501,502],
          sha_original_guard=receipt['gate_sha'],sha_cutoff_1p5=sha(OLD/'main_gate_selected.json'),
          primary_family_unedited=sha(STUDY/'review/final_family_lock.json')=='3df2cd08f49c814d610e4b85b8be85a382e4e11f708e977369f333e7f22ed5b3',
          programs={s:sha(HERE/s) for s in ['packet_teacher.py','context_join.py','assess.py']},
          outputs={s:sha(HERE/s) for s in ['ppi_s501.json','ppi_s502.json','join_receipt.json','scores.csv','coverage.csv','fp_by_source.csv','paired_intervals.csv']}))
    for r in rows:
        print(r['seed'],r['model'],r['raw_tp'],r['raw_fp'],r['raw_fn'],r['hang_precision'],r['hang_recall'],r['hang_fp_per_100k'],r['natural'],r['uniform'],flush=True)
if __name__=='__main__':
    run()

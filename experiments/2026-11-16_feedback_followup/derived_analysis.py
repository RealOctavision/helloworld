"""Reproduce grouping and monitoring metrics from the preserved historical predictions."""
from pathlib import Path
import numpy as np,json,csv
H=Path(__file__).resolve().parent;OLD=H.parent/'2026-11-15_weak8_colab'
fixed=json.loads((H/'fixed_prediction_analysis.json').read_text());classes=json.loads((OLD/'assets/classes_manifest.json').read_text())['classes']
grouping={};daily={};replay={};daily_rows=[]
for cohort in ['natural_confirmation','confirmation']:
 y=np.load(OLD/'data'/cohort/'y.npy');days=np.load(OLD/'data'/cohort/'day.npy');ud,di=np.unique(days,return_inverse=True);counts=np.bincount(di)
 truth=np.bincount(di*53+y,minlength=len(ud)*53).reshape(-1,53)/counts[:,None]
 group=np.array([fixed['cohorts'][cohort]['mapping'][c] for c in classes]);same=(group[:,None]==group[None,:])&~np.eye(53,dtype=bool)
 grouping[cohort]={};daily[cohort]={};pred={}
 for track,r in fixed['cohorts'][cohort]['aggregates'].items():
  p=pred[track]=np.load(OLD/'evaluation'/cohort/track/'predictions.npy');cm=np.array(r['fine']['confusion']);err=int(cm.sum()-np.trace(cm));within=int(cm[same].sum())
  grouping[cohort][track]=dict(all_errors=err,within_named_family_errors=within,within_family_fraction=within/err,coarse_classes=len(r['coarse']['support']),coarse_macro_f1=r['coarse']['macro_f1'])
  estimate=np.bincount(di*53+p,minlength=len(ud)*53).reshape(-1,53)/counts[:,None];tv=np.abs(estimate-truth).sum(1)/2
  daily[cohort][track]=dict(days=len(ud),p50=float(np.median(tv)),p95=float(np.quantile(tv,.95)),max=float(tv.max()),weighted_mean=float(np.average(tv,weights=counts)))
  daily_rows.extend([cohort,int(day),int(n),track,float(v)] for day,n,v in zip(ud,counts,tv))
 a=pred['first30_no_ipt'];b=pred['whole_flow_with_ipt'];ca=a==y;cb=b==y;agg=fixed['cohorts'][cohort]['aggregates']
 r=dict(rows=len(y),wrong_to_right=int((~ca&cb).sum()),right_to_wrong=int((ca&~cb).sum()),both_right=int((ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),initial_f1=agg['first30_no_ipt']['fine']['macro_f1'],final_f1=agg['whole_flow_with_ipt']['fine']['macro_f1'],initial_share_tv=agg['first30_no_ipt']['fine']['flow_share_total_variation'],final_share_tv=agg['whole_flow_with_ipt']['fine']['flow_share_total_variation']);r['net_correct']=r['wrong_to_right']-r['right_to_wrong'];replay[cohort]=r
def save(name,d):(H/name).write_text(json.dumps(d,indent=2))
save('ambiguity_followup.json',dict(scope='fixed predictions; background classes retained; name-based grouping does not establish error cause',results=grouping))
save('daily_flow_share.json',dict(scope='existing fixed predictions; daily flow proportion, no byte or user estimate',cohorts=daily))
save('replay_configuration_effect.json',dict(initial='first30_no_ipt',final='whole_flow_with_ipt',scope='fixed historical predictions of the actual replay configuration; differences include time information and model design',cohorts=replay))
with (H/'daily_flow_share.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['cohort','utc_day','flows','track','total_variation']);w.writerows(daily_rows)
print('DERIVED_ANALYSIS_COMPLETE')

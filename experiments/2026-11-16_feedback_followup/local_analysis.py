"""Reaggregate fixed predictions; no fitting or model selection."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
H=Path(__file__).resolve().parent;OLD=H.parent/'2026-11-15_weak8_colab'
C=53
classes=json.loads((OLD/'assets/classes_manifest.json').read_text())['classes']
def metrics(y,p,c=C):
    cm=np.bincount(y.astype('i8')*c+p,minlength=c*c).reshape(c,c)
    den=cm.sum(0)+cm.sum(1);f=np.divide(2*cm.diagonal(),den,out=np.zeros(c),where=den>0)
    return dict(rows=len(y),macro_f1=float(f.mean()),accuracy=float(np.trace(cm)/len(y)),f1=f.tolist(),support=cm.sum(1).tolist(),predicted=cm.sum(0).tolist(),confusion=cm.tolist())
out={'analysis':'fixed historical predictions; retrospective; no fitting','cohorts':{}}
for cohort in ['natural_confirmation','confirmation']:
    y=np.load(OLD/'data'/cohort/'y.npy');pred={t:np.load(OLD/'evaluation'/cohort/t/'predictions.npy') for t in ['first30_no_ipt','first30_with_ipt','whole_flow_no_ipt','whole_flow_with_ipt']}
    rows={}
    for arm in ['no_ipt','with_ipt']:
        a=pred['first30_'+arm];b=pred['whole_flow_'+arm];ca=a==y;cb=b==y
        rows[arm]=dict(initial=metrics(y,a),final=metrics(y,b),wrong_to_right=int((~ca&cb).sum()),right_to_wrong=int((ca&~cb).sum()),both_right=int((ca&cb).sum()),both_wrong=int((~ca&~cb).sum()),prediction_changed=int((a!=b).sum()))
    # Group mapping follows service family names; background groups stay separate.
    names=[]
    for s in classes:
        names.append('Google' if s.startswith('google-') and s!='google-background' or s=='youtube' else 'Meta' if s.startswith('facebook-') or s=='instagram' else s)
    groups=sorted(set(names));mapping=np.array([groups.index(x) for x in names]);coarse={}
    for track,p in pred.items():
        m=metrics(y,p);true=np.array(m['support'])/len(y);estimate=np.array(m['predicted'])/len(y)
        m['flow_share_total_variation']=float(np.abs(estimate-true).sum()/2)
        m['flow_share_max_abs_error']=float(np.abs(estimate-true).max())
        m['class_share_error']=(estimate-true).tolist()
        coarse[track]=dict(fine=m,coarse=metrics(mapping[y],mapping[p],len(groups)))
    out['cohorts'][cohort]=dict(stages=rows,groups=groups,mapping={s:n for s,n in zip(classes,names)},aggregates=coarse)
(H/'fixed_prediction_analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
with (H/'stage_transitions.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['cohort','arm','N','initial_f1','final_f1','wrong_to_right','right_to_wrong','net_correct','initial_share_TV','final_share_TV'])
    for c,d in out['cohorts'].items():
        for arm,r in d['stages'].items():
            row=[c,arm,r['initial']['rows'],r['initial']['macro_f1'],r['final']['macro_f1'],r['wrong_to_right'],r['right_to_wrong'],r['wrong_to_right']-r['right_to_wrong'],d['aggregates']['first30_'+arm]['fine']['flow_share_total_variation'],d['aggregates']['whole_flow_'+arm]['fine']['flow_share_total_variation']]
            w.writerow(row);print(row,flush=True)
print('LOCAL_ANALYSIS_COMPLETE',flush=True)

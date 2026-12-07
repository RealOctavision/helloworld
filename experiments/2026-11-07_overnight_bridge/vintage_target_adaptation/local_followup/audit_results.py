from pathlib import Path
import sys
K=Path(__file__).resolve().parent;sys.path.insert(0,str(K.parent))
from vintage_utils import *
from sklearn.metrics import f1_score,accuracy_score
import csv

def main():
    out=load(K/'scored.json')
    for f,v in out['outputs'].items():assert sha(K/f)==v
    with np.load(K/'target_rows.npz') as rs,np.load(W/'design.npz') as ds:
        ix=rs['row'];y=ds['y20'][ix];sup=np.bincount(y,minlength=20);w=1./sup[y];ixid=rs['id']
    full=list(csv.DictReader((K/'all.csv').open()));err=[];reach=[]
    with np.load(K/'controls.npz') as c,np.load(C/'middle_followup/w47_predictions.npz') as f:
        np.testing.assert_equal(ixid,c['id']);np.testing.assert_equal(ixid,f['id'])
        for row in full:
            key=f"{row['arm']}_s{row['seed']}";pred=c[key] if key in c else f[key]
            for metric,val in [('ordinary',f1_score(y,pred,average='macro')),('accuracy',accuracy_score(y,pred)),
                ('uniform',f1_score(y,pred,average='macro',sample_weight=w))]:
                err.append(abs(val-float(row[metric])))
        for sd in [301,302]:
            b=f[f'block_ce_s{sd}'];q=f[f'block_kd_s{sd}']
            for which in ['raw_teacher','residual_teacher']:
                t=c[f'{which}_s{sd}'];changes=b!=q
                for group,cond in [('all',np.ones(len(y),bool)),('teacher_correct',t==y),('teacher_wrong',t!=y)]:
                    mask=cond&changes
                    hB=b==y;hC=q==y
                    reach.append(dict(seed=sd,reference=which,teacher_state=group,total=int(cond.sum()),changed=int(mask.sum()),
                        C_moves_into_teacher=int((mask&(q==t)).sum()),C_moves_away_from_teacher=int((mask&(b==t)).sum()),
                        neither_matches_teacher=int((mask&(q!=t)&(b!=t)).sum()),C_corrects_B=int((mask&hC&~hB).sum()),
                        C_spoils_B=int((mask&~hC&hB).sum()),both_wrong=int((mask&~hC&~hB).sum())))
    assert len(err)==54 and max(err)<1e-11
    table(K/'kd_disagreement_posthoc.csv',reach)
    dump(K/'verification.json',dict(checked_metrics=54,max_absolute_difference=float(max(err)),
        package_sha=sha(K/'scored.json'),kd_disagreement_table=sha(K/'kd_disagreement_posthoc.csv'),
        posthoc_diagnostic='conditional descriptive counts only, no new inference, training, thresholds, rejection, or selection'))
    print('Independent sklearn cell agreement:',max(err))
if __name__=='__main__':main()

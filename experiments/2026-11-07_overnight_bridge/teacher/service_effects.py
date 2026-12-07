"""Per-service conditional P/R/F1 and weighed confusion changes for confirmed production arms."""
from pathlib import Path
import numpy as np
import csv
import matrix as m
import evaluate as ev
import extended as e


def main():
    out=m.HERE/'analysis';out.mkdir(exist_ok=True);classes=m.q.read(m.SRC/'data.json')['classes']
    pool=m.q.read(e.OUT/'pool_lock.json');rows=[];changes=[]
    for seed in m.SEEDS:
        counts=pool['fits'][str(seed)]['counts']
        for split in ev.SPLITS:
            path=e.OUT/f'pred_{split}_{seed}.npz'
            with np.load(path) as z:y=z['y'].astype('i8');w=z['weight'];ids=z['id'];p={k:z[k] for k in ('baseline','champion')}
            with np.load(m.HERE/'overlap'/f'{split}_matches.npz') as a:clean=~a['extended']
            cf=m.HERE.parent/'compact/audit'/f'{"S_May" if split=="MayS" else split}.npz'
            if cf.exists():
                with np.load(cf) as a:
                    np.testing.assert_array_equal(a['id'],ids);clean&=a['keep_union']
            for name,ok in [('full',np.ones(len(y),dtype=bool)),('common_filtered',clean)]:
                cm={k:ev.confusion(y[ok],v[ok],w[ok]) for k,v in p.items()}
                z={}
                for kind,a in cm.items():
                    support=a.sum(1);pred=a.sum(0)
                    uniform=np.divide(a,support[:,None],out=np.zeros_like(a),where=support[:,None]>0)
                    z[kind]={
                        'precision':np.divide(a.diagonal(),pred,out=np.zeros_like(pred),where=pred>0),
                        'recall':np.divide(a.diagonal(),support,out=np.zeros_like(support),where=support>0),
                        'f1':ev.metrics(a)['services'],'uniform_f1':ev.metrics(uniform)['services']}
                for i,lab in enumerate(classes):
                    st={k:sum(g[k] for g in counts if g['cls']==i) for k in ('old','new')}
                    row=dict(split=split,scope=name,seed=seed,service=lab,observed=int(np.sum(y[ok]==i)),
                             projected=float(cm['baseline'][i].sum()),old_fit=st['old'],extra_fit=st['new'])
                    for k in ('precision','recall','f1','uniform_f1'):
                        row[k+'_old']=float(z['baseline'][k][i]);row[k+'_new']=float(z['champion'][k][i])
                        row[k+'_delta_pp']=100*(row[k+'_new']-row[k+'_old'])
                    rows.append(row)
                    for j,target in enumerate(classes):
                        if j==i:continue
                        a=float(cm['baseline'][i,j]);b=float(cm['champion'][i,j])
                        changes.append(dict(split=split,scope=name,seed=seed,actual=lab,wrong_prediction=target,
                                            old_wrong=a,new_wrong=b,change=b-a))
    ev.csvwrite(out/'production_per_service.csv',rows);ev.csvwrite(out/'production_confusion_changes.csv',changes)
    m.q.dump(out/'service_receipt.json',dict(source=m.q.sha(e.OUT/'confirmation_receipt.json'),
             rows=len(rows),sha=m.q.sha(out/'production_per_service.csv'),confusion=m.q.sha(out/'production_confusion_changes.csv'),
             script=m.q.sha(Path(__file__))))


if __name__=='__main__':main()

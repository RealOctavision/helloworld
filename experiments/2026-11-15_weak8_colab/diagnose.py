"""Post-hoc diagnosis of the already reported model; no new test selection."""
from pathlib import Path
import numpy as np,json,csv
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'2026-11-15_target90_colab';OLD=HERE.parent/'2026-11-15_overnight53_local'
classes=json.loads((OLD/'data/manifest.json').read_text())['classes']
weak=['usercentrics','google-imasdk','google-drive','facebook-messenger','google-translate','joinhoney','google-docs','google-fonts']
d={k:np.load(PREV/'confirmation'/f'{k}.npy',mmap_mode='r') for k in ['X','y','month','flowstats37']}
y=d['y'];length=(d['X'][:,1]!=0).sum(1);records={};confusions=[];slices=[]
for arm in ['no_ipt','with_ipt']:
    folder=PREV/'final_test/confirmation'/f'whole_flow_{arm}'
    pred=np.load(folder/'predictions.npy');cm=np.bincount(y.astype('i8')*53+pred,minlength=53**2).reshape(53,53)
    m=json.loads((folder/'metrics.json').read_text())['overall'];records[arm]={}
    for name in weak:
        c=classes.index(name);a=y==c;correct=a&(pred==c);wrong=a&(pred!=c)
        record={k:float(m[k][c]) for k in ['precision','recall','f1']};record['support']=int(a.sum())
        for direction,v in [('FN',cm[c].copy()),('FP',cm[:,c].copy())]:
            v[c]=0;top=np.argsort(-v)[:8]
            record[direction]=[dict(service=classes[j],count=int(v[j]),error_fraction=float(v[j]/max(v.sum(),1)),true_support_fraction=float(v[j]/max(a.sum(),1))) for j in top if v[j]]
            for j in top:
                if v[j]:confusions.append(dict(arm=arm,service=name,direction=direction,other=classes[j],count=int(v[j]),fraction_of_errors=float(v[j]/v.sum())))
        record['observations']={}
        for label,sel in [('all',a),('correct',correct),('wrong',wrong)]:
            st=np.asarray(d['flowstats37'][sel]);xx=d['X'][sel];n=length[sel]
            record['observations'][label]=dict(rows=int(sel.sum()),median_packets=float(np.median(n)),at_most8_pct=float(100*(n<=8).mean()),full30_pct=float(100*(n==30).mean()),
              total_packets_median=float(np.median(st[:,2]+st[:,3])),bytes_median=float(np.median(st[:,:2].sum(1))),duration_median=float(np.median(st[:,20])),
              direction_changes_median=float(np.median(((xx[:,1,1:]!=xx[:,1,:-1])&(xx[:,1,1:]!=0)).sum(1))))
        for group,sel in [(f'length_{lo}_{hi}',(length>=lo)&(length<=hi)) for lo,hi in [(1,8),(9,16),(17,29),(30,30)]]+[(f'month_{month}',d['month']==month) for month in np.unique(d['month'])]:
            tp=int((correct&sel).sum());fn=int((wrong&sel).sum());fp=int(((pred==c)&~a&sel).sum())
            slices.append(dict(arm=arm,service=name,group=group,support=tp+fn,precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fn+fp,1)))
        records[arm][name]=record
for name,rows in [('confusions',confusions),('slices',slices)]:
    with (HERE/f'diagnostic_{name}.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(HERE/'diagnostic.json').write_text(json.dumps(records,indent=2)+'\n')
for name,r in records['with_ipt'].items():
    print(name,'P/R/F1',*[round(100*r[k],2) for k in ['precision','recall','f1']],'FN',[(v['service'],v['count']) for v in r['FN'][:3]],'FP',[(v['service'],v['count']) for v in r['FP'][:3]],'observations',r['observations'],flush=True)

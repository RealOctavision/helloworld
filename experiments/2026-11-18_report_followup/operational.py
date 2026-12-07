"""R04: summarize fixed predictions by traffic bytes and record duration."""
from pathlib import Path
import json, csv
import numpy as np

H = Path(__file__).resolve().parent
OLD = H.parent / '2026-11-15_weak8_colab'
C = 53

def metric(y, p, weight=None):
    cm = np.bincount(y.astype('i8') * C + p, weights=weight, minlength=C*C).reshape(C,C)
    den = cm.sum(0)+cm.sum(1)
    f = np.divide(2*cm.diagonal(), den, out=np.zeros(C), where=den>0)
    truth, predicted = cm.sum(1)/cm.sum(), cm.sum(0)/cm.sum()
    return dict(macro_f1=float(f.mean()), accuracy=float(np.trace(cm)/cm.sum()),
        total_variation=float(np.abs(truth-predicted).sum()/2),
        true_share=truth.tolist(), predicted_share=predicted.tolist(),
        max_abs_share_error=float(np.abs(truth-predicted).max()))

def run():
    data = OLD/'data/confirmation'
    y=np.load(data/'y.npy');s=np.load(data/'s.npy',mmap_mode='r')
    month=np.load(data/'month.npy');x=np.load(data/'X.npy',mmap_mode='r')
    names=json.loads((OLD/'assets/classes_manifest.json').read_text())['classes']
    weight=np.asarray(s[:,0],dtype='f8')+np.asarray(s[:,1],dtype='f8')
    duration=np.asarray(s[:,20],dtype='f8');length=(x[:,1]!=0).sum(1)
    quant=[.5,.9,.95,.99]
    results={'cohort':'historical M novel-pattern confirmation', 'rows':len(y),
        'bytes_source':'sum of stored float32 BYTES and BYTES_REV; source precision audited separately',
        'duration_unit':'seconds', 'duration_scope':'exported flow-record duration, not complete application connection or measured export delay',
        'total_bytes':float(weight.sum()),'models':{},'monthly':{},'duration_by_service':[]}
    preds={
        'initial':np.load(OLD/'evaluation/confirmation/first30_no_ipt/predictions.npy'),
        'final':np.load(OLD/'evaluation/confirmation/whole_flow_with_ipt/predictions.npy'),
        'previous_final':np.load(OLD/'legacy/confirmation/whole_flow_with_ipt/predictions.npy')}
    for name,p in preds.items():
        results['models'][name]={'flows':metric(y,p),'bytes':metric(y,p,weight)}
        results['monthly'][name]={str(m):{'flows':metric(y[month==m],p[month==m]),'bytes':metric(y[month==m],p[month==m],weight[month==m])} for m in np.unique(month)}
    for c,name in enumerate(names):
        k=y==c
        results['duration_by_service'].append(dict(service=name,n=int(k.sum()),
            duration_s_quantiles=dict(zip(map(str,quant),np.quantile(duration[k],quant).tolist())),
            fraction_over_1s=float(np.mean(duration[k]>1)),fraction_over_10s=float(np.mean(duration[k]>10)),
            fraction_over_60s=float(np.mean(duration[k]>60)),fraction_over_290s=float(np.mean(duration[k]>290)),
            fraction_at_least30_packets=float(np.mean(length[k]==30)),
            prefix_ms_quantiles=dict(zip(map(str,quant),np.quantile(np.asarray(x[k,0],dtype='f8').sum(1),quant).tolist()))))
    results['overall_duration_s_quantiles']=dict(zip(map(str,quant),np.quantile(duration,quant).tolist()))
    (H/'operational.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
    with (H/'byte_shares.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['service','true_bytes_share','initial_bytes_share','final_bytes_share','previous_bytes_share'])
        for c,name in enumerate(names):w.writerow([name,results['models']['initial']['bytes']['true_share'][c],*[results['models'][n]['bytes']['predicted_share'][c] for n in ['initial','final','previous_final']]])
    print(json.dumps({n:{k:{m:round(v*100,4) for m,v in r.items() if isinstance(v,float)} for k,r in v.items()} for n,v in results['models'].items()},indent=2),flush=True)
    print('R04_COMPLETE',len(y),results['overall_duration_s_quantiles'],flush=True)

if __name__=='__main__':run()

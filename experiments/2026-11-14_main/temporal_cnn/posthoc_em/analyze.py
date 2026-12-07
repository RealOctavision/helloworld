"""Compare fixed postprocessors on identical single-model FP32 outputs."""
from pathlib import Path
from datetime import date,timedelta
import csv,hashlib,json,sys,time
import numpy as np
H=Path(__file__).resolve().parent;C=H.parent;ROOT=C.parents[2]
sys.path.insert(0,str(ROOT/'experiments/2026-11-15_signature_groups'))
import adapt as A

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def cm(y,pred):return np.bincount(y*20+pred.astype(np.int64),minlength=400).reshape(20,20)

def score(matrix):
    t=np.diag(matrix).astype(float);s=matrix.sum(1);p=matrix.sum(0)
    ratio=lambda a,b:np.divide(a,b,out=np.zeros(20),where=b>0)
    f=ratio(2*t,s+p)
    return dict(n=int(s.sum()),macro_f1=float(f.mean()*100),accuracy=float(t.sum()/s.sum()*100),
        precision=(ratio(t,p)*100).tolist(),recall=(ratio(t,s)*100).tolist(),f1=(f*100).tolist(),
        support=s.tolist(),confusion=matrix.tolist())

def apply(p,g,day,alpha,iters):
    # No labels or scores are accepted by this prediction function.
    out={'unadapted':p.argmax(1).astype(np.int16)}
    out['global_month']=A.em_global(p,iters)[0].argmax(1).astype(np.int16)
    out['group_month']=A.em_group(p,g,alpha,iters).argmax(1).astype(np.int16)
    out['global_day']=np.empty(len(p),np.int16);out['group_day']=np.empty(len(p),np.int16)
    for d in np.unique(day):
        mask=day==d;local=np.unique(g[mask],return_inverse=True)[1]
        out['global_day'][mask]=A.em_global(p[mask],iters)[0].argmax(1)
        out['group_day'][mask]=A.em_group(p[mask],local,alpha,iters).argmax(1)
    return out

def main():
    p=json.loads((H/'protocol.json').read_text());manifest=json.loads((H/'metadata_manifest.json').read_text())
    infer=json.loads((H/'inference_verification.json').read_text());assert len(infer['models'])==4
    assert sha(Path(__file__).resolve())==p['code_hashes']['analyze.py']
    assert sha(Path(A.__file__))==p['input_hashes'][str(Path(A.__file__).relative_to(ROOT))]
    classes=json.loads((C/'protocol.json').read_text())['classes'];results=[];daily=[];groupstats={}
    (H/'predictions').mkdir(exist_ok=True)
    for month in p['months']:
        test=dict(np.load(C/f'tests/test_{month}.npz'));mp=H/f'metadata/{month}.npz';assert sha(mp)==manifest[month]['sha256']
        meta=dict(np.load(mp));assert np.array_equal(meta['id'],test['id']);g=A.groups(test['X'],meta['qp']);day=meta['day']
        n=np.bincount(g);groupstats[month]=dict(groups=len(n),flows=len(g),utc_day_bins=len(np.unique(day)),flows_in_groups_ge20=float(n[n>=20].sum()/len(g)))
        for arm in [p['primary_arm'],p['secondary_arm']]:
            for seed in p['seeds']:
                start=time.perf_counter();name=f'{arm}_s{seed}';lp=H/f'logits/{name}_{month}.npz'
                assert sha(lp)==infer['models'][name]['tests'][month]['sha256'];L=np.load(lp);assert np.array_equal(L['id'],test['id'])
                val=np.load(C/f'training/{name}/validation_predictions.npz')
                T=float(A.fit_temperature(val['logits'].astype(np.float64),val['y']))
                probs=A.softmax(L['logits'].astype(np.float64)/T)
                pred=apply(probs,g,day,p['alpha'],p['iters'])
                assert np.array_equal(pred['unadapted'],L['logits'].argmax(1))
                np.savez_compressed(H/f'predictions/{name}_{month}.npz',id=test['id'],**pred)
                full={method:score(cm(test['y'],pr)) for method,pr in pred.items()}
                unseen=test['common_size_dir_unseen'];secondary={method:score(cm(test['y'][unseen],pr[unseen])) for method,pr in pred.items()}
                old=np.load(C/f'evaluation/{name}_{month}_predictions.npz');old_f1=score(cm(test['y'],old['pred']))['macro_f1']
                for dayid in np.unique(day):
                    mask=day==dayid;dt=str(date(1970,1,1)+timedelta(days=int(dayid)))
                    for method,pr in pred.items():
                        m=score(cm(test['y'][mask],pr[mask]));daily.append(dict(month=month,date_utc=dt,arm=arm,seed=seed,method=method,
                            n=m['n'],classes_present=int((np.array(m['support'])>0).sum()),macro_f1=m['macro_f1'],accuracy=m['accuracy']))
                r=dict(month=month,arm=arm,seed=seed,temperature=T,seconds=time.perf_counter()-start,
                    unadapted_f1_difference_vs_original_cuda=full['unadapted']['macro_f1']-old_f1,full=full,common_size_dir_unseen=secondary)
                results.append(r);(H/'results.json').write_text(json.dumps(dict(status='running',results=results,groupstats=groupstats),indent=2)+'\n')
                print(name,month,'T',round(T,4),{k:round(v['macro_f1'],4) for k,v in full.items()},flush=True)
    for arm in [p['primary_arm'],p['secondary_arm']]:
        for seed in p['seeds']:
            selected=[r for r in results if r['arm']==arm and r['seed']==seed]
            r=dict(month='pooled',arm=arm,seed=seed)
            for subset in ['full','common_size_dir_unseen']:
                r[subset]={m:score(sum(np.array(x[subset][m]['confusion']) for x in selected)) for m in p['methods']}
            results.append(r)
    overall=[];perseed=[];services=[]
    for period in p['months']+['pooled']:
        for arm in [p['primary_arm'],p['secondary_arm']]:
            selected=[r for r in results if r['month']==period and r['arm']==arm]
            for subset in ['full','common_size_dir_unseen']:
                for method in p['methods']:
                    metrics=[r[subset][method] for r in selected]
                    overall.append(dict(period=period,arm=arm,subset=subset,method=method,n=metrics[0]['n'],
                        macro_f1=float(np.mean([r['macro_f1'] for r in metrics])),accuracy=float(np.mean([r['accuracy'] for r in metrics])),
                        delta_vs_unadapted=float(np.mean([r[subset][method]['macro_f1']-r[subset]['unadapted']['macro_f1'] for r in selected])),
                        seed_f1_min=min(r['macro_f1'] for r in metrics),seed_f1_max=max(r['macro_f1'] for r in metrics)))
                    for r in selected:perseed.append(dict(period=period,arm=arm,seed=r['seed'],subset=subset,method=method,macro_f1=r[subset][method]['macro_f1'],accuracy=r[subset][method]['accuracy']))
                    for i,cls in enumerate(classes):services.append(dict(period=period,arm=arm,subset=subset,method=method,service=cls,support=metrics[0]['support'][i],
                        precision=float(np.mean([r['precision'][i] for r in metrics])),recall=float(np.mean([r['recall'][i] for r in metrics])),f1=float(np.mean([r['f1'][i] for r in metrics]))))
    for name,rows in [('overall',overall),('per_seed',perseed),('services',services),('daily',daily)]:
        with (H/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for path,value in p['input_hashes'].items():assert sha(ROOT/path)==value,path
    (H/'results.json').write_text(json.dumps(dict(status='complete',original_inputs_unchanged=True,protocol_sha256=sha(H/'protocol.json'),results=results,groupstats=groupstats),indent=2)+'\n')
    print('ANALYSIS_COMPLETE',flush=True)

if __name__=='__main__':main()

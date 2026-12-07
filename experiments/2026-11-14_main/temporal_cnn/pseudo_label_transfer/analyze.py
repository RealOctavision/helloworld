"""Independently recount saved predictions; compare paired seeds without tuning."""
from pathlib import Path
import csv,hashlib,json
import numpy as np
H=Path(__file__).resolve().parent;C=H.parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def writecsv(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def count(y,pred):
    cm=np.bincount(y.astype(np.int64)*20+pred.astype(np.int64),minlength=400).reshape(20,20)
    tp=np.diag(cm).astype(float);s=cm.sum(1);pp=cm.sum(0)
    def div(a,b):return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    f1=div(2*tp,s+pp);precision=div(tp,pp);recall=div(tp,s)
    return dict(accuracy=float(tp.sum()/len(y)),macro_f1=float(f1.mean()),macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),f1=f1,precision=precision,recall=recall,support=s,confusion=cm)
def main():
    p=json.loads((H/'protocol.json').read_text());parent=json.loads((C/'protocol.json').read_text())
    r=json.loads((H/'evaluation/results.json').read_text());train=json.loads((H/'training/results.json').read_text())
    sel=json.loads((H/'training/selection.json').read_text())
    assert r['status']==train['status']=='complete' and len(r['results'])==6 and len(train['results'])==4
    assert r['protocol_sha256']==sel['protocol_sha256']==sha(H/'protocol.json') and r['selection_sha256']==sha(H/'training/selection.json')
    for name,v in p['code_hashes'].items():assert sha(H/name)==v,name
    for seed in [701,702]:assert sha(C/f'training/with_ipt_s{seed}/best.pt')==p['original_model_sha256'][str(seed)]
    test=dict(np.load(H/'tests/may.npz'));assert sha(C/'tests/test_202505.npz')==p['original_test_sha256']
    assert sha(H/'tests/may.npz')==json.loads((H/'tests/manifest.json').read_text())['sha256']
    meta=np.load(C/'posthoc_em/metadata/202505.npz');assert np.array_equal(meta['id'],test['id'])
    per=[];daily=[];service=[];verified=[];scores={};predictions={}
    for row in r['results']:
        seed,arm=row['seed'],row['arm'];name=f'{arm}_s{seed}'
        cp=H/f'bundle/initial_s{seed}.pt' if arm=='baseline' else H/f'training/{name}/final.pt'
        assert sha(cp)==row['checkpoint_sha256']
        predfile=H/f'evaluation/{name}_predictions.npz';z=np.load(predfile)
        assert np.array_equal(z['id'],test['id']) and np.array_equal(z['pred'],z['logits'].argmax(1)) and np.isfinite(z['logits']).all()
        pred=z['pred'];predictions[(seed,arm)]=pred
        old=np.load(C/f'evaluation/with_ipt_s{seed}_202505_predictions.npz') if arm=='baseline' else None
        diff=int((old['pred']!=pred).sum()) if old is not None else None
        if old is not None:assert np.array_equal(old['id'],test['id'])
        for subset in ['full','common_size_dir_unseen','april_exact_unseen']:
            m=np.ones(len(pred),bool) if subset=='full' else test[subset]
            score=count(test['y'][m],pred[m]);remote=row['scores'][subset];scores[(seed,arm,subset)]=score
            for key in score:assert np.allclose(score[key],remote[key],atol=1e-12,rtol=0),(name,subset,key)
            per.append(dict(seed=seed,arm=arm,subset=subset,rows=int(m.sum()),macro_f1=100*score['macro_f1'],accuracy=100*score['accuracy']))
        for d in np.unique(meta['day']):
            mask=meta['day']==d;s=count(test['y'][mask],pred[mask])
            daily.append(dict(seed=seed,arm=arm,utc_day=int(d),rows=int(mask.sum()),macro_f1=100*s['macro_f1'],accuracy=100*s['accuracy']))
        verified.append(dict(name=name,prediction_sha256=sha(predfile),baseline_changes_vs_original_cuda=diff,all_three_subsets_recount_match=True))
    overall=[];paired=[]
    for subset in ['full','common_size_dir_unseen','april_exact_unseen']:
        means={}
        for arm in ['baseline','raw_soft','group_soft']:
            means[arm]={k:100*float(np.mean([scores[(seed,arm,subset)][k] for seed in [701,702]])) for k in ['macro_f1','accuracy']}
            overall.append(dict(arm=arm,subset=subset,rows=int(scores[(701,arm,subset)]['confusion'].sum()),**means[arm]))
        for seed in [701,702]:
            b=scores[(seed,'baseline',subset)];raw=scores[(seed,'raw_soft',subset)];g=scores[(seed,'group_soft',subset)]
            paired.append(dict(seed=seed,subset=subset,raw_minus_baseline_f1_pp=100*(raw['macro_f1']-b['macro_f1']),group_minus_baseline_f1_pp=100*(g['macro_f1']-b['macro_f1']),group_minus_raw_f1_pp=100*(g['macro_f1']-raw['macro_f1'])))
    for i,service_name in enumerate(parent['classes']):
        row=dict(service=service_name,support=int(scores[(701,'baseline','full')]['support'][i]))
        for arm in ['baseline','raw_soft','group_soft']:
            for metric in ['f1','precision','recall']:row[f'{arm}_{metric}']=100*float(np.mean([scores[(s,arm,'full')][metric][i] for s in [701,702]]))
        row['group_minus_baseline_f1_pp']=row['group_soft_f1']-row['baseline_f1'];row['group_minus_raw_f1_pp']=row['group_soft_f1']-row['raw_soft_f1'];service.append(row)
    for f,data in [('overall.csv',overall),('per_seed.csv',per),('paired.csv',paired),('services.csv',service),('daily.csv',daily)]:writecsv(H/f,data)
    dump(H/'verification.json',dict(status='passed',original_models_and_may_test_unchanged=True,protocol_and_code_hashes_match=True,all_six_predictions_recount_match=True,results=verified))
    dump(H/'summary.json',dict(overall=overall,paired=paired,services=service))
    print(json.dumps(dict(overall=overall,paired=paired),indent=2),flush=True)
if __name__=='__main__':main()

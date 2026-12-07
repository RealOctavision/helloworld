"""Replay the already-frozen packet budgets on finalists from the conditional size brackets."""
import numpy as np
from shared import HERE,SEEDS,replay,metrics,save_csv,save_json,setup
from selection import timestamp
from evaluate import population,predict
from final_audit import parsed
from prefix_eval import boundaries,clip,POLICY

def main():
    rows=[]
    for month in ('202504','202505'):
        d=population(month)
        x=d['X'];_,nn=boundaries(x)
        for s in SEEDS:
            with np.load(HERE/'prefix'/f'{month}_s{s}_teacher.npz') as z:
                np.testing.assert_array_equal(z['id'],d['id'])
                tscore={k:metrics(d['y'],z[k])['natural'] for k in POLICY}
            for name in ('dual','tiny_recovery'):
                folder=HERE/name
                if not (folder/'receipt.json').exists():continue
                cp,mod=parsed(folder,s)
                pred_file=folder/f'{month}_s{s}_pred.npz'
                with np.load(pred_file) as z:full=z[cp.name].astype('u1')
                forecasts={'full30':full}
                for pol in ('first10','first20','by1s_30'):
                    dest=folder/f'prefix_{month}_s{s}_{pol}.npz'
                    rec=dest.with_suffix('.json')
                    if rec.exists():
                        meta=replay.read(rec)
                        assert meta['prediction_sha256']==replay.sha(dest) and meta['model_sha256']==replay.sha(cp)
                        with np.load(dest) as z:pred=z['prediction']
                    else:
                        ix=np.flatnonzero(nn[pol]<nn['full30'])
                        pred=full.copy()
                        for i in range(0,len(ix),1024):
                            idx=ix[i:i+1024];pred[idx]=predict(mod,clip(x[idx],nn[pol][idx]))
                        np.savez_compressed(dest,id=d['id'],prediction=pred)
                        save_json(rec,dict(prediction_sha256=replay.sha(dest),model_sha256=replay.sha(cp),reference_sha256=replay.sha(pred_file)))
                    forecasts[pol]=pred
                for k in (10,20): forecasts[f'by1s_{k}']=np.where(nn['by1s_30']>=k,forecasts[f'first{k}'],forecasts['by1s_30'])
                for pol,v in forecasts.items():
                    q=metrics(d['y'],v)
                    rows.append(dict(month=month,seed=s,arm=name,policy=pol,n=len(v),natural=q['natural'],
                             uniform=q['uniform'],accuracy=q['accuracy'],gap_teacher_same_cutoff=tscore[pol]-q['natural']))
                print('finalist prefixes',month,s,name,flush=True)
    if rows:save_csv(HERE/'conditional_prefix.csv',rows)
    save_json(HERE/'conditional_prefix_receipt.json',dict(utc=timestamp(),n_rows=len(rows),
       table=replay.sha(HERE/'conditional_prefix.csv') if rows else None,code_sha256=replay.sha(HERE/'conditional_prefix.py')))

if __name__=='__main__':setup();main()

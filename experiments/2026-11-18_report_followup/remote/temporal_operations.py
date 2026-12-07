"""R04 extension: exact-byte aggregation of all fixed R05 predictions."""
from pathlib import Path
import time,json,hashlib
import numpy as np,tables
H=Path('/content/revision53');D=H/'matched';started=time.monotonic()
ids=np.load(D/'test/id.npy');y=np.load(D/'test/y.npy');month=np.load(D/'test/month.npy')
order=np.argsort(ids);sorted_ids=ids[order];w=np.zeros(len(ids),'u8');found=np.zeros(len(ids),'bool')
with tables.open_file(H/'XS.h5') as h:
    for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
        if int(node.name[1:7]) not in [202503,202504,202505]:continue
        for lo in range(0,node.nrows,262144):
            r=node.read(lo,min(lo+262144,node.nrows));pos=np.searchsorted(sorted_ids,r['ID']);keep=(pos<len(ids))&(sorted_ids[np.minimum(pos,len(ids)-1)]==r['ID']);ix=order[pos[keep]]
            assert not found[ix].any();assert np.array_equal(y[ix],r['APP'][keep])
            w[ix]=r['BYTES'][keep].astype('u8')+r['BYTES_REV'][keep].astype('u8');found[ix]=True
assert found.all() and len(np.unique(ids))==len(ids)
np.savez_compressed(H/'temporal_raw_bytes.npz',id=ids,bytes=w)
print('TEMPORAL_BYTES_READY',len(ids),int(w.sum()),round(time.monotonic()-started,1),flush=True)
while 'MATCHED_REPEATS_DONE' not in (H/'repeats.log').read_text(errors='replace'):
    if time.monotonic()-started>3*3600:raise TimeoutError('Time aggregation waits exceeded three hours')
    time.sleep(15)
def metrics(yy,pp,ww):
    actual_f=np.bincount(yy,minlength=53)/len(yy);pred_f=np.bincount(pp,minlength=53)/len(yy)
    actual_b=np.bincount(yy,weights=ww.astype('f8'),minlength=53)/ww.sum();pred_b=np.bincount(pp,weights=ww.astype('f8'),minlength=53)/ww.sum()
    return dict(rows=len(yy),total_bytes=int(ww.sum()),flow_share_error=float(.5*np.abs(actual_f-pred_f).sum()),byte_share_error=float(.5*np.abs(actual_b-pred_b).sum()),byte_weighted_accuracy=float(ww[yy==pp].sum()/ww.sum()),true_byte_share=actual_b.tolist(),predicted_byte_share=pred_b.tolist(),true_flow_share=actual_f.tolist(),predicted_flow_share=pred_f.tolist())
results={};digests={}
for seed in [9511,9512,9513]:
    root=D/('results' if seed==9511 else f'results_s{seed}');results[str(seed)]={}
    for arm in ['past','mixed']:
        results[str(seed)][arm]={}
        for kind in ['first30','whole']:
            path=root/arm/kind/'predictions.npy';pred=np.load(path);assert len(pred)==len(y)
            with path.open('rb') as f:digests[str(path.relative_to(H))]=hashlib.file_digest(f,'sha256').hexdigest()
            results[str(seed)][arm][kind]=dict(overall=metrics(y,pred,w),months={str(m):metrics(y[month==m],pred[month==m],w[month==m]) for m in [202503,202504,202505]})
summary={a:{} for a in ['past','mixed']}
for arm in summary:
    for kind in ['first30','whole']:
        summary[arm][kind]={}
        for key in ['flow_share_error','byte_share_error','byte_weighted_accuracy']:
            vals=[results[str(s)][arm][kind]['overall'][key] for s in [9511,9512,9513]]
            summary[arm][kind][key]=dict(mean=float(np.mean(vals)),sample_std=float(np.std(vals,ddof=1)),values=vals)
out=dict(rows=len(y),seeds=results,summary=summary,total_bytes=int(w.sum()),all_source_ids_matched=True,prediction_sha256=digests,scope='Additional descriptive analysis of existing time-evaluation predictions. No model or rule reselection. Exact integer source bytes.',elapsed=time.monotonic()-started)
(H/'temporal_operations.json').write_text(json.dumps(out,indent=2)+'\n');print('TEMPORAL_OPERATIONS_COMPLETE',summary,flush=True)

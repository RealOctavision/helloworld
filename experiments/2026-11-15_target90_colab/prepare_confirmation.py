"""Reserve all M hash-test rows whose source IDs were absent from XS.

Same-corpus confirmation, not external domain independence. No model scoring.
Preserve natural class frequency and duplicates; never curate based on labels.
"""
from pathlib import Path
import sys,json,time
import numpy as np
import tables
HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'2026-11-15_overnight53_local'
sys.path.insert(0,str(OLD))
from prepare import canonical,group_hash,split_from_hash
SOURCE=HERE.parents[1]/'side_experiments/2026-11-06_overnight53/data/source/CESNET-QUICEXT-25-M.h5'

def main():
    out=HERE/'confirmation';out.mkdir(exist_ok=True);assert not (out/'manifest.json').exists()
    started=time.monotonic();xsids=np.sort(np.load(OLD/'data/id.npy'))
    # Fixed upper bound: count in a second inexpensive disk consolidation, not RAM accumulation.
    parts=out/'parts';parts.mkdir(exist_ok=True);paths=[];n=0
    with tables.open_file(SOURCE) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda z:z.name)):
            ids=node.col('ID').astype('i8');pos=np.searchsorted(xsids,ids)
            exists=(pos<len(xsids))&(xsids[np.minimum(pos,len(xsids)-1)]==ids)
            eligible=np.flatnonzero(~exists)
            x=canonical(node.col('PPI')[eligible]);gh=group_hash(x)
            keep=split_from_hash(gh)==3;eligible=eligible[keep]
            if len(eligible):
                p=parts/f'{j:04d}.npz'
                np.savez(p,X=x[keep],group_hash=gh[keep],id=ids[eligible],y=node.col('APP')[eligible].astype('i2'),
                    month=np.full(len(eligible),int(node.name[1:7]),'i4'),day=np.floor(node.col('TIME_FIRST')[eligible]/86400).astype('i4'))
                paths.append(p);n+=len(eligible)
            if j%40==0:print('CONFIRMATION_RESERVE',j,n,round(time.monotonic()-started,1),flush=True)
    spec={'X':('i4',(n,3,30)),'group_hash':('u8',(n,2)),'id':('i8',(n,)),'y':('i2',(n,)), 'month':('i4',(n,)),'day':('i4',(n,))}
    arrays={k:np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=t,shape=s) for k,(t,s) in spec.items()}
    offset=0
    for p in paths:
        with np.load(p) as z:
            nn=len(z['y'])
            for k in spec:arrays[k][offset:offset+nn]=z[k]
            offset+=nn
        p.unlink()
    parts.rmdir();assert offset==n
    for a in arrays.values():a.flush()
    assert (split_from_hash(arrays['group_hash'])==3).all()
    meta=dict(rows=n,cohort='All M source rows with fixed no-IPT hash partition3, excluding source IDs present in XS',
        label_based_curation=False,model_scored=False,source='CESNET-QUICEXT-25-M',
        limitation='Same previously studied corpus. Input groups may overlap the reported XS test; none overlap hash-train/calibration/selection. Not external or site independent.',
        classes=json.loads((OLD/'data/manifest.json').read_text())['classes'],support=np.bincount(arrays['y'],minlength=53).tolist(),
        months=np.unique(arrays['month']).tolist(),elapsed=time.monotonic()-started)
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print('RESERVED',n,round(time.monotonic()-started,1),flush=True)

if __name__=='__main__':main()

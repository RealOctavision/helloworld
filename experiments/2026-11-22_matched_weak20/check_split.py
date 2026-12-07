"""Check all rows used by either ranking experiment against all evaluation rows."""
import numpy as np
from common import Data, ROOT, dump
from evaluate import model_records

def patterns(x):
    return np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()

def main():
    parts=('train','trainplus','spare','archive')
    used={p:[] for p in parts}
    for a,b in model_records():
        with np.load(ROOT/'pairs'/f'{a:02}_{b:02}.npz') as pairs:
            for part in parts:
                if part+'_matched' in pairs:
                    used[part].append(pairs[part+'_matched'].ravel())
    ids=[]; keys=[]; meta={}
    for part in parts:
        d=Data(part)
        ix=np.unique(np.concatenate(used[part]))
        ids.append(d.ids[d.ix[ix]])
        for lo in range(0,len(ix),20000):
            keys.append(patterns(d.x[d.ix[ix[lo:lo+20000]]]))
        meta[part]=len(ix)
    ids=np.unique(np.concatenate(ids)); keys=np.unique(np.concatenate(keys))
    result=dict(unique_training_ids=len(ids),unique_training_patterns=len(keys),used_rows_by_source=meta,overlap={})
    for part in ('valid','test','blind'):
        d=Data(part); id_hits=pat_hits=0
        for lo in range(0,len(d.y),32000):
            rows=d.ix[lo:lo+32000]
            for known,probe,mode in ((ids,d.ids[rows],'id'),(keys,patterns(d.x[rows]),'pattern')):
                where=np.searchsorted(known,probe).clip(0,len(known)-1)
                hits=int((known[where]==probe).sum())
                if mode=='id':
                    id_hits+=hits
                else:
                    pat_hits+=hits
        result['overlap'][part]=dict(rows=len(d.y),id_hits=id_hits,pattern_hits=pat_hits)
    dump('split_check.json',result)
    assert not any(v['id_hits'] or v['pattern_hits'] for v in result['overlap'].values()),result
    print(result,flush=True)

if __name__=='__main__':
    main()

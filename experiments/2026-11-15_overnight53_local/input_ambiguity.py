"""Selection-only identical-input conflicts; descriptive, never a classifier."""
import hashlib
import time
from core import *


def summarize(keys,y,classes):
    _,group=np.unique(keys,return_inverse=True)
    pair,count=np.unique(group*53+y,return_counts=True)
    groups=pair//53;starts=np.r_[0,np.flatnonzero(np.diff(groups))+1]
    labels_per=np.diff(np.r_[starts,len(pair)])
    totals=np.add.reduceat(count,starts)
    maxima=np.maximum.reduceat(count,starts)
    conflict=labels_per>1
    row_conflict=conflict[group]
    return dict(rows=len(y),unique_inputs=len(starts),conflicting_inputs=int(conflict.sum()),
        rows_in_conflicting_inputs=int(totals[conflict].sum()),
        empirical_deterministic_accuracy_ceiling=float(maxima.sum()/len(y)),
        per_class=[dict(service=n,support=int((y==c).sum()),
            conflict_rows=int(((y==c)&row_conflict).sum())) for c,n in enumerate(classes)],
        limitation='Label-derived oracle for accuracy on these observed selection rows only; not a Macro-F1 bound, test result, or attainable/generalization guarantee. Timing can split identical patterns without proving causal service signal.')


def main():
    started=time.monotonic();ix=np.load(DATA/'selection_indices.npy');d=load_arrays()
    y=np.asarray(d['y'][ix],dtype='i8');classes=json.loads((DATA/'manifest.json').read_text())['classes']
    gh=np.array(np.load(DATA/'group_hash.npy',mmap_mode='r')[ix],dtype='<u8').view('V16').ravel()
    result={'split':'selection','no_ipt':summarize(gh,y,classes)}
    xx=np.ascontiguousarray(d['X'][ix],dtype='<i4').reshape(len(ix),-1).view('V360').ravel()
    raw=b''.join(hashlib.blake2b(v.tobytes(),digest_size=16,person=b'iptambiguityv1').digest() for v in xx)
    result['with_ipt']=summarize(np.frombuffer(raw,dtype='V16'),y,classes)
    result['elapsed_seconds']=time.monotonic()-started
    dump(HERE/'selection_input_ambiguity.json',result)
    for k in ['no_ipt','with_ipt']:
        print(k,{a:b for a,b in result[k].items() if a not in ['per_class','limitation']},flush=True)


if __name__=='__main__':main()

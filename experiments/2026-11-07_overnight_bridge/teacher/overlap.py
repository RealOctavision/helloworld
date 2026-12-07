"""Count identical identifiers and exact 90-integer packet inputs vs training and selection."""
from pathlib import Path
import time
import numpy as np
import matrix as m
import evaluate as ev
import retrieval as r
import replicates as rep


def packet_keys(x):
    a=np.ascontiguousarray(x,dtype='<i4')
    assert np.array_equal(a,x)
    return a.reshape(len(a),90).view('V360').ravel()


def lookup(keys,sorted_reference,order=None):
    pos=np.searchsorted(sorted_reference,keys)
    hit=pos<len(sorted_reference)
    hit[hit]&=sorted_reference[pos[hit]]==keys[hit]
    if order is None:return hit
    index=np.full(len(keys),-1,dtype='int64'); index[hit]=order[pos[hit]]
    return index


def read_source(path):
    with np.load(path) as d:
        keys=packet_keys(d['X'])
        ids=d['id']
    ki=np.argsort(keys,kind='stable')
    ii=np.argsort(ids,kind='stable')
    return (keys[ki],ki,ids[ii],ii)


def main():
    out=m.HERE/'overlap';out.mkdir(exist_ok=True)
    # The primary sequential run can reach this stage while the prespecified
    # extra recent-month cells are still fitting. All models must lock first.
    for gate in (m.HERE/'matrix_lock.json',rep.REPS/'matrix_lock.json',m.HERE/'march/matrix_lock.json'):
        while not gate.exists():time.sleep(20)
    rt=r.REPLAY/'mixed20'
    paths={f'q1_fit_{s}':m.SRC/f'fit_{s}.npz' for s in (301,302)}
    paths.update({k:p for k,p in [('March_selection',m.VAL),*[(f'replay_fit_{ym}',rt/f'history_{ym}.npz') for ym in (202406,202408,202410)],
                                   *[(f'replay_selection_{ym}',rt/f'val_{ym}.npz') for ym in (202407,202411,202503)],
                                   *[(f'replay_recent_{s}',rt/f'recent_{s}.npz') for s in (301,302)]]})
    paths.update({f'extended_fit_{s}':m.HERE/'extended'/f'fit_{s}.npz' for s in m.SEEDS})
    refs={k:read_source(p) for k,p in paths.items()}
    subsets={}
    for seed in range(301,306):
        base=m.HERE if seed<303 else rep.REPS
        with np.load(base/f'indices_{seed}.npz') as a:
            subsets[seed]={k:np.sort(a[k]) for k in a.files}
        with np.load(m.HERE/'march'/f'indices_{seed}.npz') as a:
            subsets[seed]['mar4000']=np.sort(a['mar4000'])
    def queries():
        for split in ev.SPLITS:
            x,y,day,ids,w,h=ev.get_data(split)
            yield split,x,ids,h
        with np.load(m.VAL) as a:
            yield 'March_selection',a['X'],a['id'],m.q.sha(m.VAL)
        before=m.ROOT/'side_experiments/2026-11-05_other_month_check'
        for month in (202409,202412):
            for kind,folder in [('strict','inputs'),('raw','raw_inputs')]:
                p=before/folder/f'mixed20_{month}.npz'
                with np.load(p) as z:yield f'{month}_{kind}',z['X'],z['id'],m.q.sha(p)
        for name,p,key in r.ext_data():
            with np.load(p) as z:
                yield name,z[key or 'x'],None,m.q.sha(p)
    rows=[]
    for split,x,ids,sha in queries():
        keys=packet_keys(x)
        bounds={}
        for k,(ks,ki,ii,io) in refs.items():
            if split.startswith('March_') and ('selection' in k):continue
            matches=lookup(keys,ks,ki)
            match_ids=None if ids is None else lookup(ids,ii,io)
            bounds[k]=(matches,match_ids)
            rows.append(dict(split=split,reference=k,n=len(x),exact_ppi=int((matches>=0).sum()),
                             same_id=None if match_ids is None else int((match_ids>=0).sum()),source_sha256=sha))
        common=np.zeros(len(x),dtype=bool)
        for seed,sets in subsets.items():
            k='q1_fit_302' if seed==302 else 'q1_fit_301'
            matches,mi=bounds[k]
            for tag,ix in sets.items():
                hk=np.isin(matches,ix);hi=None if mi is None else np.isin(mi,ix)
                rows.append(dict(split=split,reference=f'{tag}_s{seed}',n=len(x),exact_ppi=int(hk.sum()),
                                 same_id=None if hi is None else int(hi.sum()),source_sha256=sha))
                common|=hk
                if hi is not None:common|=hi
        if 'March_selection' in bounds:
            eq,ei=bounds['March_selection']
            common|=eq>=0
            if ei is not None:common|=ei>=0
        prod=np.zeros(len(x),dtype=bool)
        wide=np.zeros(len(x),dtype=bool)
        for key,(exact,pi) in bounds.items():
            match=exact>=0
            if pi is not None:match|=pi>=0
            if key.startswith('extended_fit_'):wide|=match
            else:prod|=match
        wide|=prod
        m.to_npz(out/f'{split}_matches.npz',matrix=common,production=prod,extended=wide)
        print(split,'matrix',int(common.sum()),'production',int(prod.sum()),'expanded',int(wide.sum()),flush=True)
    ev.csvwrite(out/'exact.csv',rows)
    m.q.dump(out/'receipt.json',dict(refs={k:{'n':len(refs[k][0]),'sha256':m.q.sha(p)} for k,p in paths.items()},
              source_script=m.q.sha(Path(__file__)),primary_design=m.q.sha(m.HERE/'design_lock.json'),
              replication_design=m.q.sha(rep.REPS/'design_lock.json'),records=m.q.sha(out/'exact.csv'),
              bounds='Counts rows matching any reference by stable ID or exact little-endian integer 3x30 packet bytes. External sites lack CESNET IDs. Does not establish session, user, IP, domain or public pretraining independence.'))


if __name__=='__main__':main()

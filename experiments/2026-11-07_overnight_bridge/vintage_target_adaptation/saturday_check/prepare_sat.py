"""Independent roles: select uses only ID, TIME_FIRST and packet fields. disclose is invoked by the separate scorer."""
import sys,csv,gzip
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
K=Path(__file__).resolve().parent;sys.path.insert(0,str(K.parent))
from vintage_utils import *
DAY='20221112';SALT=20221112001;N=100000
def verif():
    r=load(K/'weights_lock.json')
    for name,h in r['files'].items():assert sha(ROOT/name)==h,name
    return r
def member():
    import verify_source as vs
    verif()
    # Reuse the original verified ZIP/member routine and its local lock naming convention in this folder only.
    (K/'lock.json').write_bytes((K/'weights_lock.json').read_bytes())
    assert sha(K/'lock.json')==sha(K/'weights_lock.json')
    vs.C=K;vs.DAT={'sat':('SAT',DAY,N,SALT)}
    vs.unpack('sat')
def hours(path,rows,ids):
    import pandas as pd
    sort=np.argsort(rows);ordered=rows[sort];offset=0;h=np.full(len(ids),-1,dtype='i1')
    for fr in pd.read_csv(path,usecols=['ID','TIME_FIRST'],dtype={'ID':'uint64','TIME_FIRST':str},chunksize=100000,keep_default_na=False):
        lo,hi=np.searchsorted(ordered,[offset,offset+len(fr)]);dst=sort[lo:hi]
        sub=fr.iloc[ordered[lo:hi]-offset];np.testing.assert_array_equal(sub.ID.to_numpy(),ids[dst])
        assert sub.TIME_FIRST.str.slice(0,10).eq('2022-11-12').all()
        h[dst]=sub.TIME_FIRST.str.slice(11,13).astype('int8').to_numpy();offset+=len(fr)
    assert ((h>=0)&(h<24)).all()
    return h
def select():
    import prepare as prep
    refs=verif();p=K/f'flows-{DAY}.csv.gz';sr=load(K/'SAT_source.json')
    assert sha(p)==sr['gzip_sha256']
    cap=150000
    while True:
        ids,rows,ranks,total,match=prep.fetch_ids(p,DAY,SALT,cap)
        x=prep.input_for_rows(p,ids,rows)
        valid=prep.available(x);masks,prior=prep.exposures(ids,x,'test')
        k=keys(x)
        with np.load(C/'test_rows.npz') as prev:
            masks['sun_13_ppi']=contains(k,np.unique(keys(prev['X'])))
            masks['sun_13_id']=np.isin(ids,prev['id'])
        for sd in [301,302]:
            with np.load(C/f'preserve_source_only/replay_inputs_s{sd}.npz') as rp:
                masks[f'replay_{sd}_ppi']=contains(k,np.unique(keys(rp['X'])))
                masks[f'replay_{sd}_numeric_id_only']=np.isin(ids,rp['id'])
        skip=np.logical_or.reduce([v for name,v in masks.items() if 'numeric_id_only' not in name])
        assert np.all(skip[prior])
        sel=np.flatnonzero(valid&~skip)[:N]
        if len(sel)==N:break
        if cap>=match:raise ValueError('Insufficient eligible rows')
        cap*=2
    last=int(sel[-1])+1
    h=hours(p,rows[sel],ids[sel]);assert np.unique(ids[sel]).size==N
    assert np.array_equal(mix64(ids[sel],SALT),ranks[sel])
    assert (ranks[1:]>ranks[:-1]).all()
    fp=K/'target_rows.npz';save(fp,id=ids[sel],X=canonical(x[sel]),row=rows[sel],rank=ranks[sel],hour=h)
    prefix={k:int(v[:last].sum()) for k,v in masks.items()}
    bad=int((~valid[:last]).sum());exposed=int((valid[:last]&skip[:last]).sum())
    assert last-bad-exposed==N and not skip[sel].any()
    dump(K/'target_selection.json',dict(utc=datetime.now(timezone.utc).isoformat(),x_id_rank_row_sha=sha(fp),
        weights=sha(K/'weights_lock.json'),source=sha(K/'SAT_source.json'),date=DAY,hash_salt=SALT,
        n=N,total_rows=total,date_match_rows=match,hash_candidates=len(rows),complete_eligible_prefix=last,invalid=bad,
        exposed_valid_union=exposed,scope_cost_target_labels=0,observed_unique_ppi=len(np.unique(k[sel])),prefix_hits=prefix,
        per_hour=np.bincount(h,minlength=24).tolist(),hour='source clock as published',selection_before_scores=True))
    print('Label-blind Saturday rows sealed',N,sha(fp),flush=True)
def disclose():
    ref=verif()
    gate=load(K/'handoff_ready.json');assert gate['predictions_lock']==sha(K/'all_predictions_lock.json')
    pred=load(K/'all_predictions_lock.json');assert pred['weights_lock']==sha(K/'weights_lock.json')
    assert pred['selection']==sha(K/'target_selection.json') and sha(K/'all_predictions.npz')==pred['file_sha']
    sel=load(K/'target_selection.json');assert sel['x_id_rank_row_sha']==sha(K/'target_rows.npz')
    if (K/'target_labels.npz').exists():
        q=load(K/'target_label_receipt.json');assert q['label_sha']==sha(K/'target_labels.npz') and q['predictions_lock_sha']==sha(K/'all_predictions_lock.json')
        print('Previously obtained registered labels verified; no second disclosure.');return
    with np.load(K/'target_rows.npz') as a:ids,rows,h=a['id'],a['row'],a['hour']
    with np.load(K/'all_predictions.npz') as pr:
        np.testing.assert_array_equal(ids,pr['id'])
        assert set(pr.files)=={'id'}|{f'{k}_s{sd}' for k in ref['models'] for sd in ref['seeds']}
        for col in pr.files:
            if col!='id':assert pr[col].shape==(N,) and (pr[col]<20).all()
    wp={int(r):i for i,r in enumerate(rows)};tags=[None]*N
    with gzip.open(K/f'flows-{DAY}.csv.gz','rb') as ff:
        header=next(csv.reader([next(ff).decode()]));idx,lab,tm=[header.index(k) for k in ['ID','APP','TIME_FIRST']]
        for j,line in enumerate(ff):
            i=wp.get(j)
            if i is None:continue
            fields=next(csv.reader([line.decode()]));assert len(fields)==len(header)
            assert int(fields[idx])==int(ids[i]) and fields[tm][:10]=='2022-11-12' and int(fields[tm][11:13])==h[i]
            tags[i]=fields[lab]
    assert all(isinstance(t,str) and 0<len(t)<=64 for t in tags)
    nm=names('mixed20');assert len(set(nm))==20
    lut={s:i for i,s in enumerate(nm)};y=np.array([lut.get(t,-1) for t in tags],dtype='i2')
    out=K/'target_labels.npz';save(out,id=ids,y=y,app=np.array(tags,'U64'),hour=h)
    dump(K/'target_label_receipt.json',dict(utc=datetime.now(timezone.utc).isoformat(),label_sha=sha(out),
        predictions_lock_sha=sha(K/'all_predictions_lock.json'),selection=sha(K/'target_selection.json'),queried=N,
        mapped=int((y>=0).sum()),support=np.bincount(y[y>=0],minlength=20).tolist(),tags=dict(Counter(tags))))
    print('Previously registered Saturday labels joined once',N,flush=True)
if __name__=='__main__':{'source':member,'select':select,'disclose':disclose}[sys.argv[1]]()

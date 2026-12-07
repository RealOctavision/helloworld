"""Select target flows without decoding any APP. Only registered CSV rows' labels are queried later."""
from vintage_utils import *
from datetime import datetime,timezone
from collections import Counter
import csv,gzip
import pandas as pd

def fetch_ids(path,day,salt,cap):
    ids=[];rows=[];total=0
    day_iso='-'.join([day[:4],day[4:6],day[6:]])
    for f in pd.read_csv(path,usecols=['ID','TIME_FIRST'],dtype={'ID':'uint64','TIME_FIRST':str},keep_default_na=False,chunksize=100000):
        dates=f.TIME_FIRST.str.slice(0,10)
        keep=(dates==day_iso).to_numpy()
        ids.append(f.ID.to_numpy()[keep])
        rows.append(np.flatnonzero(keep)+total)
        total+=len(f)
    ids=np.concatenate(ids);rows=np.concatenate(rows)
    assert len(np.unique(ids))==len(ids)
    hashes=mix64(ids,salt)
    lim=min(cap,len(hashes));cut=np.argpartition(hashes,lim-1)[:lim];idx=cut[np.argsort(hashes[cut])]
    assert np.all(hashes[idx][1:]>hashes[idx][:-1])
    return ids[idx],rows[idx],hashes[idx],total,len(ids)

def input_for_rows(path,ids,rows):
    out=np.zeros((len(rows),3,30),dtype=np.int32);seen=np.zeros(len(rows),bool)
    sort=np.argsort(rows);ordered=rows[sort];offset=0
    for f in pd.read_csv(path,usecols=['ID','PPI','PPI_LEN'],dtype={'ID':'uint64','PPI':str,'PPI_LEN':'int16'},keep_default_na=False,chunksize=80000):
        bound=offset+len(f);a,b=np.searchsorted(ordered,[offset,bound])
        dst=sort[a:b];g=f.iloc[ordered[a:b]-offset]
        np.testing.assert_array_equal(g.ID.to_numpy(),ids[dst])
        for pos,txt,ppilen in zip(dst,g.PPI.to_numpy(),g.PPI_LEN.to_numpy()):
            v=json.loads(txt)
            assert len(v)==3 and len(v[0])<=30 and len(v[0])==len(v[1])==len(v[2])
            arr=np.asarray(v)
            if arr.size:
                assert arr.dtype.kind in 'ui' and np.all((arr>=-2**31)&(arr<2**31))
                assert (arr[1]!=0).sum()==ppilen
                out[pos,:,:arr.shape[1]]=arr
            else:assert ppilen==0
            seen[pos]=True
        offset=bound
    assert seen.all()
    return out

def available(x):
    d=x[:,1];live=d!=0
    return ((x[:,0,0]==0)&(x[:,0]>=0).all(1)&np.isin(d,[-1,0,1]).all(1)&
        ((x[:,2]>0)|~live).all(1)&(live|~(x!=0).any(1)).all(1)&
        ~(live&(np.cumsum(~live,axis=1)>0)).any(1)&
        (d==1).any(1)&(d==-1).any(1)&(x[:,2]<=65535).all(1))

def exposures(ids,x,split):
    k=keys(x);out={}
    with np.load(SOURCE) as w:
        out['w47_same_id']=np.isin(ids,w['source_id'])
        out['w47_same_ppi']=contains(k,np.unique(keys(w['X'])))
    idx=OLD/'evaluation/secondary_index';rec=load(idx/'index_manifest.json')
    assert rec['rows']==13776481 and rec['complete']
    for f,s in rec['files'].items():assert sha(idx/f)==s
    wide=np.memmap(idx/'keys.v360',mode='r',dtype='V360',shape=(rec['rows'],))
    num=np.memmap(idx/'ids.i64',mode='r',dtype='<i8',shape=(rec['rows'],))
    out['ext25_wide_ppi']=contains(k,wide)
    numeric_ok=ids<=np.iinfo('i8').max
    out['ext25_numeric_id_only']=np.zeros(len(ids),bool)
    out['ext25_numeric_id_only'][numeric_ok]=contains(ids[numeric_ok].astype('i8'),num)
    out['mixed_fit_select_ppi']=np.zeros(len(x),bool)
    out['mixed_numeric_id_only']=np.zeros(len(ids),bool)
    unique,inv=np.unique(k,return_inverse=True);hit=np.zeros(len(unique),bool);sources=[]
    with (W/'exposure_sources.csv').open() as f:
        for row in csv.DictReader(f):
            if not row['group'].startswith('mixed_'):continue
            p=ROOT/row['source'];assert sha(p)==row['sha256']
            with np.load(p) as z:
                ref=z['X'];refs=z['id'];assert len(ref)==int(row['n'])
                for lo in range(0,len(ref),20000):
                    q=keys(ref[lo:lo+20000]);pos=np.searchsorted(unique,q)
                    within=pos<len(unique);pos=pos[within]
                    hits=unique[pos]==q[within];hit[pos[hits]]=True
                out['mixed_numeric_id_only']|=np.isin(ids,refs)
            sources.append(row['source'])
    assert len(sources)==16
    out['mixed_fit_select_ppi']=hit[inv]
    if split=='test':
        with np.load(C/'purchase_rows.npz') as p:
            out['purchase_same_id']=np.isin(ids,p['id'])
            out['purchase_same_ppi']=contains(k,np.unique(keys(p['X'])))
    skip=np.logical_or.reduce([v for name,v in out.items() if 'numeric_id_only' not in name])
    return out,skip

def select(split):
    check()
    week,day,n,salt=DAT[split];src=load(C/(week+'_source.json'))
    p=C/src['csv_gz'];assert sha(p)==src['gzip_sha256']
    cap=min(n*2,n+50000)
    while True:
        ids,rows,ranks,total,in_date=fetch_ids(p,day,salt,cap)
        x=input_for_rows(p,ids,rows)
        valid=available(x);masks,overlap=exposures(ids,x,split)
        sel=np.flatnonzero(valid&~overlap)[:n]
        if len(sel)==n:break
        if cap>=in_date:raise RuntimeError('Eligible target too small')
        cap*=2
    end=int(sel[-1])+1
    assert np.all(ranks[:end]<=ranks[sel[-1]]) and (end==len(ranks) or ranks[end]>ranks[sel[-1]])
    outfile=C/(split+'_rows.npz')
    save(outfile,id=ids[sel],row=rows[sel],rank=ranks[sel],X=canonical(x[sel]))
    pre=dict(n_rows=int(end),invalid=int((~valid[:end]).sum()),any_exposure=int(overlap[:end].sum()),
        valid_exposed=int((overlap[:end]&valid[:end]).sum()),**{k:int(v[:end].sum()) for k,v in masks.items()})
    checks={'split':split,'membersource':sha(C/(week+'_source.json')),'source_total':total,'date_eligible_before_ppi':in_date,
        'target':n,'salt':salt,'examined_lowest_date_ranks':len(ranks),'max_accepted_rank':int(ranks[sel[-1]]),
        'selection_prefix':pre,'remaining_assessed_ranks_unused':len(ids)-end,
        'distinct_input_ppi_in_final':len(np.unique(keys(x[sel]))),'cross_release_id_matches_do_not_exclude':True,
        'x_id_rank_row_sha':sha(outfile),'model_cross_namespace_same_source_id_count':0,
        'utc':datetime.now(timezone.utc).isoformat(),'target_labels_read':0}
    assert end-int(pre['invalid'])-int(pre['valid_exposed'])==n
    dump(C/(split+'_selection.json'),checks)
    print('Label-blind panel locked',split,n,'from',total,'qualified rank prefix',end,flush=True)

def disclose(split):
    """The text of any unrequested line is skipped before parsing; independent label lookup by frozen physical row and ID."""
    check()
    if split=='test':
        assert (C/'fit_receipt.json').is_file()
        assert all((C/f'prob_test_{r}_{s}.npy').is_file() for r in ['champion','expanded_KD'] for s in [301,302])
    week,day,n,salt=DAT[split];src=load(C/(week+'_source.json'))
    pack=C/(split+'_rows.npz');rec=load(C/(split+'_selection.json'));assert sha(pack)==rec['x_id_rank_row_sha']
    with np.load(pack) as z:
        ids=z['id'];rows=z['row']
    assert len(rows)==n and (mix64(ids,salt)[1:]>mix64(ids,salt)[:-1]).all()
    wanted={int(row):i for i,row in enumerate(rows)};tags=[None]*len(wanted)
    with gzip.open(C/src['csv_gz'],'rb') as f:
        header=next(csv.reader([next(f).decode()]))
        pi,pa=header.index('ID'),header.index('APP')
        for j,line in enumerate(f):
            i=wanted.get(j)
            if i is None:continue
            fields=next(csv.reader([line.decode()]));assert len(fields)==len(header)
            assert int(fields[pi])==int(ids[i])
            tags[i]=fields[pa]
    assert all(isinstance(tag,str) and tag for tag in tags)
    classes=names('mixed20');assert len(set(classes))==20
    lut={c:i for i,c in enumerate(classes)}
    y=np.array([lut.get(tag,-1) for tag in tags],dtype='i2')
    outfile=C/('purchases.npz' if split=='purchase' else 'test_panel.npz')
    save(outfile,id=ids,y=y,app=np.array(tags,dtype='U64'))
    dump(C/(split+'_label_receipt.json'),dict(split=split,n=n,selection=sha(C/(split+'_selection.json')),
        panel=sha(outfile),fit_receipt_before_disclosure=sha(C/'fit_receipt.json') if split=='test' else None,
        utc=datetime.now(timezone.utc).isoformat(),raw_queried=n,counts=dict(Counter(tags)),mapped=int((y>=0).sum()),
        supports=[dict(service=c,n=int((y==j).sum())) for j,c in enumerate(classes)]))
    print('Registered labels decoded',split,n,flush=True)
if __name__=='__main__':
    {'select':select,'disclose':disclose}[sys.argv[1]](sys.argv[2])

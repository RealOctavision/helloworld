"""Assign external service labels only where an official historical mapping can be verified."""
from shared import *
from metadata import M
from itc_sources import D,plan
from collections import Counter,defaultdict
import hashlib,tables,time

def mapping():
    path=D/'historical_exact.npz'
    if path.exists():return
    ids=np.concatenate([read(folder('train'),'id')[indices(v)] for v in ('train','trainplus')]+[read(P/'cache/spare','id')])
    ids=np.unique(ids);counts=[Counter(),Counter()];seen=0
    with tables.open_file(M) as h:
        for j,node in enumerate(sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name)):
            for lo in range(0,node.nrows,65536):
                r=node.read(lo,min(lo+65536,node.nrows));rid=r['ID'];p=np.searchsorted(ids,rid).clip(0,len(ids)-1);m=ids[p]==rid
                if not np.any(m):continue
                sel=r[m];seen+=len(sel)
                keys=np.rec.fromarrays([sel['QUIC_SNI'],sel['APP']],names=['name','label']);k,n=np.unique(keys,return_counts=True)
                for v,count in zip(k,n):counts[j%3==0][bytes(v['name']).lower().strip(b'.'),int(v['label'])]+=int(count)
    assert seen==len(ids),(seen,len(ids))
    byhost=defaultdict(lambda:[Counter(),Counter()])
    for fold,c in enumerate(counts):
        for (nm,cl),n in c.items():byhost[nm][fold][cl]+=n
    rows=[]
    for nm,(a,b) in byhost.items():
        if len(a)==len(b)==1 and len(set(a)|set(b))==1 and sum(a.values())>=8 and sum(b.values())>=3:
            rows.append((hashlib.sha256(nm).hexdigest(),next(iter(a)),sum(a.values()),sum(b.values())))
    np.savez_compressed(path,host_hash=np.array([r[0] for r in rows]),label=np.array([r[1] for r in rows],'u1'))
    dump(D/'mapping.json',dict(training_source_rows=seen,classes=len(set(r[1] for r in rows)),stable_exact_names=len(rows),
        construction='At least 8 unanimous official observations and 3 independent unanimous day-held observations. All IDs from the teacher-training partitions.',
        represented_official_rows=sum(r[2]+r[3] for r in rows)))
    print('validated exact external labeling',seen,len(rows),flush=True)

def signature(x):
    return np.ascontiguousarray(x[:,1]*x[:,2],dtype='<i2').view('V60').ravel()
def disjoint(xx):
    candidates=np.unique(signature(xx))
    hit=set();inputs=[read(DATA/'train','X'),read(DATA/'selection','X'),read(P/'cache/mined','X'),read(P/'cache/spare','X'),read(P/'cache/rare_half','X')]
    for arr in inputs:
        for lo in range(0,len(arr),16384):
            q=signature(arr[lo:lo+16384])
            pos=np.searchsorted(candidates,q).clip(0,len(candidates)-1)
            hit.update(k.tobytes() for k in q[candidates[pos]==q])
    return np.array([k.tobytes() not in hit for k in signature(xx)])
def cohort():
    target=D/'cohort.npz'
    if target.exists():return
    mapping();records=plan()
    while any(not (D/(r['sha256']+'.npz')).exists() for r in records):time.sleep(5)
    data=[];captures=[];meta=[];receipt=Counter();ncap=0;seen_capture=set()
    with np.load(D/'historical_exact.npz') as z:names=dict(zip(z['host_hash'],z['label']))
    for rec in records:
        with np.load(D/(rec['sha256']+'.npz')) as archive:
            f=dict(archive)
            for n,h in enumerate(f['capture_hash']):
                use=np.flatnonzero(f['capture']==n)
                if h in seen_capture:continue
                seen_capture.add(h);ncap+=1;receipt['decoded']+=len(use)
                for i in use:
                    exact=int(names.get(f['host_hash'][i],-1));pub=int(f['static'][i])
                    if exact<0 and pub<0:receipt['no_historical_or_explicit_public_label']+=1;continue
                    if exact>=0 and pub>=0 and pub!=exact:receipt['sources_disagree']+=1;continue
                    y=exact if exact>=0 else pub;receipt['historical_exact' if exact>=0 else 'explicit_only']+=1
                    x=f['X'][i];s=f['s'][i];e=f['extra'][i]
                    data.append((x,s,e,y,int(exact>=0),rec['site'],rec['app'],ncap-1,f['bytes'][i]))
    assert data,'No eligible observations'
    x,s,e,y,h,site,app,cap,b=map(np.asarray,zip(*data));keys=signature(x);good=disjoint(x);receipt['training_shape_matches']=int((~good).sum())
    memo={};conflicts=set()
    for i in np.flatnonzero(good):
        key=keys[i].tobytes()
        if key in memo:
            if y[memo[key]]!=y[i]:conflicts.add(key)
        else:memo[key]=i
    ids=np.array([i for k,i in memo.items() if k not in conflicts],'i8')
    np.savez_compressed(target,**{key:v[ids] for key,v in dict(X=x,s=s,extra=e,y=y,historical=h,site=site,app=app,capture=cap,bytes=b).items()})
    dump(D/'cohort.json',dict(archives=len(records),captures=ncap,represented_captures=len(np.unique(cap[ids])),rows=len(ids),classes=len(np.unique(y[ids])),
         support=np.bincount(y[ids].astype('i8'),minlength=53),sites={a:int((site[ids]==a).sum()) for a in 'ABCDE'},excluded_conflicting_shapes=len(conflicts),
         distinct_source_domains=len(names),remaining_duplicates=len(x)-int((~good).sum())-len(ids),labels=receipt))
    print('held-out public PCAP service cohort',len(ids),len(np.unique(y[ids])),flush=True)
if __name__=='__main__':
    setup(2)
    with threadpool_limits(limits=2):cohort()

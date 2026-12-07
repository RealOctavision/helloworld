"""Mine unused original training flows of the 27 services absent from the M expansion.

Raw Parquet lacks APP. A training-only unanimous dictionary proposes labels.
All published performance uses official HDF labels on separate pattern folds.
"""
from shared import *
from reserve import keys
from metadata import M
from zenodo_source import FILES,DIR,parquet_lib,arrays
from exchange import aligned
from flights import geometry,ledger
import tables,hashlib,io,zipfile,re,time,datetime

D=P/'cache/rare_mining_training';D.mkdir(exist_ok=True)
def positions(ordered,ids):
    p=np.searchsorted(ordered,ids).clip(0,len(ordered)-1);ok=ordered[p]==ids
    return p,ok

def dictionary():
    base=DATA/'base';raw=np.sort(read(base,'id'));rng=np.random.default_rng(728418);hold=rng.random(len(raw))<.18;train=raw[~hold];valid=raw[hold]
    rare=np.flatnonzero(np.bincount(read(P/'cache/mined','y'),minlength=53)==0)
    store={};checks=[]
    with tables.open_file(M) as h:
        for node in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            rr=node.read();_,hit=positions(train,rr['ID']);r=rr[hit]
            vec=np.rec.fromarrays([r['QUIC_SNI'],r['APP']],names='host,app')
            uv,count=np.unique(vec,return_counts=True)
            for item,n in zip(uv,count):
                key=bytes(item['host']);c=int(item['app'])
                if not key or len(key)>=50:continue
                if key not in store:store[key]=[c,int(n),1]
                else:
                    rec=store[key];rec[0]=c if rec[0]==c else -1;rec[1]+=int(n);rec[2]+=1
            _,hit=positions(valid,rr['ID']);checks.append((rr['QUIC_SNI'][hit],rr['APP'][hit]))
    rare_set=set(rare.tolist());lookup={k.decode('ascii'):c for k,(c,n,days) in store.items()
        if c in rare_set and n>=5 and days>=2 and k.isascii()}
    truth=np.concatenate([j for _,j in checks]);p=np.concatenate([np.array([lookup.get(bytes(v).decode('ascii','ignore'),-1) for v in a],dtype='i2') for a,_ in checks])
    audit=[]
    for c in rare:
        mask=p==c;n=int(mask.sum());err=int((truth[mask]!=c).sum());audit.append(dict(label=LABELS[c],covered=n,wrong=err,actual=int((truth==c).sum())))
    # Training-only reference labels have a minimum 99% measured precision and
    # adequate verification support. The untouched target and blind labels are
    # never consulted. This check affects only the optional new training data.
    keep={LABELS.index(r['label']) for r in audit if r['covered']>=10 and r['wrong']<=.01*r['covered']}
    lookup={k:c for k,c in lookup.items() if c in keep}
    dump(D/'dictionary_audit.json',dict(known_training_names=len(lookup),rare_classes=rare,precision_by_service=audit,
        retained_classes=sorted(keep),source='training M rows with known APP, disjoint 18% of historical training rows verify the mapping'))
    return lookup

def seen_keys():
    records=[]
    for root in [DATA/'train',P/'cache/mined']:
        x=read(root,'X')
        for lo in range(0,len(x),32768):records.append(keys(x[lo:lo+32768]))
    return np.unique(np.concatenate(records))

def publish(tag,files):
    dst=P/'cache'/tag;dst.mkdir(exist_ok=True)
    if (dst/'cohort_ready.json').exists():return
    total=0
    for file in files:
        with np.load(file,allow_pickle=False) as z:total+=len(z['y'])
    if not total:return
    offset=0;store={}
    for file in files:
        with np.load(file,allow_pickle=False) as z:
            if not len(z['y']):continue
            for k in z.files:save_block(store,dst,k,offset,z[k],total)
            x=z['X'];s=z['s'];e=z['extra'];v=np.column_stack([geometry(x,s,e),ledger(x,s),aligned(x)])
            save_block(store,dst,'exchange',offset,np.clip(v,-65000,65000).astype('f2'),total);offset+=len(x)
    assert offset==total and len(np.unique(store['id']))==total
    for a in store.values():a.flush()
    np.save(dst/'ix.npy',np.arange(total));sup=np.bincount(store['y'],minlength=53)
    dump(dst/'cohort_ready.json',dict(rows=total,source_days=len(files),support=sup,classes=int((sup>0).sum()),
        independent_patterns='official fold0, outside M IDs, excludes all existing original teacher-training and mined packet groups',labels='train-only public hostname dictionary'))
    print('new original rare examples',tag,total,int((sup>0).sum()),flush=True)

def run():
    pq=parquet_lib();import pyarrow.compute as pc
    lookup=dictionary();known=seen_keys();start=0;flight_files=[]
    with tables.open_file(M) as medium:
        for j,record in enumerate(FILES):
            monthsource=DIR/record['file']
            while not monthsource.exists():time.sleep(15)
            with zipfile.ZipFile(monthsource) as archive:
                for member in sorted(n for n in archive.namelist() if re.fullmatch(r'\d{8}\.parquet',n)):
                    if not lookup:raise ValueError('No validated rare hosts')
                    buf=io.BytesIO(archive.read(member));tbl=pq.read_table(buf)
                    count=len(tbl);node=getattr(medium.root.flows,'D'+member[:8],None)
                    keep=np.ones(count,bool)
                    if node is not None:
                        mid=node.col('ID').astype('i8')-start;assert np.all((mid>=0)&(mid<count));keep[mid]=False
                    existing=D/(member[:8]+'.npz')
                    if existing.exists():flight_files.append(existing);start+=count;continue
                    host=tbl['QUIC_SNI'].combine_chunks().dictionary_encode()
                    val=np.asarray([lookup.get(v,-1) for v in host.dictionary.to_pylist()]+[-1],dtype='i2')
                    cls=val[pc.fill_null(host.indices,-1).to_numpy()]
                    cand=np.flatnonzero(keep&(cls>=0));rng=np.random.default_rng(int(member[:8])+8871)
                    if len(cand):
                        picks=[]
                        for c in np.unique(cls[cand]):
                            ii=cand[cls[cand]==c];picks.extend(rng.choice(ii,min(len(ii),1200),replace=False))
                        cand=np.sort(picks);pack=tbl['PPI'].take(cand).combine_chunks().to_pylist();xx=np.zeros((len(cand),3,30),'i4')
                        for i,row in enumerate(pack):
                            for k in (1,2):xx[i,k,:min(30,len(row[k]))]=row[k][:30]
                        xx[:,2]=xx[:,2].clip(1,1500);xx*=xx[:,1:2]!=0
                        hashed=keys(xx);ids=hashed.view('<u8').reshape(-1,2)[:,0].astype('f8')/2**64
                        _,exists=positions(known,hashed)
                        cand=cand[(ids<.7)&~exists];picks=[]
                        for c in np.unique(cls[cand]):
                            ii=cand[cls[cand]==c];picks.extend(rng.choice(ii,min(len(ii),240),replace=False))
                        cand=np.sort(np.asarray(picks,'i8'))
                    if len(cand):
                        v,x,s,e=arrays(tbl,cand);day=(datetime.date.fromisoformat(member[:4]+'-'+member[4:6]+'-'+member[6:8])-datetime.date(1970,1,1)).days
                        np.savez(existing,X=x,s=s,extra=e,header=v['header'],events=v['events'],tls_type=v['tls_type'],subtype=v['audit_subtype'],
                            id=start+cand,y=cls[cand].astype('u1'),day=np.full(len(cand),day,'i4'))
                    else:np.savez(existing,y=np.zeros(0,'u1'))
                    flight_files.append(existing);start+=count
            if j in (2,5,11):publish({2:'rare_early',5:'rare_half',11:'rare_year'}[j],flight_files)
            print('rare original month',record['file'],len(flight_files),flush=True)
    assert start==194296462
if __name__=='__main__':run()

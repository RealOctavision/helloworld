"""Preserve every old training row; add only hash0 rows from official ORIG.

Service cap100k, background cap200k; all evaluation rows/manifests unchanged.
"""
from pathlib import Path
import numpy as np,tables,json,time,hashlib
from prepare import canonical,group_hash,split,priority,FIELDS
from prepare_visible import known,extract
H=Path(__file__).resolve().parent;D=H/'data';C=53
def stats(r):
    cols=[r[f].astype('f4') for f in FIELDS]
    return np.concatenate([v[:,None] if v.ndim==1 else v for v in cols],1)
def main():
    out=D/'train_augmented'
    if (out/'manifest.json').exists():
        assert (D/'natural_confirmation/manifest.json').exists();return
    start=time.monotonic();known();keys=['X','s','y','id','month','day','gh','q'];base={k:np.load(D/'train'/f'{k}.npy',mmap_mode='r') for k in keys};n=len(base['y'])
    assert n==3388608 and len(np.load(D/'train/cap100000.npy'))==n
    order=np.argsort(base['id']);ids=np.asarray(base['id'][order]);seen=np.zeros(n,bool);support=np.bincount(base['y'],minlength=C);caps=np.full(C,100000);caps[[0,51,52]]=200000;room=caps-support
    buckets=[None]*C;rows_read=0;train_new_seen=np.zeros(C,'i8');classes=json.loads((H/'assets/classes_manifest.json').read_text())['classes']
    # Reserve a natural-frequency source-row confirmation BEFORE fitting candidates.
    # Unlike the earlier novel-pattern cohort, do not exclude entire XS pattern groups.
    # All candidate training remains hash0; this confirmation is hash2.
    oldids=[]
    for source in ['M.h5','XS.h5']:
        with tables.open_file(H/source) as h:
            oldids.extend(node.read(field='ID').astype('i8') for node in h.root.flows._f_iter_nodes())
    previous_ids=np.unique(np.concatenate(oldids));del oldids
    reserved=[]
    print('NATURAL_RESERVE_PRIOR_IDS',len(previous_ids),flush=True)
    with tables.open_file(H/'ORIG.h5') as h:
        nodes=sorted(h.root.flows._f_iter_nodes(),key=lambda v:v.name)
        assert sum(v.nrows for v in nodes)==194296462
        assert dict(nodes[0].get_enum('APP'))=={name:i for i,name in enumerate(classes)},'Label enum changed'
        for j,node in enumerate(nodes):
            for lo in range(0,node.nrows,262144):
                r=node.read(lo,min(lo+262144,node.nrows));rows_read+=len(r);rid=r['ID'].astype('i8');y=r['APP'].astype('i2');assert y.min()>=0 and y.max()<C
                pos=np.searchsorted(ids,rid);overlap=(pos<len(ids))&(ids[np.minimum(pos,len(ids)-1)]==rid)
                if overlap.any():
                    oi=order[pos[overlap]];assert not seen[oi].any(),'Duplicate original source IDs'
                    assert np.array_equal(y[overlap],base['y'][oi]) and np.array_equal(canonical(r['PPI'][overlap]),base['X'][oi]),'Original/M row identity changed'
                    assert np.array_equal(stats(r[overlap]),base['s'][oi]),'Original/M flow features changed'
                    assert np.array_equal(extract(r[overlap]),base['q'][oi]),'Original/M visible QUIC fields changed'
                    seen[oi]=True
                nt=np.flatnonzero(priority(rid)<.25)
                pos_old=np.searchsorted(previous_ids,rid[nt])
                novel=(pos_old==len(previous_ids))|(previous_ids[np.minimum(pos_old,len(previous_ids)-1)]!=rid[nt])
                nt=nt[novel]
                if len(nt):
                    nx=canonical(r['PPI'][nt]);ng=group_hash(nx);test=split(ng)==2
                    if test.any():
                        ni=nt[test];rr=r[ni]
                        reserved.append(dict(X=nx[test],s=stats(rr),q=extract(rr),y=y[ni],id=rid[ni],month=np.full(len(ni),int(node.name[1:7]),'i4'),day=np.floor(rr['TIME_FIRST']/86400).astype('i4'),gh=ng[test]))
                eligible=np.flatnonzero(~overlap&(room[y]>0))
                if not len(eligible):continue
                x=canonical(r['PPI'][eligible]);gh=group_hash(x);keep=split(gh)==0;eligible=eligible[keep];x=x[keep];gh=gh[keep]
                if not len(eligible):continue
                rr=r[eligible];yy=y[eligible];train_new_seen+=np.bincount(yy,minlength=C)
                values=dict(X=x,s=stats(rr),q=extract(rr),y=yy,id=rid[eligible],month=np.full(len(rr),int(node.name[1:7]),'i4'),day=np.floor(rr['TIME_FIRST']/86400).astype('i4'),gh=gh,priority=priority(rid[eligible]))
                for c in np.unique(yy):
                    take=yy==c;b={k:v[take] for k,v in values.items()}
                    if buckets[c] is not None:b={k:np.concatenate([buckets[c][k],v]) for k,v in b.items()}
                    if len(b['y'])>room[c]:
                        ix=np.argpartition(b['priority'],room[c]-1)[:room[c]];b={k:v[ix] for k,v in b.items()}
                    buckets[c]=b
            if j%20==0:print('AUGMENT_SCAN',j,rows_read,'matched_old',int(seen.sum()),'new_kept',sum(len(b['y']) for b in buckets if b is not None),round(time.monotonic()-start,1),flush=True)
    assert seen.all() and rows_read==194296462,'Every baseline source row must be present and identical'
    nd=D/'natural_confirmation';nd.mkdir(exist_ok=True);nr=sum(len(b['y']) for b in reserved)
    assert nr>1000000
    for k in keys:
        a=np.lib.format.open_memmap(nd/f'{k}.npy',mode='w+',dtype=base[k].dtype,shape=(nr,*base[k].shape[1:]));offset=0
        for b in reserved:a[offset:offset+len(b[k])]=b[k];offset+=len(b[k])
        a.flush();del a
    ny=np.load(nd/'y.npy');nid=np.load(nd/'id.npy');assert len(np.unique(nid))==nr
    natural=dict(rows=nr,support=np.bincount(ny,minlength=C).tolist(),rule='ORIG hash2 and fixed ID priority<0.25, excluding source IDs in all M and XS; no class balancing and no XS pattern exclusion',ids_sha256=hashlib.sha256(np.asarray(nid,dtype='<i8').tobytes()).hexdigest(),previous_source_ids_excluded=len(previous_ids),model_selection_use=False,confirmation_accessed=False)
    (nd/'manifest.json').write_text(json.dumps(natural,indent=2)+'\n');(H/'natural_confirmation_manifest.json').write_text(json.dumps(natural,indent=2)+'\n')
    del reserved,previous_ids,ny,nid
    print('NATURAL_CONFIRMATION_RESERVED',nr,flush=True)
    additions={k:np.concatenate([b[k] for b in buckets if b is not None]) for k in keys+['priority']};sort=np.argsort(additions.pop('priority'),kind='stable');additions={k:v[sort] for k,v in additions.items()};extra=len(additions['y']);assert (split(additions['gh'])==0).all()
    assert len(np.unique(np.concatenate([base['id'],additions['id']])))==n+extra
    out.mkdir(exist_ok=True)
    for k in keys:
        a=np.lib.format.open_memmap(out/f'{k}.npy',mode='w+',dtype=base[k].dtype,shape=(n+extra,*base[k].shape[1:]));a[:n]=base[k];a[n:]=additions[k];a.flush();del a
    np.save(out/'all.npy',np.arange(n+extra,dtype='i8'))
    original_groups=np.unique(np.ascontiguousarray(base['gh']).view('V16').ravel());newgroups=np.unique(np.ascontiguousarray(additions['gh']).view('V16').ravel());new_unique=int((~np.isin(newgroups,original_groups)).sum())
    old_manifest=json.loads((D/'train/manifest.json').read_text());meta=dict(rows=n+extra,old_rows=n,added_rows=extra,support=np.bincount(np.concatenate([base['y'],additions['y']]),minlength=C).tolist(),old_support=support.tolist(),train_population=old_manifest['train_population'],sampling_prior_reference='fixed original M train population, same for matched controls',caps=caps.tolist(),classes=classes,all_old_rows_preserved=True,all_old_rows_matched_and_verified=True,added_train_candidates=train_new_seen.tolist(),added_unique_size_direction_groups_absent_old=new_unique,added_unique_size_direction_groups=len(newgroups),all_additions_hash_partition=0,old_training_ids_sha256=hashlib.sha256(np.asarray(base['id'],dtype='<i8').tobytes()).hexdigest(),new_training_ids_sha256=hashlib.sha256(np.asarray(np.concatenate([base['id'],additions['id']]),dtype='<i8').tobytes()).hexdigest(),source=json.loads((H/'orig_source.json').read_text()),evaluation_cohorts_unchanged=True,confirmation_accessed=False,elapsed=time.monotonic()-start)
    meta['natural_confirmation']=natural
    (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n');(H/'augmentation_manifest.json').write_text(json.dumps(meta,indent=2)+'\n');print('AUGMENTATION_READY',n,extra,n+extra,round(time.monotonic()-start,1),flush=True)
if __name__=='__main__':main()

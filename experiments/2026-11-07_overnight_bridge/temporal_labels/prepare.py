"""Use audited XS quality selection, verified raw timestamps and canonical PPI."""
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
import tables

from core import *


def boundaries():
    def stamp(month):
        return datetime(month//100,month%100,1,tzinfo=timezone.utc).timestamp()
    return np.array([stamp(m) for m in MONTHS+[202506]])


def source_index():
    manifest=json.loads((AUDIT/'manifest.json').read_text())
    assert digest(SOURCE)==manifest['source_sha256']
    meta=np.load(AUDIT/'meta.npy',mmap_mode='r')[:manifest['selected_valid_rows']]
    code=cohorts()['codes']
    lut=np.full(256,-1,dtype='i2');lut[code]=np.arange(len(code))
    ix_all=np.flatnonzero((meta['day']>=20240929) & np.isin(meta['app'],code))
    meta2=meta[ix_all]; days=meta2['day']; bounds=boundaries()
    bucket={k:[] for k in ['row','id','y','month','first','last','hash']}
    excluded_month_boundary=0;label_inspected=0
    with tables.open_file(SOURCE) as h:
        for day in np.unique(days):
            lo,hi=np.searchsorted(days,[day,day+1]);ix=ix_all[lo:hi]
            r=getattr(h.root.flows,'D'+str(day)).read()
            label_inspected+=len(r)
            order=np.argsort(r['ID']);src=order[np.searchsorted(r['ID'][order],meta['id'][ix])]
            assert np.array_equal(r['ID'][src],meta['id'][ix])
            assert np.array_equal(r['APP'][src],meta['app'][ix])
            first,last=r['TIME_FIRST'][src],r['TIME_LAST'][src]
            m1=np.searchsorted(bounds,first,side='right')-1
            m2=np.searchsorted(bounds,last,side='right')-1
            excluded_month_boundary+=np.sum((m1>=0)&(m1<len(MONTHS))&((m1!=m2)|(last<first)))
            good=(m1>=0)&(m1<len(MONTHS))&(m1==m2)&(last>=first)
            if not good.any():
                continue
            ix=ix[good];x=canonical(r['PPI'][src[good]])
            np.testing.assert_array_equal(x,raw_ppi(ix))
            for k,v in [('row',ix),('id',meta['id'][ix]),('month',np.array(MONTHS)[m1[good]]),
                        ('first',first[good]),('last',last[good]),('y',lut[meta['app'][ix]]),('hash',identity(x))]:
                bucket[k].append(v)
    data={k:np.concatenate(v) for k,v in bucket.items()}
    assert len(np.unique(data['id']))==len(data['id'])
    sort=data['hash'].argsort()
    same=np.flatnonzero(data['hash'][sort[1:]]==data['hash'][sort[:-1]])
    for chunk in np.array_split(same,max(1,(len(same)+4095)//4096)):
        # Hash only accelerates grouping. Confirm equality of every neighbor of each tie group.
        np.testing.assert_array_equal(raw_ppi(data['row'][sort[chunk]]),raw_ppi(data['row'][sort[chunk+1]]))
    return data,dict(official_source_sha256=manifest['source_sha256'],audited_valid_rows=manifest['selected_valid_rows'],
                     cohort_rows_inside_window=len(data['id']),cross_month_or_negative_duration=int(excluded_month_boundary),
                     examined_HDF_table_rows_including_other_classes=int(label_inspected),duplicate_digest_pairs_verified=len(same))


def training_pool(data,months):
    ix=np.flatnonzero(np.isin(data['month'],months))
    order=ix[np.lexsort((data['id'][ix],data['hash'][ix]))]
    starts=np.r_[0,np.flatnonzero(data['hash'][order][1:]!=data['hash'][order][:-1])+1]
    low=np.minimum.reduceat(data['y'][order],starts);high=np.maximum.reduceat(data['y'][order],starts)
    sizes=np.diff(np.r_[starts,len(ix)]);conflict=low!=high
    keep=order[starts[~conflict]]
    assert len(np.unique(data['hash'][keep]))==len(keep)
    return keep,dict(labels_inspected=len(ix),unique_inputs=len(starts),conflicting_inputs=int(conflict.sum()),
                     conflicting_rows=int(sizes[conflict].sum()),same_label_extra_rows=int((sizes[~conflict]-1).sum()),
                     retained=len(keep))


def draws(data,keep,origin,seed,arm,budget):
    i=MONTHS.index(origin)
    months=MONTHS[i-2:i+1] if arm=='mix3' else [origin]
    out=[]
    for c in range(20):
        bym=[]
        seed_months=np.random.default_rng([20261107,origin,seed,c,17])
        for m in seed_months.permutation(months):
            bank=keep[(data['y'][keep]==c)&(data['month'][keep]==m)]
            bank=bank[np.argsort(data['id'][bank])]
            rng=np.random.default_rng([20261107,origin,seed,c,int(m)])
            bym.append(rng.permutation(bank))
        need=budget//20
        for j in range(need):
            stream=bym[j%len(bym)]
            assert j//len(bym)<len(stream),(origin,c,months,need)
            out.append(stream[j//len(bym)])
    return np.array(out)


def prepare():
    assert digest(HERE/'PROTOCOL.md')==PROTOCOL_SHA
    target=HERE/'data';target.mkdir(exist_ok=True)
    if (target/'manifest.json').exists():
        man=json.loads((target/'manifest.json').read_text())
        assert man['protocol_sha256']==PROTOCOL_SHA
        for k,v in man['files'].items(): assert digest(target/k)==v
        print('Existing split verified');return
    data,receipt=source_index()
    print('Raw source and all PPI identities verified:',receipt,flush=True)
    fit_indices={o:[] for o in ORIGINS};files={};ledgers=[]
    for origin in ORIGINS:
        i=MONTHS.index(origin);w=MONTHS[i-2:i+1]
        keep,counts=training_pool(data,w)
        for seed in SEEDS:
            nested=[]
            for arm,budget in ARMS:
                ix=draws(data,keep,origin,seed,arm,budget)
                assert np.unique(data['hash'][ix]).size==budget
                if arm=='mix3' and nested: assert np.isin(nested,ix).all()
                if arm=='mix3': nested=ix.tolist()
                fit_indices[origin].append(ix)
                p=target/(arm_name(origin,seed,arm,budget)+'.npz')
                write_npz(p,X=raw_ppi(data['row'][ix]),**{k:v[ix] for k,v in data.items() if k!='row'})
                files[p.name]=digest(p)
                first,last=data['first'][ix].min(),data['last'][ix].max()
                bound=boundaries()[MONTHS.index(origin)+1];assert last<bound
                ledgers.append(dict(origin=origin,seed=seed,arm=arm,fit_n=budget,labels_in_three_month_pool=counts['labels_inspected'],
                    conflicting_rows=counts['conflicting_rows'],same_label_extra_rows=counts['same_label_extra_rows'],
                    pool_unique_unambiguous=counts['retained'],fit_first_utc=datetime.fromtimestamp(first,timezone.utc).isoformat(),
                    fit_last_utc=datetime.fromtimestamp(last,timezone.utc).isoformat(),monthly_fit_support={int(m):int(np.sum(data['month'][ix]==m)) for m in w},fit_per_class=budget//20,target_model_selection_labels=0))
    query_counts=[]
    for month in sorted(set(m for o in ORIGINS for m in query_months(o))):
        past=np.unique(np.concatenate([idx for o,l in fit_indices.items() if o<month for idx in l]))
        ix=np.flatnonzero(data['month']==month);hashes=np.unique(data['hash'][past]);ids=np.unique(data['id'][past])
        seen_id=np.isin(data['id'][ix],ids);seen_hash=np.isin(data['hash'][ix],hashes)
        keep=ix[~(seen_id|seen_hash)]
        pop=np.bincount(data['y'][keep],minlength=20)
        sample=[]
        for c in range(20):
            bank=keep[data['y'][keep]==c];bank=bank[np.argsort(data['id'][bank])]
            rng=np.random.default_rng([20261107,month,c,67])
            sample.extend(rng.choice(bank,min(1500,len(bank)),replace=False))
        s=np.array(sample);cnt=np.bincount(data['y'][s],minlength=20)
        assert (cnt>0).all() and len(np.unique(data['id'][s]))==len(s)
        assert not np.any(np.isin(data['hash'][s],hashes))
        p=target/f'query_{month}.npz'
        write_npz(p,X=raw_ppi(data['row'][s]),population=pop,support=cnt,**{k:v[s] for k,v in data.items() if k!='row'})
        files[p.name]=digest(p)
        query_counts.append(dict(month=month,inside_utc=len(ix),excluded_ids=int(seen_id.sum()),excluded_hash=int(seen_hash.sum()),
             eligible=len(keep),sample=len(s),within_sample_repeated_ppi=len(s)-len(np.unique(data['hash'][s])),population=pop.tolist(),support=cnt.tolist()))
        if month in [202504,202505]:
            # Lookup receipt for exact old benchmark, with an additional strictly future/nonoverlap sensitivity.
            common=ROOT/'experiments/2026-11-01_student_improvements/evaluation_inputs'/f'{COHORT_KEY}_{month}.npz'
            with np.load(common,allow_pickle=False) as z:
                y,full_ids=z['y'],z['id'];xx=canonical(z['X'])
            ordered=np.argsort(data['id']);pos=np.searchsorted(data['id'][ordered],full_ids)
            exists=pos<len(ordered);matched=np.minimum(pos,len(ordered)-1);exists&=data['id'][ordered[matched]]==full_ids
            existing=ordered[matched[exists]]
            assert np.array_equal(data['y'][existing],y[exists])
            for a in np.array_split(np.flatnonzero(exists),max(1,len(existing)//4096)):
                np.testing.assert_array_equal(xx[a],raw_ppi(data['row'][ordered[matched[a]]]))
            cross=np.ones(len(full_ids),bool);cross[exists]=data['month'][existing]!=month
            m_hash=np.isin(identity(xx),hashes);m_id=np.isin(full_ids,ids)
            p=target/f'common_{month}_mask.npz';write_npz(p,id=full_ids,y=y,strict=~(cross|m_hash|m_id),
                cross=cross,seen_hash=m_hash,seen_id=m_id,source_sha=np.array(digest(common)))
            files[p.name]=digest(p);print('Historical common',month,len(full_ids),int((~(cross|m_hash|m_id)).sum()),flush=True)
    write_json(target/'manifest.json',dict(protocol_sha256=PROTOCOL_SHA,source=receipt,files=files,fit_ledger=ledgers,
        monthly_query_ledger=query_counts,classes=cohorts()['classes'],created_utc=datetime.now(timezone.utc).isoformat()))
    print('Temporal splits frozen',[(r['month'],r['sample']) for r in query_counts],flush=True)


if __name__=='__main__':
    prepare()

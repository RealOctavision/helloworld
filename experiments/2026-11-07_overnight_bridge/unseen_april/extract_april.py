"""Sample independent April flows with the same hashed exclusion index as the May S study."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
LEGACY=ROOT/'side_experiments/2026-11-06_specificity53/unused_may'
spec=importlib.util.spec_from_file_location('prior_s',LEGACY/'extract.py')
prior=importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)
sd=prior.sd
prior.SRC=Path('/private/tmp/capstone-s-april-locked/ranges')
MONTH=202504

def extra_refs():
    base=ROOT/'side_experiments/2026-11-05_temporal_robustness/mixed20'
    files=[LEGACY/'s_202505.npz']
    for pattern in ['recent_*.npz','history_*.npz','val_*.npz']:
        files.extend(sorted(base.glob(pattern)))
    ids,keys,refs=[],[],{}
    for path in files:
        with np.load(path) as z:
            ids.append(z['id'])
            keys.append(sd.cur.exact_keys(sd.cur.canonical(z['X'])))
            refs[str(path.relative_to(ROOT))]=dict(rows=len(z['id']),sha256=sd.sha(path))
    return np.unique(np.concatenate(ids)),np.unique(np.concatenate(keys)),refs

def run():
    if (HERE/'sample.json').exists():
        raise RuntimeError('Preserve completed cohort')
    src=sd.read(HERE/'source.json')
    assert src['study_plan_sha256']==sd.sha(HERE/'PLAN.md')
    dtype,type_sha=prior.schema()
    assert all(entry['type_sha']==type_sha for entry in src['days'])
    oldids,oldkeys,priorids,priorkeys,previous_y=prior.index_inputs()
    extra_ids,extra_keys,refs=extra_refs()
    prev_unique_keys=np.unique(priorkeys)
    big=prior.OLD/'secondary_sample/target_ids.i64'
    all_target=np.memmap(big,dtype='<i8',mode='r')
    counts=np.zeros(53,dtype='i8')
    names=sd.read(prior.OLD/'secondary_binding.json')['class_names']
    caps=np.array([25_000 if c in ('default-background','google-www','google-background','youtube') else 2_000 for c in names])
    caps[names.index('google-hangouts')]=2**30
    state=[np.empty(0,dtype=prior.FIELDS) for _ in names]
    rng=np.random.default_rng(2026110704)
    totals=Counter()
    allids=[]
    for i,item in enumerate(src['days']):
        for offset,a in prior.read_day(item,dtype):
            good=sd.month_codes(a['TIME_FIRST'],a['TIME_LAST'],[MONTH])==MONTH
            valid=np.flatnonzero(good)
            v=a[valid]
            ids=v['ID'].astype('i8')
            y=v['APP'].astype('i2')
            keys=sd.cur.exact_keys(sd.cur.canonical(v['PPI']))
            assert ((y>=0)&(y<53)).all()
            allids.append(ids)
            rejected=dict(index_id=sd.contains(ids,oldids),index_ppi=sd.contains(keys,oldkeys),
                          previous_m_id=sd.contains(ids,priorids),previous_m_ppi=sd.contains(keys,prev_unique_keys),
                          extra_id=sd.contains(ids,extra_ids),extra_ppi=sd.contains(keys,extra_keys),
                          all_april_may_m_id=sd.contains(ids,all_target))
            match=rejected['previous_m_id']
            j=np.searchsorted(priorids,ids[match])
            assert np.array_equal(y[match],previous_y[j]) and np.array_equal(keys[match],priorkeys[j])
            keep=~np.logical_or.reduce(list(rejected.values()))
            totals.update({key:int(v.sum()) for key,v in rejected.items()})
            totals.update(rows=len(a),outside=int((~good).sum()),eligible=int(keep.sum()))
            yy=y[keep]
            counts+=np.bincount(yy,minlength=53)
            batch=np.empty(len(yy),dtype=prior.FIELDS)
            batch['priority']=rng.random(len(yy));batch['id']=ids[keep];batch['table']=i
            batch['row']=offset+valid[keep];batch['y']=yy
            for c in np.unique(yy):
                pool=np.concatenate((state[c],batch[yy==c]))
                rank=np.lexsort((pool['id'],pool['priority']))
                state[c]=pool[rank[:caps[c]]]
        print(item['table'],totals['eligible'],flush=True)
    whole=np.concatenate(allids)
    assert len(np.unique(whole))==len(whole)
    pick=np.sort(np.concatenate(state),order=['table','row'])
    n=len(pick)
    data=dict(id=pick['id'].copy(), y=pick['y'].astype('i8'), day=np.empty(n,'i8'),
              X=np.empty((n,3,30),dtype='<i4'), table=pick['table'].copy(),row=pick['row'].copy())
    for i,item in enumerate(src['days']):
        for offset,a in prior.read_day(item,dtype):
            ix=np.flatnonzero((pick['table']==i)&(pick['row']>=offset)&(pick['row']<offset+len(a)))
            v=a[pick['row'][ix]-offset]
            assert np.array_equal(v['ID'],data['id'][ix]) and np.array_equal(v['APP'],data['y'][ix])
            assert np.all(sd.month_codes(v['TIME_FIRST'],v['TIME_LAST'],[MONTH])==MONTH)
            data['day'][ix]=(v['TIME_FIRST']//86400).astype('i8')
            data['X'][ix]=sd.cur.canonical(v['PPI'])
    observed=np.bincount(data['y'],minlength=53)
    assert np.array_equal(observed,np.minimum(caps,counts))
    data['weight']=counts[data['y']]/observed[data['y']]
    assert np.isclose(data['weight'].sum(),counts.sum())
    chosen=sd.cur.exact_keys(data['X'])
    for q,ref in [(data['id'],oldids),(data['id'],all_target),(data['id'],extra_ids),(data['id'],priorids),
                  (chosen,oldkeys),(chosen,prev_unique_keys),(chosen,extra_keys)]:
        assert not sd.contains(q,ref).any()
    path=HERE/'s_202504.npz'
    np.savez_compressed(path,**data)
    sd.dump(HERE/'sample.json',dict(utc=sd.utcnow(),sample=sd.sha(path),dataset_source=sd.sha(HERE/'source.json'),
            protocol=sd.sha(HERE/'PLAN.md'),extractor=sd.sha(__file__),previous_extractor=sd.sha(LEGACY/'extract.py'),
            previous_manifest=sd.sha(prior.OLD/'secondary_index/index_manifest.json'),extra=refs,
            old_index_rows=len(oldids),prior_m_rows=len(priorids),complete_m_2months=len(all_target),totals=dict(totals),
            sampled=n,names=names,eligible_by_class=counts.tolist(),sample_by_class=observed.tolist(),
            days=len(np.unique(data['day'])),selected_overlap=0,within_sample_same_ppi=n-len(np.unique(chosen))))
    print('sample ready; no model readout',n,flush=True)

if __name__=='__main__':run()

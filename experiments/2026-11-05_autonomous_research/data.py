"""Prepare fixed E2 temporal comparisons and E1 natural-frequency calibration inputs.

Read-only canonical XS cache. No training, test scores, raw identifiers or network.
Labels curate only each permitted training period. Future evaluation inputs are used
solely for exact-key exclusion, disclosed as retrospective input-aware separation.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
import time
import numpy as np
import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'inputs'
OLD=ROOT/'experiments/2026-10-30_midterm_restart'
AUDIT=ROOT/'experiments/2026-10-28_data_audit'
Q1=ROOT/'experiments/2026-11-02_q1_teacher_kd'
_spec=importlib.util.spec_from_file_location('midterm_data_helpers',OLD/'data.py')
_helpers=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_helpers)
canonical,exact_keys,contains,curate=[getattr(_helpers,k)for k in ['canonical','exact_keys','contains','curate']]
SEEDS=[401,402]
CAP=200
CUTOFF=datetime(2025,3,25,tzinfo=timezone.utc).timestamp()
HOLDOUT_CUTOFF=datetime(2025,3,29,tzinfo=timezone.utc).timestamp()
END=datetime(2025,4,1,tzinfo=timezone.utc).timestamp()

def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)
def load(path):
    with np.load(path,allow_pickle=False)as d:return dict(d)
def sub(d,ix):return {k:v[ix]for k,v in d.items()}
def counts(y):return np.bincount(y,minlength=20).astype(int).tolist()
def sample_natural(d,maximum,seed):
    if len(d['y'])<=maximum:return d
    ix=np.sort(np.random.default_rng(seed).choice(len(d['y']),maximum,replace=False))
    return sub(d,ix)
def summary(d):
    return dict(rows=len(d['y']),class_counts=counts(d['y']),
        day_counts={str(k):int(v)for k,v in zip(*np.unique(d['day'],return_counts=True))},
        source_month_counts={str(k):int(v)for k,v in zip(*np.unique(d['month'],return_counts=True))},
        min_time_first=float(d['time_first'].min())if len(d['y'])else None,
        max_time_last=float(d['time_last'].max())if len(d['y'])else None)
def save(name,d):
    path=OUT/name
    d={k:np.asarray(v)for k,v in d.items()}
    d['X']=d['X'].astype('f4');d['y']=d['y'].astype('i8');d['id']=d['id'].astype('i8')
    assert d['X'].shape==(len(d['y']),3,30) and np.isfinite(d['X']).all()
    assert np.array_equal(d['X'],canonical(d['X']))
    assert len(np.unique(d['id']))==len(d['id']) and np.all((0<=d['y'])&(d['y']<20))
    tmp=path.with_suffix('.npz.tmp')
    with tmp.open('wb')as f:np.savez_compressed(f,**d)
    tmp.replace(path)
    return dict(path=str(path.relative_to(HERE)),sha256=digest(path),**summary(d))
def drop(d,ids,keys):
    ii=~(np.isin(d['id'],ids)|contains(exact_keys(d['X']),keys))
    return sub(d,ii),dict(input_rows=len(ii),excluded_rows=int((~ii).sum()),retained_rows=int(ii.sum()))
def curation(d):
    keep,_,report=curate(d['X'],d['y'],d['id'])
    return sub(d,keep),report

def allocation(available,total):
    # Equal months among months with remaining support; deterministic Jan/Feb/Mar tie order.
    a=np.zeros(3,dtype='i8');available=np.asarray(available)
    for _ in range(int(total)):
        eligible=np.flatnonzero(a<available)
        if not len(eligible):raise ValueError('Insufficient month support')
        j=eligible[np.argmin(a[eligible])];a[j]+=1
    return a

def main():
    started=time.time();OUT.mkdir(exist_ok=True)
    final=OUT/'manifest.json'
    if final.exists():
        m=read(final)
        if m['data_code_sha256']!=digest(Path(__file__)):raise ValueError('Prepared data code changed')
        for a in m['artifacts'].values():
            if digest(HERE/a['path'])!=a['sha256']:raise ValueError('Prepared artifact changed')
        print(json.dumps(dict(state='already_prepared',artifacts=len(m['artifacts']))));return
    cfg=read(OLD/'config.json');co=cfg['cohorts']['google_only20'];am=read(AUDIT/'manifest.json')
    source=ROOT/cfg['source']
    if digest(source)!=cfg['source_sha256']:raise ValueError('Source checksum changed')
    meta=np.load(AUDIT/'meta.npy',mmap_mode='r')[:am['selected_valid_rows']]
    rawppi=np.load(AUDIT/'ppi.npy',mmap_mode='r')[:len(meta)]
    take=np.flatnonzero(np.isin(meta['app'],co['codes'])&np.isin(meta['day']//100,[202501,202502,202503]))
    mm=meta[take];lookup=np.full(256,-1,dtype='i8');lookup[co['codes']]=np.arange(20)
    d=dict(X=canonical(rawppi[take].transpose(0,2,1)),y=lookup[mm['app']],id=mm['id'].astype('i8'),day=mm['day'].astype('i4'),month=(mm['day']//100).astype('i4'))
    order=np.argsort(d['id']);sorted_ids=d['id'][order];seen=np.zeros(len(order),bool)
    tf=np.empty(len(order),dtype='f8');tl=np.empty(len(order),dtype='f8')
    with tables.open_file(source,'r')as h:
        for t in sorted(h.root.flows._f_iter_nodes(),key=lambda n:n.name):
            if not '202501'<=t.name[1:7]<='202503':continue
            ids=t.col('ID');pos=np.searchsorted(sorted_ids,ids);safe=np.minimum(pos,len(sorted_ids)-1)
            found=(pos<len(sorted_ids))&(sorted_ids[safe]==ids)
            if not found.any():continue
            dest=order[pos[found]];ix=np.flatnonzero(found)
            tf[dest]=t.read_coordinates(ix,field='TIME_FIRST');tl[dest]=t.read_coordinates(ix,field='TIME_LAST');seen[dest]=True
    assert seen.all() and np.isfinite(tf).all() and np.isfinite(tl).all() and np.all(tl>=tf)
    d['time_first']=tf;d['time_last']=tl
    original=summary(d)
    # Reuse previously audited input-only exclusion universe (all three tasks' fixed eval + val).
    prior_file=ROOT/'experiments/2026-11-02_overnight_scaling/inputs/heldout_exclusions.npz'
    previous=load(prior_file);frozen_ids=previous['id'].astype('i8');frozen_keys=previous['canonical_keys']
    clean,external_drop=drop(d,frozen_ids,frozen_keys)
    # Common natural-frequency future development block is frozen before train sampling/curation.
    dev_mask=(clean['day']>=20250325)&(clean['day']<=20250331)&(clean['time_first']>=CUTOFF)&(clean['time_last']<END)
    validation=sample_natural(sub(clean,dev_mask),100000,2026110501)
    if not len(validation['y']):raise ValueError('Empty common March development block')
    validation_keys=np.unique(exact_keys(validation['X']))
    before=clean['time_last']<CUTOFF
    train_raw=sub(clean,before)
    train_raw,dev_drop=drop(train_raw,validation['id'],validation_keys)
    period={
       'january':sub(train_raw,train_raw['month']==202501),
       'march':sub(train_raw,train_raw['month']==202503),
       'q1mix':train_raw}
    pools={};curations={}
    for name,data in period.items():
        pools[name],curations[name]=curation(data)
        curations[name]['allowed_label_period']=name
        curations[name]['raw_class_counts']=counts(data['y'])
        curations[name]['clean_class_counts']=counts(pools[name]['y'])
    support=np.asarray([counts(v['y'])for v in pools.values()]);target=np.minimum(support.min(axis=0),CAP)
    if np.any(target<=0):raise ValueError(f'Class absent from a period: {target}')
    artifacts={};artifacts['e2_validation']=save('e2_validation_march_late.npz',validation)
    train_checks=[]
    for seed in SEEDS:
        for name,pool in pools.items():
            selected=[];allocations={}
            for c,n in enumerate(target):
                if name=='q1mix':
                    month_indices=[np.flatnonzero((pool['y']==c)&(pool['month']==mo))for mo in [202501,202502,202503]]
                    nn=allocation([len(ix)for ix in month_indices],n)
                    allocations[co['classes'][c]]=dict(zip(['202501','202502','202503'],map(int,nn)))
                    for mo,ix,nm in zip([202501,202502,202503],month_indices,nn):
                        rng=np.random.default_rng(np.random.SeedSequence([seed,c,mo]));selected.extend(rng.permutation(ix)[:nm])
                else:
                    mo=202501 if name=='january'else 202503
                    ix=np.flatnonzero(pool['y']==c);rng=np.random.default_rng(np.random.SeedSequence([seed,c,mo]));selected.extend(rng.permutation(ix)[:n])
            tr=sub(pool,np.asarray(selected,dtype='i8'))
            assert counts(tr['y'])==target.tolist()
            assert len(np.unique(exact_keys(tr['X'])))==len(tr['y'])
            assert not contains(exact_keys(tr['X']),validation_keys).any()
            assert not contains(exact_keys(tr['X']),frozen_keys).any()
            assert not np.isin(tr['id'],validation['id']).any()
            assert float(tr['time_last'].max())<float(validation['time_first'].min())
            key=f'e2_{name}_s{seed}';artifacts[key]=save(f'{key}.npz',tr)
            artifacts[key]['month_allocation']=allocations
            train_checks.append(dict(dataset=key,validation_id_overlap=0,validation_ppi_overlap=0,frozen_eval_ppi_overlap=0,training_unique_ppi=True,strict_absolute_time_order=True))
    # E1 calibrates existing Q1 models. Exclude both actual Q1 train selections, old validation and all old query inputs.
    qpool=load(Q1/'inputs/google_only20_pool.npz');selections=load(Q1/'inputs/selections.npz')
    qi=np.unique(np.concatenate([selections[f'google_q1matched5000_s{s}']for s in [301,302]]))
    old_ids=qpool['id'][qi].astype('i8');old_keys=np.unique(exact_keys(qpool['X'][qi]))
    e1,e1_drop=drop(clean,old_ids,old_keys)
    e1_blocks={
       'fit_pre0325':sub(e1,e1['time_last']<CUTOFF),
       'tune_0325_0328':sub(e1,(e1['day']>=20250325)&(e1['day']<=20250328)&(e1['time_first']>=CUTOFF)&(e1['time_last']<HOLDOUT_CUTOFF)),
       'holdout_0329_0331':sub(e1,(e1['day']>=20250329)&(e1['day']<=20250331)&(e1['time_first']>=HOLDOUT_CUTOFF)&(e1['time_last']<END))}
    # Preserve the final block's natural repeats; drop matching groups only from earlier blocks.
    hk=np.unique(exact_keys(e1_blocks['holdout_0329_0331']['X']))
    e1_blocks['tune_0325_0328'],e1_tune_drop=drop(e1_blocks['tune_0325_0328'],e1_blocks['holdout_0329_0331']['id'],hk)
    tk=np.unique(exact_keys(e1_blocks['tune_0325_0328']['X']))
    e1_blocks['fit_pre0325'],e1_fit_drop=drop(e1_blocks['fit_pre0325'],np.concatenate([e1_blocks['holdout_0329_0331']['id'],e1_blocks['tune_0325_0328']['id']]),np.union1d(hk,tk))
    e1_population={name:summary(a)for name,a in e1_blocks.items()}
    for j,(name,a)in enumerate(e1_blocks.items()):
        a=sample_natural(a,100000 if name=='fit_pre0325'else 50000,2026110510+j)
        assert not contains(exact_keys(a['X']),old_keys).any()
        assert not contains(exact_keys(a['X']),frozen_keys).any()
        artifacts[f'e1_{name}']=save(f'e1_natural_{name}.npz',a)
    # Pooled priors are aggregate counts only; no label-conditioned resampling.
    validation_summary=summary(validation)
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='prepared_no_training',classes=co['classes'],codes=co['codes'],seeds=SEEDS,
       input_schema=dict(X='float32 canonical raw [N,3,30] IPT_ms,DIR,SIZE_bytes',y='int64 class index',id='int64 source flow ID',day='int32 original table YYYYMMDD',month='int32 original table YYYYMM',time_first='float64 Unix seconds',time_last='float64 Unix seconds'),
       source=str(source.relative_to(ROOT)),source_sha256=digest(source),source_rows_total=am['source_rows'],
       data_code_sha256=digest(Path(__file__)),canonical_code_sha256=digest(OLD/'data.py'),cache_manifest_sha256=digest(AUDIT/'manifest.json'),
       exclusion_source=str(prior_file.relative_to(ROOT)),exclusion_source_sha256=digest(prior_file),
       e2=dict(cap=CAP,class_counts=target.tolist(),total_rows=int(target.sum()),balanced=bool(np.all(target==target[0])),
         candidate_support_cap1000=np.minimum(support.min(axis=0),1000).tolist(),
         actual_cutoff_utc='2025-03-25T00:00:00Z',validation_end_exclusive_utc='2025-04-01T00:00:00Z',
         curation=curations,external_input_exclusion=external_drop,validation_input_exclusion=dev_drop,validation=validation_summary,
         selection_policy='Common natural-frequency March25-31 block; downstream runner selection rule must be frozen separately before fitting.',
         q1_sampling='Per class equal month allocation subject to available support, Jan/Feb/Mar tie order; sample without replacement with SeedSequence(seed,class_index,month).',
         strict_time_check='Every selected training TIME_LAST < every common validation TIME_FIRST',checks=train_checks),
       e1=dict(original_q1_population=original,eligible_after_frozen_exclusion=summary(clean),eligible_after_old_q1_training_exclusion=summary(e1),
         existing_training_union_rows=len(qi),existing_training_exclusion=e1_drop,
         old_q1_input_hashes={str(p.relative_to(ROOT)):digest(p)for p in [Q1/'inputs/google_only20_pool.npz',Q1/'inputs/selections.npz',Q1/'inputs/google_only20_validation.npz']},
         blocks_before_subsampling=e1_population,tune_key_exclusion=e1_tune_drop,fit_key_exclusion=e1_fit_drop,
         sampling='Uniform flows without replacement, no per-class quotas. Keep natural repeat multiplicities within each block. When capped, report sample and eligible population counts.',
         prior_warning='Eligibility-conditioned priors differ from original Q1 priors and are not a measured deployment prior.',
         temporal_warning='Existing teacher/CE/KD trained through March31: these are record/key-disjoint retrospective calibration blocks, not future unseen deployment.'),
       artifacts=artifacts,limitations=[
         'April/May and other prior query PPI/IDs are used only for input exclusion, never scores or query labels for selection. This is retrospective input-aware separation.',
         'Curation is within each permitted label period; Q1 and March may remove conflicts unknown in January. Differences therefore include as-of data curation.',
         'Twenty classes retained; class-specific counts are shared across all E2 periods. Scarce March classes cap their common budgets; no duplication fills deficits.',
         'Raw original natural frequency is preserved only conditional on exclusions/time blocks and optional uniform flow sampling.',
         'No client/session independence claim; source CID rotation and collection correlations remain.',
         'All study periods were inspected earlier in this project; no new blind future test is created.',
         'E1 and E2 input artifacts may share development records because they answer exploratory questions; they are not independent confirmation studies.'],
       elapsed_seconds=time.time()-started)
    dump(final,manifest)
    print(json.dumps(dict(state=manifest['state'],e2_counts=target.tolist(),e2_rows=int(target.sum()),e2_validation=validation_summary,e1_blocks=e1_population,artifacts=len(artifacts),seconds=manifest['elapsed_seconds']),ensure_ascii=False),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.parse_args();main()

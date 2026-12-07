"""Freeze source availability, support banks and hash samples before E7 inference."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,importlib.util,json,time
import numpy as np
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1];AUDIT=ROOT/'experiments/2026-10-28_data_audit';LEGACY=ROOT/'experiments/2026-10-30_midterm_restart'
_spec=importlib.util.spec_from_file_location('e7_old_data',LEGACY/'data.py');old=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(old)
canonical,keys,contains,curate=[getattr(old,k)for k in ['canonical','exact_keys','contains','curate']]
CANDIDATES=[dict(id='202408_to_202409',old=[20240601,20240630],recent=[20240801,20240824],future=[20240901,20240930],fallback=False),dict(id='202411_to_202412',old=[20240901,20240930],recent=[20241101,20241124],future=[20241201,20241231],fallback=False),dict(id='202501_to_202502',old=[20241101,20241130],recent=[20250101,20250124],future=[20250201,20250228],fallback=True)]
SEEDS=[401,402];MAX_QUERY=20000

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.npz.tmp');d=dict(d);d['X']=d['X'].astype('f4');d['id']=d['id'].astype('i8');d['y']=d['y'].astype('i8')
 with tmp.open('wb')as f:np.savez_compressed(f,**d)
 tmp.replace(p);return dict(path=str(p.relative_to(HERE)),sha256=sha(p),rows=len(d['y']),class_counts=counts(d['y']),days={str(k):int(v)for k,v in zip(*np.unique(d['day'],return_counts=True))})
def counts(y):return np.bincount(y,minlength=20).astype(int).tolist()
def sub(d,ix):return {k:v[ix]for k,v in d.items()}
def hash_values(ids,namespace):
 salt=np.uint64(int.from_bytes(hashlib.sha256(('E7-fixed-uniform-flow-'+namespace).encode()).digest()[:8],'little'))
 with np.errstate(over='ignore'):
  z=ids.astype('u8')^salt;z=z+np.uint64(0x9E3779B97F4A7C15);z=(z^(z>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9);z=(z^(z>>np.uint64(27)))*np.uint64(0x94D049BB133111EB);return z^(z>>np.uint64(31))
def shortfalls(c,quota,classes):return [dict(service=s,available=int(n),required=int(q))for s,n,q in zip(classes,c,quota)if n<q]
def main():
 started=time.perf_counter();OUT.mkdir(exist_ok=True);final=OUT/'manifest.json'
 if final.exists():
  m=read(final)
  for relative,h in m['preparation_code_sha256'].items():assert sha(ROOT/relative)==h
  for a in m['artifacts']:
   assert sha(HERE/a['path'])==a['sha256']
  print(json.dumps(dict(state='already_prepared',eligible=m['eligible_origins'])));return
 cfg=read(LEGACY/'config.json');classes=cfg['cohorts']['google_only20']['classes'];codes=cfg['cohorts']['google_only20']['codes'];quota=np.full(20,200,dtype='i8');quota[classes.index('google-hangouts')]=47
 code_files=[Path(__file__),HERE/'rolling_backtest.py',LEGACY/'data.py']
 p=dict(created_utc=datetime.now(timezone.utc).isoformat(),classes=classes,codes=codes,quota=quota.tolist(),candidates=CANDIDATES,seeds=SEEDS,
  origin_selection='First two fixed candidates; if fewer than two eligible, try the single predeclared January fallback once. Eligibility uses source availability only, never model scores. No other month search.',
  source_curation='Separate permitted old/recent source periods; before label curation, remove complete old-retention-query exact PPI groups from both. Quarantine within-period conflicting labels and collapse same-label repeats to minimum source-ID. Freeze recent support, then exclude every selected recent support key from old source candidates, independent of labels, before old support sampling.',
  support_sampling='Class quota fixed:19*200+47Hangouts=3847. Per-source SeedSequence(seed,class_index,origin recent start,0old/1recent) permutation. R75 prefix k=floor(.75*n+.5). R75-only and R75+old share identical recent rows. Old sample n_c retained to record the3847+3847 candidate support budget; R75+old uses first n_c-k.',
  policies=['R100','R75-only','R75+old'],policy_history='75% was selected using February/March development after E4 outcomes. This backtest fixes it with no new tuning.',
  queries=dict(max_rows=MAX_QUERY,sampling='SplitMix64 of globally unique source ID XOR SHA256 namespace salt; take smallest hashes, no class quotas. Old query sampled before support selection. Future query sample frozen from inputs without consulting model outputs.',exclusion='After every bank is frozen, remove query rows sharing any ID or exact canonical PPI with the common union of all banks/seeds. Do not refill to20k and never filter support by future query inputs. Old retention query was already split before support. This is retrospective input-aware query conditioning, not blind collection.'),
  representation='Fixed public448 GeM before refinement, L2normalize, cosine1NN, source-ID ascending exact ties. No backbone/head fitting or new labels.',
  metrics=['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy','per-class precision/recall/F1/support'],bootstrap=dict(draws=1000,seed=2026110507,unit='Original table-day cluster; same sampled day weights for all arms and fixed seeds within each query population; conditional descriptive95% intervals, not environment uncertainty.'),
  source=dict(hdf5=cfg['source'],hdf5_sha256_from_audit=cfg['source_sha256'],cache='Audit integer PPI cache; only fixed required periods are selected. No new full-HDF scan or whole-month embedding storage.',missing_source_days=read(ROOT/'research/2026-09-22_plan_support/data/inspection.json')['missing_dates']),
  preparation_code_sha256={str(f.relative_to(ROOT)):sha(f)for f in code_files},
  limitations=['All periods were available and inspected in prior research; retrospective rolling robustness check, not new blind or external-environment confirmation.',
   '3847 is active full-bank capacity, not all label accesses. Full permitted periods are label-curated, old/recent candidate budgets differ from active subsets, and prior policy selection used development labels.',
   'Source eligibility conditions the conclusions on periods with adequate20-class support. Missing origins are retained, not replaced beyond the single fixed fallback.',
   'Natural scores describe the fixed20-service hash-sampled population after common input exclusion; no minority upsampling or after-score enlargement.',
   'Query class may be absent; fixed20-class macro includes zero for absent classes under existing convention. Report class counts explicitly.',
   'Two source seeds and day bootstrap do not establish independent origins, session separation or new-network generalization.'])
 dump(OUT/'protocol.json',p)
 am=read(AUDIT/'manifest.json');expected=read(LEGACY/'prepared/manifest.json')['cache_sha256']
 cache_hash={name:sha(AUDIT/name)for name in ['meta.npy','ppi.npy']}
 assert cache_hash==expected,'Audited cache changed'
 meta=np.load(AUDIT/'meta.npy',mmap_mode='r')[:am['selected_valid_rows']];ppi=np.load(AUDIT/'ppi.npy',mmap_mode='r')[:len(meta)];lut=np.full(256,-1,dtype='i8');lut[codes]=np.arange(20)
 def indices(period):return np.flatnonzero((meta['day']>=period[0])&(meta['day']<=period[1])&np.isin(meta['app'],codes))
 def data(ix):
  mm=meta[ix];return dict(X=canonical(ppi[ix].transpose(0,2,1)),y=lut[mm['app']],id=mm['id'].astype('i8'),day=mm['day'].astype('i4'))
 def hash_query(ix,namespace):
  selected=ix[np.argsort(hash_values(meta['id'][ix],namespace),kind='stable')[:MAX_QUERY]];return data(selected)
 origins=[];artifacts=[];eligible=[]
 for origin in CANDIDATES:
  if origin['fallback']and len(eligible)>=2:break
  oid=origin['id'];old_ix=indices(origin['old']);recent_ix=indices(origin['recent']);future_ix=indices(origin['future']);oq=hash_query(old_ix,oid+'-old');fq=hash_query(future_ix,oid+'-future')
  rawcounts=dict(old=counts(lut[meta['app'][old_ix]]),recent=counts(lut[meta['app'][recent_ix]]));queries=dict(old=dict(raw_rows=len(old_ix),sampled_rows=len(oq['id']),sampled_counts=counts(oq['y'])),future=dict(raw_rows=len(future_ix),sampled_rows=len(fq['id']),sampled_counts=counts(fq['y'])))
  audit=dict(**origin,raw_source_counts=rawcounts,query_sampling_before_support=queries,status='preparing',shortfalls=[])
  audit['shortfalls']=shortfalls(rawcounts['old'],quota,classes)+shortfalls(rawcounts['recent'],quota,classes)
  if audit['shortfalls']:
   audit['status']='ineligible_raw_support';origins.append(audit);print(json.dumps(dict(stage='availability',origin=oid,status=audit['status'],shortfalls=audit['shortfalls'])),flush=True);continue
  oqkeys=np.unique(keys(oq['X']));pools={};curations={}
  for period,ix in [('old',old_ix),('recent',recent_ix)]:
   d=data(ix);keep=~(np.isin(d['id'],oq['id'])|contains(keys(d['X']),oqkeys));removed=int((~keep).sum());d=sub(d,keep);ii,_,c=curate(d['X'],d['y'],d['id']);pools[period]=sub(d,ii);curations[period]=dict(**c,old_query_group_excluded=removed,clean_class_counts=counts(pools[period]['y']))
  audit['curation']=curations;audit['shortfalls']=shortfalls(curations['old']['clean_class_counts'],quota,classes)+shortfalls(curations['recent']['clean_class_counts'],quota,classes)
  if audit['shortfalls']:
   audit['status']='ineligible_curated_support';origins.append(audit);print(json.dumps(dict(stage='availability',origin=oid,status=audit['status'],shortfalls=audit['shortfalls'])),flush=True);continue
  recent={}
  for seed in SEEDS:
   chosen=[]
   for c,n in enumerate(quota):
    ix=np.flatnonzero(pools['recent']['y']==c);rng=np.random.default_rng(np.random.SeedSequence([seed,c,origin['recent'][0],1]));chosen.extend(rng.permutation(ix)[:n])
   recent[seed]=sub(pools['recent'],np.asarray(chosen,dtype='i8'))
  selected_recent_keys=np.unique(np.concatenate([keys(d['X'])for d in recent.values()]));old_keep=~contains(keys(pools['old']['X']),selected_recent_keys);audit['old_candidate_recent_key_exclusions']=int((~old_keep).sum());pools['old']=sub(pools['old'],old_keep);audit['old_clean_after_recent_key_exclusion_counts']=counts(pools['old']['y']);audit['shortfalls']=shortfalls(audit['old_clean_after_recent_key_exclusion_counts'],quota,classes)
  if audit['shortfalls']:
   audit['status']='ineligible_old_after_asof_group_separation';origins.append(audit);continue
  banks=[];bank_arrays=[];candidate_budgets={}
  for seed in SEEDS:
   oldchosen=[]
   for c,n in enumerate(quota):
    ix=np.flatnonzero(pools['old']['y']==c);rng=np.random.default_rng(np.random.SeedSequence([seed,c,origin['recent'][0],0]));oldchosen.extend(rng.permutation(ix)[:n])
   oldfull=sub(pools['old'],np.asarray(oldchosen,dtype='i8'));rec=recent[seed];ri=[];oi=[]
   for c,n in enumerate(quota):
    k=int(np.floor(.75*n+.5));ri.extend(np.flatnonzero(rec['y']==c)[:k]);oi.extend(np.flatnonzero(oldfull['y']==c)[:n-k])
   rec75=sub(rec,np.asarray(ri,dtype='i8'));old25=sub(oldfull,np.asarray(oi,dtype='i8'));replay={k:np.concatenate([rec75[k],old25[k]])for k in rec75}
   assert len(rec['y'])==3847 and len(rec75['y'])==2885 and len(replay['y'])==3847
   assert set(rec75['id'])<=set(rec['id'])and set(rec75['id'])<=set(replay['id'])and len(np.unique(keys(replay['X'])))==3847
   candidate_budgets[str(seed)]=dict(recent_selected=3847,old_selected=3847,distinct_candidate_label_ids=len(np.union1d(rec['id'],oldfull['id'])),R100_active=3847,R75_only_active=2885,R75_old_active=3847,R75_old_recent=2885,R75_old_old=962)
   for arm,d in [('R100',rec),('R75-only',rec75),('R75+old',replay)]:
    d=sub(d,np.argsort(d['id'],kind='stable'));record=save(OUT/'supports'/oid/f'{arm}_s{seed}.npz',d);record.update(arm=arm,seed=seed);banks.append(record);artifacts.append(record);bank_arrays.append(d)
  # Support files are now immutable; future inputs have not entered any support operation.
  union_ids=np.unique(np.concatenate([d['id']for d in bank_arrays]));union_keys=np.unique(np.concatenate([keys(d['X'])for d in bank_arrays]));query_records={}
  for qname,q in [('old_retention',oq),('future',fq)]:
   original_ids=q['id'].copy();keep=~(np.isin(q['id'],union_ids)|contains(keys(q['X']),union_keys));d=sub(q,keep);assert not contains(keys(d['X']),union_keys).any()and not np.isin(d['id'],union_ids).any()
   record=save(OUT/'queries'/oid/f'{qname}.npz',d);record.update(sampled_before_exclusion=len(q['y']),common_union_excluded=int((~keep).sum()),missing_classes=[classes[c]for c,n in enumerate(record['class_counts'])if n==0],rare_below20=[dict(service=classes[c],n=n)for c,n in enumerate(record['class_counts'])if n<20]);query_records[qname]=record;artifacts.append(record)
   selpath=OUT/'queries'/oid/f'{qname}_selection_ids.npz';selpath.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(selpath,sampled_id=original_ids,retained_id=d['id']);artifacts.append(dict(path=str(selpath.relative_to(HERE)),sha256=sha(selpath)))
  audit.update(status='eligible_frozen',banks=banks,queries=query_records,candidate_support_budgets=candidate_budgets,future_inputs_used_for_training=False,common_union_id_count=len(union_ids),common_union_ppi_keys=len(union_keys));origins.append(audit);eligible.append(oid)
  print(json.dumps(dict(stage='availability',origin=oid,status=audit['status'],query_counts={k:r['class_counts']for k,r in query_records.items()},query_n={k:r['rows']for k,r in query_records.items()})),flush=True)
  del pools,bank_arrays,oldfull,rec,rec75,old25,replay
 m=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='prepared_before_model_readout',protocol_sha256=sha(OUT/'protocol.json'),preparation_code_sha256=p['preparation_code_sha256'],cache_sha256=cache_hash,source_audit_manifest_sha256=sha(AUDIT/'manifest.json'),eligible_origins=eligible,origin_records=origins,artifacts=artifacts,no_model_readout_performed=True,elapsed_seconds=time.perf_counter()-started)
 dump(final,m);print(json.dumps(dict(stage='prepared',eligible_origins=eligible,origin_statuses={r['id']:r['status']for r in origins},elapsed_seconds=m['elapsed_seconds'])),flush=True)

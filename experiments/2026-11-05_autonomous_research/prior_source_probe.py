"""E1b past-prior source sensitivity. Cached logits only; no model execution.

One new prior: every audited-valid source flow in original Q1 partitions with
stored TIME_LAST <2025-03-25UTC, retaining prior training/guard records and natural
repeats. No later-period labels, deduplication or conflict quarantine form it.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,csv,hashlib,json,time
import numpy as np
import tables
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'prior_source_probe';E1=HERE/'calibration';AUDIT=ROOT/'experiments/2026-10-28_data_audit';Q1=ROOT/'experiments/2026-11-02_q1_teacher_kd'
CUTOFF=datetime(2025,3,25,tzinfo=timezone.utc).timestamp();POLICIES=['raw','original_e1_selected','past_valid_selected','past_valid_lambda1'];TAIL=['google-hangouts','google-drive','google-photos']

def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def load(p,fields=None):
 with np.load(p,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
def save(p,**data):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.npz.tmp')
 with tmp.open('wb')as f:np.savez_compressed(f,**data)
 tmp.replace(p)
def csvsave(p,rows):
 if not rows:return
 with p.open('w',newline='')as f:w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def score(y,pred):
 cm=np.bincount(y*20+pred,minlength=400).reshape(20,20);return from_cm(cm)
def from_cm(cm):
 cm=np.asarray(cm,dtype='f8');support=cm.sum(-1);pp=cm.sum(-2);tp=np.diagonal(cm,axis1=-2,axis2=-1);den=support+pp;f=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0);eq=np.divide(cm,support[..., :,None],out=np.zeros_like(cm),where=support[..., :,None]>0);et=np.diagonal(eq,axis1=-2,axis2=-1);ed=eq.sum(-1)+eq.sum(-2);ef=np.divide(2*et,ed,out=np.zeros_like(et),where=ed>0)
 if cm.ndim>2:return np.stack([f.mean(-1),ef.mean(-1),tp.sum(-1)/np.maximum(cm.sum((-1,-2)),1)],axis=-1)
 precision=np.divide(tp,pp,out=np.zeros(20),where=pp>0);recall=np.divide(tp,support,out=np.zeros(20),where=support>0)
 return dict(n=int(cm.sum()),natural_macro_f1=float(f.mean()),uniform_macro_f1=float(ef.mean()),accuracy=float(tp.sum()/cm.sum()),balanced_accuracy=float(recall.mean()),support=support.astype(int).tolist(),precision=precision.tolist(),recall=recall.tolist(),per_class_f1=f.tolist(),false_positives=(pp-tp).astype(int).tolist(),confusion=cm.astype(int).tolist())
def effective(job):
 a=np.asarray(job['training_class_counts'],float)*np.asarray(job['training_class_weights'],float);return a/a.sum()
def cached(job,name,verify_only=False):
 path=E1/'logits'/job['id']/f'{name}.npz';meta_path=path.with_suffix('.json');meta=read(meta_path)
 assert sha(path)==meta['logits_sha256']and meta['job']==job['id']and meta['checkpoint_sha256']==job['checkpoint_sha256']and meta['classes']==job['classes']
 if verify_only:return dict(path=str(path.relative_to(ROOT)),sha256=meta['logits_sha256'],metadata_path=str(meta_path.relative_to(ROOT)),metadata_sha256=sha(meta_path),rows=meta['rows'])
 a=load(path,['id','y','logits']);assert a['logits'].shape==(len(a['y']),20)and np.isfinite(a['logits']).all();return a

def freeze():
 OUT.mkdir(exist_ok=True);oldp=read(E1/'protocol.json');contract=read(E1/'data_contract.json');oldsel=read(E1/'selection.json');jobs=oldp['jobs'];classes=jobs[0]['classes']
 p=dict(experiment='E1b_one_past_valid_prior',classes=classes,jobs=jobs,original_e1_protocol_sha256=sha(E1/'protocol.json'),original_e1_selection_sha256=sha(E1/'selection.json'),original_e1_data_contract_sha256=sha(E1/'data_contract.json'),original_e1_guard_amendment_sha256=sha(E1/'guard_amendment.json'),
  prior=dict(definition='All audited input-quality-valid flows in original Q1 partitions with stored TIME_LAST<cutoff; retain old training/guard/query IDs and natural repeated canonical PPI multiplicities. No within-period dedup or label conflict quarantine, no post-cutoff labels or full-Q1 prior.',cutoff_utc='2025-03-25T00:00:00Z',cutoff_unix=CUTOFF,source_fields='Native HDF5 ID and TIME_LAST only; APP/day/quality membership from audited meta cache.',time_semantics='Hour-clipped stored TIME_LAST predicate, not recovered raw-PCAP timing.',smoothing_add_count=.5),
  lambda_grid=oldp['alpha_grid'],formula='z+lambda*(log((past_valid_counts+.5)/(N+20*.5))-log(normalize(training_counts*training_class_weights)))',
  selection=dict(tune='Existing E1 tune March25-28 cached logits/labels',guard='Original February3933 cached logits/labels',guard_limit=.02,rule='Max tune natural_macro_f1 among original-validation uniformF1 drop<=2pp; ties higher accuracy then smaller lambda.',holdout_or_future_used=False),
  evaluation=dict(datasets=['calibration_holdout','202504','202505'],policies=POLICIES,tail_services=TAIL,no_january='January contributes aggregate labels to the prior and is not evaluated.'),
  cache_manifest={j['id']:{name:cached(j,name,True)for name in ['tune','existing_validation','calibration_holdout','202504','202505']}for j in jobs},
  bootstrap=dict(seed=20261105,draws=1000,months=['202504','202505'],contrasts=['KD:past_valid_selected_minus_raw','KD:past_valid_selected_minus_original_e1_selected','KD_minus_CE:past_valid_selected'],metrics=['natural_macro_f1','uniform_macro_f1','accuracy'],scope='Reuse original E1 paired local-day resampling contract, fixed trained seeds, equal month weights; conditional descriptive intervals only.'),
  code_sha256=sha(Path(__file__)),new_models=0,new_features=0,new_gpu_calls=0,
  limitations=['This is post-hoc source-sensitivity after existing E1 results, not an independent confirmation or pure label-shift diagnosis.',
   'Past aggregate includes previously trained and original guard/evaluation records when before cutoff. This is deliberate development-information reuse, not an independent prior sample or same-total-label-budget comparison.',
   'Raw source and the old711924 eligible prior differ in training/guard/query removal, PPI-key exclusion and cross-block separation jointly. Do not attribute every count difference to training-ID removal alone.',
   'Data are the valid closed20-service sampled source population; the prior is not a measured real deployment prior.',
   'Full-Q1 raw sensitivity includes later tune/holdout aggregate labels and is not reused in this experiment.',
   'Holdout Hangouts support0, tune1; tail P/R must be reported with support, fixed20-class convention unchanged.'])
 pp=OUT/'protocol.json'
 if pp.exists():
  previous=read(pp)
  for k,v in p.items():assert previous[k]==v,('Protocol changed',k)
  return previous
 p=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='frozen_before_new_prior_selection_and_readout',**p);dump(pp,p);return p

def build_prior(p):
 target=OUT/'prior_counts.json'
 if target.exists():
  r=read(target);assert r['protocol_sha256']==sha(OUT/'protocol.json');assert sha(OUT/'past_source_rows.npz')==r['past_source_rows_sha256'];return r
 source=ROOT/'research/2026-09-22_plan_support/data/CESNET-QUICEXT-25-XS.h5';am=read(AUDIT/'manifest.json');assert sha(source)==am['source_sha256'];meta=np.load(AUDIT/'meta.npy',mmap_mode='r')[:am['selected_valid_rows']]
 cfg=read(ROOT/'experiments/2026-10-30_midterm_restart/config.json');codes=cfg['cohorts']['google_only20']['codes'];assert cfg['cohorts']['google_only20']['classes']==p['classes'];ix=np.flatnonzero(np.isin(meta['day']//100,[202501,202502,202503])&np.isin(meta['app'],codes));mm=meta[ix];order=np.argsort(mm['id']);ids=mm['id'][order];last=np.empty(len(mm),dtype='f8');seen=np.zeros(len(mm),bool);native=[]
 with tables.open_file(source,'r')as h:
  for t in sorted(h.root.flows._f_iter_nodes(),key=lambda x:x.name):
   if not '202501'<=t.name[1:7]<='202503':continue
   ti=t.col('ID');tl=t.col('TIME_LAST');pos=np.searchsorted(ids,ti);safe=np.minimum(pos,len(ids)-1);ok=(pos<len(ids))&(ids[safe]==ti);dest=order[pos[ok]];assert not seen[dest].any();last[dest]=tl[ok];seen[dest]=True
   native.append(dict(source_table=t.name,raw_rows=len(ti),native_id_sha256=array_sha(ti),native_time_last_sha256=array_sha(tl),audited_valid_target_rows=int(ok.sum()),past_valid_target_rows=int((tl[ok]<CUTOFF).sum())))
 assert seen.all()and np.isfinite(last).all();past=last<CUTOFF;rows=ix[past];pm=meta[rows];lut=np.full(256,-1,dtype='i8');lut[codes]=np.arange(20);y=lut[pm['app']];counts=np.bincount(y,minlength=20);assert np.all(counts>0)
 save(OUT/'past_source_rows.npz',audit_cache_row=rows.astype('i8'),stored_time_last=last[past]);csvsave(OUT/'native_field_trace.csv',native)
 dayrows=[]
 for day in np.unique(pm['day']):
  c=np.bincount(y[pm['day']==day],minlength=20);dayrows.append(dict(day=int(day),rows=int(c.sum()),**dict(zip(p['classes'],map(int,c)))))
 csvsave(OUT/'source_counts_by_day.csv',dayrows)
 oldtrain=load(Q1/'inputs/google_only20_pool.npz',['id']);selections=load(Q1/'inputs/selections.npz');selected=np.unique(np.concatenate([selections[f'google_q1matched5000_s{s}']for s in [301,302]]));train_ids=oldtrain['id'][selected];guard_ids=load(Q1/'inputs/google_only20_validation.npz',['id'])['id'];heldout_ids=load(ROOT/'experiments/2026-11-02_overnight_scaling/inputs/heldout_exclusions.npz',['id'])['id']
 tr=np.isin(pm['id'],train_ids);ga=np.isin(pm['id'],guard_ids);other=np.isin(pm['id'],heldout_ids)&~ga;assert not (tr&(ga|other)).any();remainder=~(tr|ga|other)
 oldcounts=np.asarray(read(E1/'data_contract.json')['prior_fit_eligible_counts']);trace=[]
 for c,name in enumerate(p['classes']):
  cc=y==c;trace.append(dict(service=name,past_valid_count=int((cc).sum()),old_q1_train_union_ids=int((cc&tr).sum()),old_guard_ids=int((cc&ga).sum()),other_old_query_ids=int((cc&other).sum()),remaining_after_id_only=int((cc&remainder).sum()),original_e1_eligible_prior_count=int(oldcounts[c]),further_key_and_block_exclusion_difference=int((cc&remainder).sum()-oldcounts[c])))
 assert all(r['further_key_and_block_exclusion_difference']>=0 for r in trace);csvsave(OUT/'prior_exclusion_trace.csv',trace)
 primary=(oldcounts+.5)/(oldcounts.sum()+10);new=(counts+.5)/(counts.sum()+10)
 result=dict(created_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),counts=counts.tolist(),n=int(counts.sum()),smoothed_prior=new.tolist(),original_e1_counts=oldcounts.tolist(),original_e1_n=int(oldcounts.sum()),original_e1_smoothed_prior=primary.tolist(),cutoff_unix=CUTOFF,source_sha256=am['source_sha256'],source_meta_sha256=sha(AUDIT/'meta.npy'),source_audit_manifest_sha256=sha(AUDIT/'manifest.json'),past_source_rows_sha256=sha(OUT/'past_source_rows.npz'),past_first_source_day=int(pm['day'].min()),past_last_source_day=int(pm['day'].max()),max_included_stored_time_last=float(last[past].max()),native_fields_read=['ID','TIME_LAST'],canonical_policy='Input-quality-valid audit membership, unchanged raw flow multiplicity. No duplicate collapse, no cross-label conflict quarantine; clipping does not remove rows.',selection_trace_is_not_prior_filter=True)
 dump(target,result);print(json.dumps(dict(stage='prior_frozen',n=result['n'],counts=result['counts'],old_counts=oldcounts.tolist())),flush=True);return result

def select(p,r):
 target=OUT/'selection.json'
 if target.exists():
  result=read(target);assert result['prior_counts_sha256']==sha(OUT/'prior_counts.json')and result['protocol_sha256']==sha(OUT/'protocol.json');return result
 prior=np.asarray(r['smoothed_prior']);oldlookup={s['job']:s for s in read(E1/'selection.json')['selections']};front=[];choices=[]
 for job in p['jobs']:
  tune=cached(job,'tune');guard=cached(job,'existing_validation');delta=np.log(prior)-np.log(effective(job));rawguard=score(guard['y'],guard['logits'].argmax(1));candidates=[]
  for value in p['lambda_grid']:
   tm=score(tune['y'],(tune['logits'].astype('f8')+value*delta).argmax(1));gm=score(guard['y'],(guard['logits'].astype('f8')+value*delta).argmax(1));candidate=dict(job=job['id'],variant=job['variant'],seed=job['seed'],lambda_value=value,feasible=bool(gm['uniform_macro_f1']>=rawguard['uniform_macro_f1']-.02-1e-12),guard_uniform_macro_f1=gm['uniform_macro_f1'],guard_uniform_delta_pp=100*(gm['uniform_macro_f1']-rawguard['uniform_macro_f1']),**{k:tm[k]for k in ['natural_macro_f1','uniform_macro_f1','accuracy']});candidates.append(candidate);front.append(candidate)
  chosen=max([c for c in candidates if c['feasible']],key=lambda c:(c['natural_macro_f1'],c['accuracy'],-c['lambda_value']));old=oldlookup[job['id']]
  choices.append(dict(job=job['id'],variant=job['variant'],seed=job['seed'],selected_lambda=chosen['lambda_value'],selected_tune=chosen,new_delta_log_prior=delta.tolist(),effective_prior=effective(job).tolist(),original_e1_lambda=old['selected_alpha'],original_e1_delta_log_prior=old['delta_log_prior']))
 csvsave(OUT/'tune_frontier.csv',front);result=dict(frozen_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(OUT/'protocol.json'),prior_counts_sha256=sha(OUT/'prior_counts.json'),code_sha256=sha(Path(__file__)),selection_without_new_holdout_or_AprilMay_scoring=True,choices=choices);dump(target,result);print(json.dumps(dict(stage='selection_frozen',new_lambda={c['job']:c['selected_lambda']for c in choices},original_lambda={c['job']:c['original_e1_lambda']for c in choices})),flush=True);return result

def bootstrap(p,all_daily,points):
 # Exact original E1 RNG/month/day contract, only three predeclared contrasts.
 rng=np.random.default_rng(20261105);boot={};est={};B=1000
 for month in ['202504','202505']:
  daymeta=load(HERE/f'inputs/evaluation_{month}_days.npz');days=np.unique(daymeta['day']);D=len(days);weights=rng.multinomial(D,np.ones(D)/D,size=B)
  for key,cm in all_daily.items():
   variant,seed,pop,policy=key
   if pop!=month:continue
   boot[key]=from_cm((weights@cm.reshape(D,400)).reshape(B,20,20));est[key]=from_cm(cm.sum(0))
 contrasts=[]
 for comparator in ['raw','original_e1_selected']:
  left=[('student_kd',seed,month,'past_valid_selected')for seed in [301,302]for month in ['202504','202505']];right=[('student_kd',seed,month,comparator)for seed in [301,302]for month in ['202504','202505']];contrasts.append(('KD:past_valid_selected_minus_'+comparator,left,right))
 left=[('student_kd',seed,month,'past_valid_selected')for seed in [301,302]for month in ['202504','202505']];right=[('student_ce',seed,month,'past_valid_selected')for seed in [301,302]for month in ['202504','202505']];contrasts.append(('KD_minus_CE:past_valid_selected',left,right));rows=[]
 for label,left,right in contrasts:
  delta=100*(np.mean([boot[k]for k in left],axis=0)-np.mean([boot[k]for k in right],axis=0));point=100*np.asarray([np.mean([points[k][metric]for k in left])-np.mean([points[k][metric]for k in right])for metric in ['natural_macro_f1','uniform_macro_f1','accuracy']])
  for i,metric in enumerate(['natural_macro_f1','uniform_macro_f1','accuracy']):
   lo,hi=np.quantile(delta[:,i],[.025,.975]);rows.append(dict(contrast=label,metric=metric,effect_pp=float(point[i]),conditional_day_low95_pp=float(lo),conditional_day_high95_pp=float(hi),draws=B,scope='Original E1 paired local-day resampling; fixed seeds and historical months; not selection or new-environment uncertainty.'))
 return rows

def evaluate(p,r,selected):
 assert selected['protocol_sha256']==sha(OUT/'protocol.json')and selected['prior_counts_sha256']==sha(OUT/'prior_counts.json');lookup={c['job']:c for c in selected['choices']};records=[];classrows=[];fps=[];pairrows=[];daily={};points={};policy_names=POLICIES
 for dataset in p['evaluation']['datasets']:
  daydata=None
  if dataset in ['202504','202505']:daydata=load(HERE/f'inputs/evaluation_{dataset}_days.npz')
  for job in p['jobs']:
   a=cached(job,dataset);c=lookup[job['id']];new=np.asarray(c['new_delta_log_prior']);old=np.asarray(c['original_e1_delta_log_prior']);z=a['logits'].astype('f8');preds={};cmlookup={}
   if daydata is not None:assert np.array_equal(daydata['id'],a['id']);days,di=np.unique(daydata['day'],return_inverse=True)
   specs=[('raw',0,new),('original_e1_selected',c['original_e1_lambda'],old),('past_valid_selected',c['selected_lambda'],new),('past_valid_lambda1',1,new)]
   for policy,value,delta in specs:
    pred=(z+value*delta).argmax(1);preds[policy]=pred.astype('u1');metric=score(a['y'],pred);cm=np.asarray(metric['confusion']);cmlookup[policy]=cm;record=dict(job=job['id'],variant=job['variant'],seed=job['seed'],dataset=dataset,policy=policy,lambda_value=value,**metric,source_logit_sha256=p['cache_manifest'][job['id']][dataset]['sha256']);records.append(record)
    for i,service in enumerate(p['classes']):classrows.append(dict(job=job['id'],variant=job['variant'],seed=job['seed'],dataset=dataset,policy=policy,service=service,support=metric['support'][i],precision=metric['precision'][i],recall=metric['recall'][i],natural_f1=metric['per_class_f1'][i],false_positives=metric['false_positives'][i]))
    for tail in TAIL:
     ti=p['classes'].index(tail)
     for source in ['youtube','google-www']:fps.append(dict(job=job['id'],variant=job['variant'],seed=job['seed'],dataset=dataset,policy=policy,target=tail,source=source,false_positive_count=int(cm[p['classes'].index(source),ti])))
    if dataset in ['202504','202505']and job['variant']in['student_ce','student_kd']and policy!='past_valid_lambda1':
     key=(job['variant'],job['seed'],dataset,policy);daily[key]=np.bincount(di*400+a['y']*20+pred,minlength=len(days)*400).reshape(len(days),20,20);points[key]=metric
   for comparator in ['raw','original_e1_selected']:
    pa,pb=preds['past_valid_selected'],preds[comparator];ma=next(x for x in records if x['job']==job['id']and x['dataset']==dataset and x['policy']=='past_valid_selected');mb=next(x for x in records if x['job']==job['id']and x['dataset']==dataset and x['policy']==comparator);pairrows.append(dict(job=job['id'],variant=job['variant'],seed=job['seed'],dataset=dataset,contrast='past_valid_selected_minus_'+comparator,prediction_changed=int((pa!=pb).sum()),corrected=int(((pa==a['y'])&(pb!=a['y'])).sum()),harmed=int(((pa!=a['y'])&(pb==a['y'])).sum()),**{metric+'_delta_pp':100*(ma[metric]-mb[metric])for metric in ['natural_macro_f1','uniform_macro_f1','accuracy']}))
   out=OUT/'predictions'/job['id']/f'{dataset}.npz';save(out,id=a['id'],y=a['y'],**preds);dump(out.with_suffix('.json'),dict(source_logit_sha256=p['cache_manifest'][job['id']][dataset]['sha256'],predictions_sha256=sha(out),selection_sha256=sha(OUT/'selection.json')))
   print(json.dumps(dict(stage='readout',job=job['id'],dataset=dataset,selected_lambda=c['selected_lambda'])),flush=True)
 aggregates=[]
 for data in p['evaluation']['datasets']+['AprilMay_mean']:
  for variant in ['teacher','student_ce','student_kd']:
   for policy in POLICIES:
    rr=[x for x in records if x['variant']==variant and x['policy']==policy and (x['dataset']in['202504','202505']if data=='AprilMay_mean'else x['dataset']==data)];aggregates.append(dict(dataset=data,variant=variant,policy=policy,records=len(rr),**{metric:float(np.mean([x[metric]for x in rr]))for metric in ['natural_macro_f1','uniform_macro_f1','accuracy','balanced_accuracy']}))
 intervals=bootstrap(p,daily,points);csvsave(OUT/'results.csv',[{k:v for k,v in x.items()if not isinstance(v,list)}for x in records]);csvsave(OUT/'aggregate.csv',aggregates);csvsave(OUT/'class_results.csv',classrows);csvsave(OUT/'tail_false_positive_sources.csv',fps);csvsave(OUT/'paired_changes.csv',pairrows);csvsave(OUT/'paired_day_intervals.csv',intervals);summary=dict(state='completed',protocol_sha256=sha(OUT/'protocol.json'),prior_counts_sha256=sha(OUT/'prior_counts.json'),selection_sha256=sha(OUT/'selection.json'),records=records,aggregates=aggregates,paired_changes=pairrows,paired_day_intervals=intervals);dump(OUT/'summary.json',summary);dump(OUT/'status.json',dict(state='completed',readout_records=len(records),new_model_inference=0));render(p,r,selected,summary,classrows)

def render(p,prior,selected,s,classrows):
 lookup={(x['dataset'],x['variant'],x['policy']):x for x in s['aggregates']};lines=['# E1b: prior 모집단을 바꾼 작은 민감도 검사','',
 '기존 E1의 잔여711924행 prior와 달리, 새 prior는같은 저장 TIME_LAST<2025-03-25UTC 조건 안의 감사상유효 원본 flow를 모두 센다. 기존 train·guard·query ID를 빼지 않고 자연 반복도 유지한다. 새 prior는 이것 하나이며 full-Q1 prior는재사용하지 않았다. 모델·feature 추출·GPU 실행은0회다.','',
 '## Source와 선택','',
 f"새 past-valid 모집단은 {prior['n']:,}행이다. 원본label의 입력품질 필터만 따른다. canonical 중복을 축약하거나 다른label충돌을 격리하지 않으며 cutoff 뒤label로 정제하지 않았다. 시간조건은hour-clipped 저장필드의조건이다.",'',
 '| 모델 | seed301 새λ | seed302 새λ | 원 E1 λ(301/302) |','| --- | ---: | ---: | --- |']
 for variant in ['teacher','student_ce','student_kd']:
  cc=[x for x in selected['choices']if x['variant']==variant];cc.sort(key=lambda x:x['seed']);lines.append(f"| {variant} | {cc[0]['selected_lambda']} | {cc[1]['selected_lambda']} | {cc[0]['original_e1_lambda']}/{cc[1]['original_e1_lambda']} |")
 lines+=['','λgrid0/.25/.5/.75/1,add-count.5,effective prior=normalize(실제훈련counts×weights), 원2월3933행 uniformF1 손실≤2%p guard, tune 자연F1→accuracy→작은λ 규칙을 유지했다. 새선택을동결한뒤 holdout/4·5월cached logits를 평가했다.','',
 '## 4·5월×두seed 평균','',
 '| 모델 | 정책 | 자연F1 | 균등F1 | Accuracy |','| --- | --- | ---: | ---: | ---: |']
 for variant in ['teacher','student_ce','student_kd']:
  for policy in POLICIES:
   x=lookup['AprilMay_mean',variant,policy];lines.append('| '+' | '.join([variant,policy]+[f'{100*x[k]:.2f}'for k in ['natural_macro_f1','uniform_macro_f1','accuracy']])+' |')
 lines+=['','## Prior count와 tail','',
 '| 서비스 | 원E1 count | 새past-valid count | 원smoothed prior | 새smoothed prior |','| --- | ---: | ---: | ---: | ---: |']
 for service in TAIL:
  i=p['classes'].index(service);lines.append(f"| {service} | {prior['original_e1_counts'][i]} | {prior['counts'][i]} | {prior['original_e1_smoothed_prior'][i]:.8f} | {prior['smoothed_prior'][i]:.8f} |")
 lines+=['','| 모델·정책 | 서비스 | Precision | Recall | 평균FP건수 |','| --- | --- | ---: | ---: | ---: |']
 for variant in ['student_ce','student_kd']:
  for policy in ['raw','original_e1_selected','past_valid_selected','past_valid_lambda1']:
   for service in TAIL:
    rr=[x for x in classrows if x['variant']==variant and x['policy']==policy and x['service']==service and x['dataset']in['202504','202505']];lines.append(f"| {variant} {policy} | {service} | {100*np.mean([x['precision']for x in rr]):.2f} | {100*np.mean([x['recall']for x in rr]):.2f} | {np.mean([x['false_positives']for x in rr]):.1f} |")
 lines+=['','## 한계와 재현','',
 '- 기존 훈련·guard label을 past aggregate에서 재사용했다. 독립 prior 표본이나 동일총라벨예산 비교가 아니다. source의닫힌20서비스 분포이며 실제배포 prior의추정으로전용하지 않는다.',
 '- 차이는 train ID배제뿐 아니라 guard·기타query·exactPPI·블록분리 조건을 함께 되돌린효과다. ID별기여는 prior_exclusion_trace.csv에따로기록했다.',
 '- 원E1파일·선택은수정하지 않았다. 기존holdout·4/5월과원E1 결과를이미본뒤만든후향민감도검사다. guard를 통과해도 다른월의균등F1 손실이자동제한되는것은아니다.',
 '- Holdout의Hangouts지원수는0이다. 해당tail의holdout효과를정밀하게추정했다고말하지않는다. 전체class support와P/R/FP를CSV에보존했다.',
 '- original validcounts 산출은 Q1 HDF의ID/TIME_LAST만읽고감사meta의APP/day를조인했다. posterior/embedding나새모델은생성하지 않았다.','',
 '재현: prior_source_probe/protocol.json, prior_counts.json, native_field_trace.csv, source_counts_by_day.csv, prior_exclusion_trace.csv, selection.json, tune_frontier.csv, summary.json, class_results.csv, paired_day_intervals.csv.']
 (ROOT/'reports/2026-11-05_autonomous_research/prior_source_probe.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','evaluate']);args=parser.parse_args()
 with threadpool_limits(limits=2):
  p=freeze();r=build_prior(p);s=select(p,r)
  if args.stage=='evaluate':evaluate(p,r,s)

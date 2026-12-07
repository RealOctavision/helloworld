"""E3 matched-weighting readout. Incremental completed fits; summary only at10/10.
Never trains, changes thresholds, selects by evaluation months, or hides failed fits.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,hashlib,json,math,platform
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from evaluate_e2 import read,sha,dump,load,csvsave,save_npz,absolute,metrics,infer,get_model,from_cm,daily_cms
from train_campaign_e3 import array_digest,state_digest

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
MONTHS=['202501','202504','202505'];POPS=['original_validation']+MONTHS
METRICS=['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy','nll']
CONDITIONS=['ce_g1','ce_ghalf','kd_g1','kd_ghalf','ls01_g1']
PAIRS=[('ce_ghalf','ce_g1'),('kd_ghalf','kd_g1'),('kd_g1','ce_g1'),('kd_ghalf','ce_ghalf'),('ls01_g1','ce_g1')]

def utc():return datetime.now(timezone.utc).isoformat()
def semantic_sha(p):return hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest()
def equal(a,b,message):
 if a!=b:raise ValueError(message)
def nll_vector(y,z):
 z=z.astype('f8');z-=z.max(1,keepdims=True)
 return np.log(np.exp(z).sum(1))-z[np.arange(len(y)),y]
def checked_metrics(y,z):
 if z.shape!=(len(y),20)or not np.isfinite(z).all():raise ValueError('Nonfinite/invalid logits')
 r=metrics(y.astype('i8'),z)
 from sklearn.metrics import f1_score
 counts=np.bincount(y,minlength=20);pred=z.argmax(1)
 uniform=f1_score(y,pred,labels=np.arange(20),average='macro',sample_weight=1/counts[y],zero_division=0)
 natural=f1_score(y,pred,labels=np.arange(20),average='macro',zero_division=0)
 if not np.isclose(uniform,r['uniform_macro_f1'],atol=1e-12,rtol=0)or not np.isclose(natural,r['macro_f1'],atol=1e-12,rtol=0):raise ValueError('Independent sklearn F1 mismatch')
 # NLL uses stable logsumexp above; compare directly to cross_entropy.
 independent=float(torch.nn.functional.cross_entropy(torch.tensor(z,dtype=torch.float64),torch.tensor(y,dtype=torch.long)))
 if not np.isclose(independent,r['nll'],atol=1e-10,rtol=0):raise ValueError('Independent NLL mismatch')
 return r

def inputs_and_protocol(checkpoint_dir):
 protocol=read(checkpoint_dir/'protocol_snapshot.json');canonical=read(HERE/'protocol_e3.json')
 equal(protocol,canonical,'Recovered formal protocol differs from frozen E3; explicitly review before evaluation')
 jobs={j['id']:j for j in protocol['jobs']}
 equal(set((j['condition'],j['seed'])for j in jobs.values()),set((c,s)for c in CONDITIONS for s in [301,302]),'Expected exact5conditions x2seeds')
 equal(len(jobs),10,'Duplicate/extra job')
 for name,expected in protocol['expected_sha256'].items():equal(sha(HERE/name),expected,'Frozen E3 source/input changed:'+name)
 dm=read(HERE/'inputs/evaluation_days_manifest.json')
 specs={'original_validation':dict(source=str(HERE/'e3_inputs/validation_february.npz'),sha256=sha(HERE/'e3_inputs/validation_february.npz'))}
 for e in dm['artifacts']:
  month=Path(e['path']).stem.split('_')[1]
  if month in MONTHS:specs[month]=dict(source=str(ROOT/e['source']),sha256=e['source_sha256'],day_source=str(HERE/'inputs'/e['path']),day_sha256=e['sha256'])
 equal(set(specs),set(POPS),'Missing monthly inputs')
 return protocol,jobs,specs

def bind_plan(checkpoint_dir,out,protocol,specs,draws,resume):
 teacher_sources={}
 for seed in [301,302]:
  for pop in POPS:
   split='existing_validation' if pop=='original_validation' else pop
   folder=HERE/('cascade' if pop=='202501' else 'calibration')/'logits'/f'google_q1matched5000_teacher_e500_s{seed}'
   for suffix in ['.json','.npz']:
    source=folder/(split+suffix);teacher_sources[str(source)]=sha(source)
 identity=dict(checkpoint_dir=str(checkpoint_dir),protocol_sha256=sha(checkpoint_dir/'protocol_snapshot.json'),protocol_semantic_sha256=semantic_sha(protocol),
  source_sha256={n:sha(HERE/n)for n in ['evaluate_e3.py','evaluate_e2.py','models.py','train_campaign_e3.py']},input_sources=specs,
  class_order=protocol['classes'],teacher_cache_sources=teacher_sources,selection='Original validation uniform_macro_f1, tie lower CE then earlier update; never monthly readout',
  inference=dict(device='cpu',dtype='float32',threads=2,interop_threads=1,nnpack=False,batch=512),
  bootstrap=dict(draws=draws,seed=2026110503,unit='original dataset local-day cluster',fit_seeds=[301,302],paired=True,seed_resampling=False),
  metrics='Raw logits only; fixed20classes; absent support zero; independently recomputed from logits',
  controls='FreshCE/KDgamma1 are matched controls; historical CE/KD are excluded from causal contrasts',
  environment=dict(torch=str(torch.__version__),numpy=str(np.__version__),python=platform.python_version(),platform=platform.platform()))
 if out.exists():
  if not resume:raise FileExistsError('Output exists; use --resume only for exact-identity incremental continuation')
  equal(read(out/'evaluation_plan.json')['identity'],identity,'Existing evaluation identity/source/data changed')
 else:
  if resume:raise FileNotFoundError('--resume requires existing output')
  out.mkdir(parents=True);dump(out/'evaluation_plan.json',dict(created_utc=utc(),identity=identity))
  (out/'executed_evaluate_e3.py').write_bytes(Path(__file__).read_bytes())
 return sha(out/'evaluation_plan.json')

def dataset(spec):
 equal(sha(spec['source']),spec['sha256'],'Input hash changed');d=load(spec['source'])
 if 'day_source'in spec:
  equal(sha(spec['day_source']),spec['day_sha256'],'Day sidecar hash changed');days=load(spec['day_source'])
  if not np.array_equal(days['id'],d['id']):raise ValueError('Day/source ID mismatch')
  d['day']=days['day']
 if d['X'].shape!=(len(d['y']),3,30)or not np.isfinite(d['X']).all()or len(np.unique(d['id']))!=len(d['id']):raise ValueError('Invalid source schema')
 return d

def audit_fit(fit,job,protocol):
 m=read(fit/'metrics.json');ident=m['identity']
 equal(m['completed'],True,'Incomplete fit');equal(ident['job'],job,'Job identity changed');equal(ident['classes'],protocol['classes'],'Class order changed')
 equal(ident['protocol_sha256'],semantic_sha(protocol),'Semantic protocol mismatch')
 for name,digest in ident['code_hashes'].items():equal(sha(HERE/name),digest,'Training source changed:'+name)
 expected=dict(max_updates=60500,warmup_updates=605,eval_every=605,checkpoint_every=12100,batch_size=512,lr=.003,weight_decay=.0001,jitter=True,selection_metric='uniform_macro_f1')
 for k,v in expected.items():equal(job[k],v,'Formal schedule differs:'+k)
 condition=job['condition'];equal(job['gamma'],.5 if 'ghalf' in condition else 1.,'Gamma differs')
 equal(job['variant'],'kd'if condition.startswith('kd')else'label_smoothing'if condition.startswith('ls')else'ce','Variant differs')
 equal(job['alpha'],.5,'Alpha differs');equal(job['temperature'],1.,'Temperature differs')
 equal(job['label_smoothing'],.1 if condition=='ls01_g1' else 0.,'Label smoothing differs')
 equal(m['completed_updates'],60500,'Incorrect completed budget');equal(m['completed_passes'],500,'Incorrect completed passes');equal(m['examples_seen'],61941*500,'Incorrect example count')
 train=load(HERE/job['train_path']);valfile=HERE/job['validation_path'];equal(len(train['y']),61941,'Training rows differ')
 equal(ident['train_file_sha256'],sha(HERE/job['train_path']),'Training file changed');equal(ident['validation_file_sha256'],sha(valfile),'Validation file changed')
 hashes=dict(training_id_sha256=array_digest(train['id']),training_ppi_sha256=array_digest(train['X']),training_y_sha256=array_digest(train['y']))
 for k,v in hashes.items():equal(ident[k],v,'Training identity differs:'+k)
 counts=np.bincount(train['y'],minlength=20);equal(ident['training_class_counts'],counts.tolist(),'Class counts differ')
 w=counts.astype('f8')**(-job['gamma']);w=(w/w.mean()).astype('f4')
 if not np.array_equal(np.asarray(ident['training_class_weights'],dtype='f4'),w):raise ValueError('Loss class weights differ')
 for name,expected_sha in m['artifact_sha256'].items():
  equal(sha(fit/name),expected_sha,'Recovered fit artifact changed:'+name)
 initial,initcp=get_model(fit/'initial.pt',protocol['classes']);equal(state_digest(initial),job['expected_initial_state_sha256'],'Initial state differs')
 equal(ident['initial_state_sha256'],job['expected_initial_state_sha256'],'Initial identity differs')
 equal(ident['initial_file']['sha256'],sha(HERE/job['initial_checkpoint']),'Initial source checkpoint differs')
 bestmodel,cp=get_model(fit/'best.pt',protocol['classes']);equal(cp['meta'],ident,'Best checkpoint metadata differs');equal(cp['updates'],m['selected_updates'],'Best selected update differs')
 history=read(fit/'history.json');equal([h['updates']for h in history],list(range(605,60501,605)),'Evaluation cadence incomplete')
 selected=max(history,key=lambda h:(h['validation']['uniform_macro_f1'],-h['validation']['gt_cross_entropy'],-h['updates']))
 equal(selected['updates'],m['selected_updates'],'Best selection not validation-only fixed rule')
 for h in history:
  u=h['updates'];factor=(u+1)/605 if u<605 else .5*(1+math.cos(math.pi*min(u-605,60500-605)/(60500-605)))
  if not np.isclose(h['lr'],.003*factor,atol=1e-12,rtol=1e-9):raise ValueError('Saved LR not frozen warmup/cosine schedule')
 teacher=ident['teacher']
 matched_teacher=torch.load(HERE/f"e3_inputs/teacher_best_s{job['seed']}.pt",map_location='cpu',weights_only=True)
 for k,v in hashes.items():equal(matched_teacher['meta'][k],v,'Original matched teacher training identity differs:'+k)
 if job['variant']=='kd':
  tcp=torch.load(HERE/job['teacher_checkpoint'],map_location='cpu',weights_only=True);tm=tcp['meta']
  equal(teacher['sha256'],sha(HERE/job['teacher_checkpoint']),'Teacher checkpoint differs');equal(teacher['original_meta'],tm,'Teacher metadata differs')
  for k,v in hashes.items():equal(tm[k],v,'Teacher/student original training rows differ:'+k)
  equal(tm['seed'],job['seed'],'Teacher seed differs');equal(tm['classes'],protocol['classes'],'Teacher class order differs')
 else:equal(teacher,None,'Unexpected teacher on nonKD fit')
 # Independent recomputation from the stored GPU selected logits before CPU readout.
 stored=load(fit/'validation_predictions.npz');vs=checked_metrics(stored['y'],stored['logits'])
 for key,stored_key in [('uniform_macro_f1','uniform_macro_f1'),('macro_f1','macro_f1'),('accuracy','accuracy'),('nll','gt_cross_entropy')]:
  if not np.isclose(vs[key],m['validation'][stored_key],atol=2e-5 if key=='nll' else 1e-12,rtol=0):raise ValueError('Stored GPU validation metrics do not reproduce:'+key)
 return bestmodel,dict(job=job['id'],condition=condition,seed=job['seed'],selected_updates=m['selected_updates'],completed_updates=m['completed_updates'],examples_seen=m['examples_seen'],
  training_identity_hashes=hashes,initial_state_sha256=state_digest(initial),artifact_hashes_verified=len(m['artifact_sha256']),checkpoint_sha256=sha(fit/'best.pt'),metrics_sha256=sha(fit/'metrics.json'),
  same_teacher_training_rows=True,teacher_used_in_loss=job['variant']=='kd',lr_history_verified=True,selection_rule_verified=True,train_uniform_f1=m['training']['uniform_macro_f1'],train_accuracy=m['training']['accuracy'],fit_seconds=m['elapsed_seconds'],
  original_gpu_validation_recomputed=vs,all_checks_passed=True)

def teacher_cache(seed,pop,data,spec):
 split='existing_validation'if pop=='original_validation'else pop
 base=HERE/('cascade'if pop=='202501'else'calibration')/'logits'/f'google_q1matched5000_teacher_e500_s{seed}'
 path=base/(split+'.npz');meta=read(base/(split+'.json'));equal(sha(path),meta['logits_sha256'],'Teacher cache changed')
 equal(meta['checkpoint_sha256'],sha(HERE/f'e3_inputs/teacher_best_s{seed}.pt'),'Teacher cache/model differs');equal(meta['input_sha256'],spec['sha256'],'Teacher query input differs')
 a=load(path)
 if not np.array_equal(a['id'],data['id'])or not np.array_equal(a['y'],data['y']):raise ValueError('Teacher query ID/y mismatch')
 return checked_metrics(a['y'],a['logits']),dict(cache_path=str(path),cache_sha256=sha(path),checkpoint_sha256=meta['checkpoint_sha256'])

def evaluate_fit(fit,job,protocol,specs,out,plan_sha):
 dest=out/'jobs'/job['id'];model,audit=audit_fit(fit,job,protocol)
 if dest.exists():
  if not(dest/'completion.json').exists():raise FileExistsError('Partial job output requires inspection/new output; no implicit overwrite:'+str(dest))
  done=read(dest/'completion.json');equal(done['plan_sha256'],plan_sha,'Existing job plan changed');equal(done['checkpoint_sha256'],audit['checkpoint_sha256'],'Existing job checkpoint changed')
  for n,digest in done['artifacts'].items():equal(sha(dest/n),digest,'Completed evaluation artifact changed')
  return
 dest.mkdir(parents=True);dump(dest/'audit.json',audit);records=[];classrows=[];fps=[]
 for pop in POPS:
  d=dataset(specs[pop]);z=infer(model,d['X']);score=checked_metrics(d['y'],z);pred=z.argmax(1);nll=nll_vector(d['y'],z)
  target=dest/pop;target.mkdir();arrays=dict(id=d['id'],y=d['y'],logits=z,predicted_label=pred.astype('u1'))
  if'day'in d:arrays['day']=d['day']
  save_npz(target/'predictions.npz',**arrays)
  if pop=='original_validation':
   gpu=load(fit/'validation_predictions.npz')
   if not np.array_equal(gpu['id'],d['id'])or not np.array_equal(gpu['y'],d['y']):raise ValueError('Validation GPU/CPU identity mismatch')
   delta=np.abs(z.astype('f8')-gpu['logits'].astype('f8'));gpum=checked_metrics(gpu['y'],gpu['logits'])
   dump(dest/'parity.json',dict(n=len(z),argmax_disagreements=int((pred!=gpu['logits'].argmax(1)).sum()),max_abs_logit_difference=float(delta.max()),mean_abs_logit_difference=float(delta.mean()),
    exact_argmax_parity=bool(np.array_equal(pred,gpu['logits'].argmax(1))),large_logit_difference_flag=bool(delta.max()>1e-3),metric_differences={k:score[k]-gpum[k]for k in METRICS},
    note='CPU metrics retained for every fit. Any disagreement/large difference is explicitly flagged for review; not suppressed or selectively excluded.'))
  tm,tidentity=teacher_cache(job['seed'],pop,d,specs[pop]);record=dict(job=job['id'],condition=job['condition'],seed=job['seed'],population=pop,**score,checkpoint_sha256=audit['checkpoint_sha256'],input_sha256=specs[pop]['sha256'],prediction_sha256=sha(target/'predictions.npz'),teacher_metrics={k:tm[k]for k in METRICS},teacher_gap={k:tm[k]-score[k]for k in METRICS},teacher_cache=tidentity)
  dump(target/'metrics.json',record);records.append(record);cm=np.array(score['confusion'])
  for i,name in enumerate(protocol['classes']):
   mask=d['y']==i;classrows.append(dict(job=job['id'],condition=job['condition'],seed=job['seed'],population=pop,service=name,support=int(mask.sum()),precision=score['precision'][i],recall=score['recall'][i],natural_f1=score['per_class_f1'][i],uniform_f1=score['per_class_uniform_f1'][i],class_nll=float(nll[mask].mean())if mask.any()else None,false_positives=int(cm[:,i].sum()-cm[i,i]),false_negatives=int(cm[i,:].sum()-cm[i,i])))
   for source in range(20):
    if source!=i:fps.append(dict(job=job['id'],condition=job['condition'],seed=job['seed'],population=pop,predicted_service=name,true_service=protocol['classes'][source],false_positives=int(cm[source,i])))
  print(json.dumps(dict(job=job['id'],population=pop,uniform_macro_f1=score['uniform_macro_f1'])),flush=True)
 csvsave(dest/'results.csv',[{k:r[k]for k in ['job','condition','seed','population','n']+METRICS}for r in records]);csvsave(dest/'classes.csv',classrows);csvsave(dest/'false_positive_sources.csv',fps)
 dump(dest/'completion.json',dict(completed_utc=utc(),plan_sha256=plan_sha,checkpoint_sha256=audit['checkpoint_sha256'],artifacts={str(p.relative_to(dest)):sha(p)for p in dest.rglob('*')if p.is_file()},readout_populations=POPS))

def summarize(out,protocol,draws):
 jobs=protocol['jobs']
 if not all((out/'jobs'/j['id']/'completion.json').exists()for j in jobs):return False
 if(out/'summary.json').exists():return True
 scores={};arrays={};records=[];parities=[];audits=[]
 for j in jobs:
  dest=out/'jobs'/j['id'];done=read(dest/'completion.json')
  for n,d in done['artifacts'].items():equal(sha(dest/n),d,'Summary input artifact changed')
  audits.append(read(dest/'audit.json'));parities.append(dict(job=j['id'],**read(dest/'parity.json')))
  for pop in POPS:
   a=load(dest/pop/'predictions.npz');stored=read(dest/pop/'metrics.json');r=checked_metrics(a['y'],a['logits'])
   for k in METRICS:
    if not np.isclose(r[k],stored[k],atol=1e-12,rtol=0):raise ValueError('Final metric recomputation changed')
   key=(j['condition'],j['seed'],pop);scores[key]=r;arrays[key]=a;records.append(stored)
 aggregate=[];differences=[];classdiff=[];boot=[]
 for c in CONDITIONS:
  for pop in POPS:
   rr=[scores[c,s,pop]for s in [301,302]];row=dict(condition=c,population=pop,n=rr[0]['n'])
   for k in METRICS:row[k+'_mean']=float(np.mean([r[k]for r in rr]));row[k+'_sd']=float(np.std([r[k]for r in rr],ddof=1))
   aggregate.append(row)
 for pop in POPS:
  reference=arrays['ce_g1',301,pop]
  for c in CONDITIONS:
   for seed in[301,302]:
    a=arrays[c,seed,pop]
    if not np.array_equal(a['id'],reference['id'])or not np.array_equal(a['y'],reference['y']):raise ValueError('Comparison row identity differs')
  for aa,bb in PAIRS:
   for seed in[301,302]:
    a,b=arrays[aa,seed,pop],arrays[bb,seed,pop];ap,bp=a['logits'].argmax(1),b['logits'].argmax(1);y=a['y'];gain=(ap==y)&(bp!=y);harm=(ap!=y)&(bp==y)
    differences.append(dict(comparison=aa+'_minus_'+bb,seed=seed,population=pop,gained=int(gain.sum()),harmed=int(harm.sum()),**{k+'_difference':scores[aa,seed,pop][k]-scores[bb,seed,pop][k]for k in METRICS}))
    for i,name in enumerate(protocol['classes']):
     sa,sb=scores[aa,seed,pop],scores[bb,seed,pop];mask=y==i;ca,cb=np.array(sa['confusion']),np.array(sb['confusion'])
     classdiff.append(dict(comparison=aa+'_minus_'+bb,seed=seed,population=pop,service=name,support=int(mask.sum()),gained=int((gain&mask).sum()),harmed=int((harm&mask).sum()),natural_f1_difference=sa['per_class_f1'][i]-sb['per_class_f1'][i],uniform_f1_difference=sa['per_class_uniform_f1'][i]-sb['per_class_uniform_f1'][i],false_positive_difference=int(ca[:,i].sum()-ca[i,i]-cb[:,i].sum()+cb[i,i])))
  if pop not in MONTHS:continue
  days,di=np.unique(reference['day'],return_inverse=True);rng=np.random.default_rng(np.random.SeedSequence([2026110503,int(pop)]));weights=rng.multinomial(len(days),np.ones(len(days))/len(days),size=draws);cache={}
  for c in CONDITIONS:
   for seed in[301,302]:
    a=arrays[c,seed,pop]
    if not np.array_equal(a['day'],reference['day']):raise ValueError('Paired date mismatch')
    _,cm=daily_cms(a['y'],a['logits'].argmax(1),a['day']);vals=from_cm(np.tensordot(weights,cm,axes=(1,0)))
    dayn=np.bincount(di);dayloss=np.bincount(di,weights=nll_vector(a['y'],a['logits']));vals['nll']=(weights@dayloss)/(weights@dayn);cache[c,seed]=vals
  for aa,bb in PAIRS:
   for k in METRICS:
    delta=np.mean([cache[aa,s][k]-cache[bb,s][k]for s in[301,302]],axis=0);point=[scores[aa,s,pop][k]-scores[bb,s,pop][k]for s in[301,302]];lo,hi=np.quantile(delta,[.025,.975])
    boot.append(dict(population=pop,comparison=aa+'_minus_'+bb,metric=k,mean_difference=float(np.mean(point)),low95=float(lo),high95=float(hi),seed301_difference=float(point[0]),seed302_difference=float(point[1]),positive_seed_count=int(np.sum(np.array(point)>0)),units='nats'if k=='nll'else'fraction',days=len(days),draws=draws,limitation='Conditional on2fixed fitted seeds; exchangeable local-days; no multiple-comparison or future-domain uncertainty'))
 csvsave(out/'results.csv',[{k:r[k]for k in ['job','condition','seed','population','n']+METRICS}for r in records]);csvsave(out/'aggregate.csv',aggregate);csvsave(out/'paired_differences.csv',differences);csvsave(out/'paired_class_differences.csv',classdiff);csvsave(out/'paired_day_bootstrap.csv',boot)
 summary=dict(completed_utc=utc(),completed_fits=10,validation_parity_evaluations=10,monthly_evaluations=30,raw_logits_only=True,aggregate=aggregate,contrasts=differences,day_bootstrap=boot,audits=audits,parity=parities,backend_review_required=any(p['argmax_disagreements']or p['large_logit_difference_flag']for p in parities),limits=['Two fit seeds only; SD is not CI.','Monthly evaluations historically observed, not new blind confirmation.','Five prespecified contrasts; no evaluation-based model or threshold selection.','Teacher cached raw outputs are fixed reference; oldCE/KD excluded from matched-control contrasts.'])
 dump(out/'summary.json',summary);write_report(summary,out);return True

def write_report(summary,out):
 report=ROOT/'reports/2026-11-05_autonomous_research/e3_weighting_comparison.md'
 lines=['# E3: Q1 class weighting와 KD 대응 비교','', '새로 학습한 5조건 × 2 seed를 60,500 update의 동일 예산으로 비교했다. 원본 학습 61,941행, 검증 3,933행, 동일 초기값, batch 512, jitter, AdamW, warmup 605와 cosine schedule, 검증 uniform F1 선택을 감사했다. 기존 CE/KD는 과거 참고 결과이며 본 비교의 대조군으로 섞지 않았다.','', '| 조건 | 검증 uniform F1 | 1월 uniform F1 | 4월 uniform F1 | 5월 uniform F1 |','|---|---:|---:|---:|---:|']
 for c in CONDITIONS:
  vals=[]
  for pop in POPS:
   r=next(r for r in summary['aggregate']if r['condition']==c and r['population']==pop);vals.append(f"{r['uniform_macro_f1_mean']*100:.2f} ± {r['uniform_macro_f1_sd']*100:.2f}")
  lines.append('| '+' | '.join([c]+vals)+' |')
 lines+=['','표는 2 seed 평균 ± 표본 SD(%)이며 SD는 신뢰구간이 아니다. natural F1, accuracy, balanced accuracy, NLL은 aggregate.csv에 함께 있다. prior/temperature 보정은 적용하지 않았다.','', '| 월 | 비교 | uniform F1차이(pp) | 날짜조건부95%구간(pp) |','|---|---|---:|---:|']
 for r in summary['day_bootstrap']:
  if r['population']in['202504','202505']and r['metric']=='uniform_macro_f1':lines.append(f"| {r['population']} | {r['comparison']} | {r['mean_difference']*100:+.2f} | [{r['low95']*100:+.2f},{r['high95']*100:+.2f}] |")
 lines+=['','같은 local-day 복원 추출을 모든 모델과 2 seed에 공유하고 매 draw에서 혼동행렬을 다시 계산했다. 두 학습 seed는 재표집하지 않았다. 이 구간은 현재 월과 두 seed에 조건부이며 날짜의 교환가능성을 근사한다. 미래 환경, 전체 학습 seed 변동, 수집 의존성, 다중비교를 포괄하지 않는다. NLL 구간은 nats 단위다.','',f"CPU/GPU validation parity에서 검토 flag: {summary['backend_review_required']}. 모든 fit의 차이를 summary.json에 보존했고 불리한 fit을 제외하지 않았다. 지표는 저장 logits에서 최종 독립 재계산했고 sklearn 가중 F1 및 torch float64 CE와 대조했다.",'', '클래스별 support, precision, recall, F1, NLL, false positive/negative 및 20×19 FP 출처는 각 job 아래에 있다. paired_class_differences.csv는 대응 구제/훼손과 FP 변화를 보여준다. 집계 개선만으로 소수 클래스 개선이나 KD의 인과 기전을 확정하지 않는다.','',f'근거: `{out}`. audit.json은 원본 teacher/student의 동일 train array hash, 초기값, class weight, 완료 예제 수, schedule, validation 선택 argmax를 검사한다. 평가기에서 threshold 선택과 새 훈련은 실행하지 않았다.']
 report.parent.mkdir(parents=True,exist_ok=True);report.write_text('\n'.join(lines)+'\n')

def run(args):
 checkpoint_dir,out=absolute(args.checkpoint_dir),absolute(args.results_out);protocol,jobs,specs=inputs_and_protocol(checkpoint_dir)
 if args.only_job and args.only_job not in jobs:raise ValueError('Unknown job ID')
 plan_sha=bind_plan(checkpoint_dir,out,protocol,specs,args.bootstrap,args.resume)
 candidates=[args.only_job]if args.only_job else list(jobs);pending=[]
 for name in candidates:
  fit=checkpoint_dir/name
  if not(fit/'metrics.json').exists():
   if args.only_job:raise FileNotFoundError('Requested fit not completed/recovered:'+name)
   pending.append(name);continue
  evaluate_fit(fit,jobs[name],protocol,specs,out,plan_sha)
 complete=summarize(out,protocol,args.bootstrap)
 finished=[name for name in jobs if(out/'jobs'/name/'completion.json').exists()]
 dump(out/'status.json',dict(state='completed'if complete else'waiting_for_remaining_completed_fits',updated_utc=utc(),completed_jobs=finished,pending_jobs=[name for name in jobs if name not in finished],summary_created=complete))
 print(json.dumps(dict(completed_fits=len(finished),summary_created=complete,output=str(out))),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--checkpoint-dir',required=True);parser.add_argument('--results-out',required=True);parser.add_argument('--only-job');parser.add_argument('--resume',action='store_true');parser.add_argument('--bootstrap',type=int,default=2000);args=parser.parse_args()
 if args.bootstrap<100:raise ValueError('At least100bootstrap draws required; formaldefault2000')
 torch.set_num_threads(2);torch.set_num_interop_threads(1)
 with torch.backends.nnpack.flags(enabled=False),threadpool_limits(limits=2):run(args)

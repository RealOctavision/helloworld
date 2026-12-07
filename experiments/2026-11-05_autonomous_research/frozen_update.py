"""E4 frozen public448 support/linear-head refresh on E2's exact paired labels.

CPU-only; protocol is frozen before encoding/fitting/readout. No model selection
from January/April/May results. Reuses the existing public representation and
cosine 1-NN/tie contract, without fitting any backbone weights.
"""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import argparse,csv,hashlib,inspect,json,platform,sys,time,warnings
import numpy as np
import torch
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits,threadpool_info
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'frozen_update'
PREVIOUS=ROOT/'experiments/2026-11-02_student_followup'
sys.path.insert(0,str(PREVIOUS))
from knn_evaluation import Representation,nearest,metrics

def read(p):return json.loads(Path(p).read_text())
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p,fields=None):
 with np.load(p,allow_pickle=False)as d:return {k:d[k]for k in (d.files if fields is None else fields)}
def csvsave(p,rows):
 with Path(p).open('w',newline='')as f:
  w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
def protocol():
 OUT.mkdir(exist_ok=True);dm=read(HERE/'inputs/manifest.json');checkpoint=ROOT/'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth'
 support={k:dict(source=v['path'],sha256=v['sha256'],rows=v['rows'],class_counts=v['class_counts'])for k,v in dm['artifacts'].items()if k.startswith('e2_')and k!='e2_validation'}
 populations={'march_late_validation':dict(source=dm['artifacts']['e2_validation']['path'],sha256=dm['artifacts']['e2_validation']['sha256'],source_root='HERE')}
 for mo in ['202501','202504','202505']:
  p=ROOT/f'experiments/2026-11-01_student_improvements/evaluation_inputs/google_only20_{mo}.npz'
  populations[mo]=dict(source=str(p.relative_to(ROOT)),sha256=sha(p),source_root='ROOT')
 helperpaths=[Path(__file__),PREVIOUS/'knn_evaluation.py',PREVIOUS/'teacher_features.py',ROOT/'experiments/2026-10-30_midterm_restart/models.py',ROOT/'experiments/2026-10-30_midterm_restart/data.py']
 settings=dict(classes=dm['classes'],seeds=[401,402],support=support,populations=populations,
  data_manifest_sha256=sha(HERE/'inputs/manifest.json'),data_verification_sha256=sha(HERE/'inputs/verification.json'),
  encoder=dict(source='frozen_public_pretraining',checkpoint=str(checkpoint.relative_to(ROOT)),sha256=sha(checkpoint),dimension=448,
   representation='Existing Representation(public448): pretrained global GeM pooling before feature refinement; L2 normalization.',downstream_backbone_fit=False),
  nearest=dict(metric='cosine dot product of L2-normalized public448',support_order='ascending source ID; torch.max chooses first exact tie',k=1),
  linear=dict(kind='sklearn LogisticRegression multinomial lbfgs',C=1.0,class_weight='balanced',solver='lbfgs',max_iter=2000,tol=1e-5,fit_intercept=True,random_state='same support seed',normalization='L2-normalized public448; no fitted feature scaling',search=False),
  execution=dict(device='cpu',torch_intraop_threads=2,torch_interop_threads=1,nnpack=False,blas_threads=2,encoding_batch=256,nearest_batch=512,linear_batch=4096,tf32=False),
  selection='No candidate selection: both fixed 1-NN and fixed C=1 linear head are reported for every support set. March validation is descriptive; April/May never choose hyperparameters.',
  benchmarks=dict(queries='first5 per class in common March validation,100fixed flows',warmup=10,rounds=2,threads=2,measure=['encoder_and_normalization','resident_search_1nn','resident_linear_head','end_to_end_encoder_plus_each_predictor'],exclude=['packet collection','disk IO','cache load','support encoding from query time']),
  code_sha256={str(p.relative_to(ROOT)):sha(p)for p in helperpaths},
  backend_attempt_record='frozen_update/backend_attribute_attempt/attempt_status.json; corrected before any query/readout',
  serialization_repair_record='frozen_update/serialization_repair_attempt/attempt_status.json; class_support field rename, no method change',
  environment=dict(actual_nnpack_enabled=torch._C._get_nnpack_enabled(),python=platform.python_version(),platform=platform.platform(),torch=str(torch.__version__),numpy=str(np.__version__),sklearn=sklearn.__version__,logistic_regression_signature=str(inspect.signature(LogisticRegression))),
  limitations=['All periods inspected previously; exploratory and input-aware separation, not a new independent test.',
   'Class counts are shared: nineteen services200 plus Hangouts47,3847total. Validation55,089 natural flows includes25Hangouts.',
   'Full-label period curation and common validation labels exceed gradient/support label counts; not a claim of3847 total label accesses.',
   'January/March/Q1 pools have period-specific label curation; Q1 support is month-balanced subject to availability.',
   'Public448 encoder inference cost remains for both methods;1-NN additionally retains support embeddings.',
   'A single fixed linear-head hyperparameter is not an optimized linear-probe upper bound.'])
 pp=OUT/'protocol.json'
 if pp.exists():
  p=read(pp)
  for k,v in settings.items():
   if p[k]!=v:raise ValueError(f'Frozen protocol changed:{k}')
  return p
 p=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='frozen_before_execution',**settings);dump(pp,p);return p

def resolve(spec):return (HERE if spec.get('source_root','HERE')=='HERE'else ROOT)/spec['source']
def cache_features(name,spec,rep,p):
 source=resolve(spec)
 if sha(source)!=spec['sha256']:raise ValueError(f'Input changed:{source}')
 d=load(source,['X','y','id']);assert d['X'].shape==(len(d['y']),3,30)
 cache=OUT/'features';cache.mkdir(exist_ok=True);fp=cache/f'{name}.npy';mp=cache/f'{name}.json'
 identity=dict(source=spec['source'],source_sha256=spec['sha256'],encoder_sha256=p['encoder']['sha256'],feature_contract=p['encoder']['representation'],dtype='float32',shape=[len(d['y']),448])
 if mp.exists():
  meta=read(mp)
  for k,v in identity.items():
   if meta[k]!=v:raise ValueError(f'Feature cache identity differs:{name}:{k}')
  if sha(fp)!=meta['feature_sha256']:raise ValueError('Feature cache changed')
  return np.load(fp,mmap_mode='r'),d,meta
 # Cache becomes reusable only after all rows and SHA are recorded.
 tmp=fp.with_suffix('.npy.tmp');z=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(len(d['y']),448));start=time.perf_counter()
 for off in range(0,len(d['y']),256):
  zz=rep(d['X'][off:off+256]).cpu().numpy();assert zz.shape[1]==448 and np.isfinite(zz).all();z[off:off+len(zz)]=zz
 z.flush();seconds=time.perf_counter()-start
 assert np.allclose(np.linalg.norm(z,axis=1),1,atol=1e-5)
 del z;tmp.replace(fp)
 meta=dict(**identity,encoding_seconds=seconds,feature_sha256=sha(fp),bytes=fp.stat().st_size,encoder_frozen=True,device='cpu');dump(mp,meta)
 print(json.dumps(dict(stage='features',name=name,rows=len(d['y']),seconds=seconds),ensure_ascii=False),flush=True)
 return np.load(fp,mmap_mode='r'),d,meta

def save_npz(p,**data):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.npz.tmp')
 with tmp.open('wb')as f:np.savez_compressed(f,**data)
 tmp.replace(p)
def linear_predict(features,coef,intercept):
 pred=[];lp=[]
 for i in range(0,len(features),4096):
  logits=np.asarray(features[i:i+4096],dtype='f8')@coef.T+intercept
  pred.append(logits.argmax(1).astype('i8'))
 return np.concatenate(pred)
def fit_linear(name,features,d,seed,p):
 out=OUT/'heads';out.mkdir(exist_ok=True);mp=out/f'{name}.json';cp=out/f'{name}.npz'
 identity=dict(support_source_sha256=p['support'][name]['sha256'],encoder_sha256=p['encoder']['sha256'],protocol_sha256=sha(OUT/'protocol.json'),seed=seed)
 if mp.exists():
  r=read(mp)
  for k,v in identity.items():assert r[k]==v,(name,k)
  assert sha(cp)==r['head_sha256'];state=load(cp);return state['coef'],state['intercept'],r
 clf=LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=2000,tol=1e-5,fit_intercept=True,random_state=seed)
 t=time.perf_counter()
 with warnings.catch_warnings(record=True)as caught:
  warnings.simplefilter('always');clf.fit(np.asarray(features,dtype='f8'),d['y'])
 seconds=time.perf_counter()-t
 assert np.array_equal(clf.classes_,np.arange(20))and np.isfinite(clf.coef_).all()and np.isfinite(clf.intercept_).all()
 coef,intercept=clf.coef_.copy(),clf.intercept_.copy();assert np.array_equal(linear_predict(features[:64],coef,intercept),clf.predict(np.asarray(features[:64],dtype='f8')))
 save_npz(cp,coef=coef,intercept=intercept,classes=clf.classes_)
 r=dict(**identity,fit_seconds=seconds,iterations=clf.n_iter_.tolist(),converged=bool(np.max(clf.n_iter_)<2000),warnings=[str(w.message)for w in caught],head_sha256=sha(cp),head_parameter_bytes=coef.nbytes+intercept.nbytes,parameters=coef.size+intercept.size);dump(mp,r)
 print(json.dumps(dict(stage='head',support=name,fit_seconds=seconds,iterations=r['iterations'],converged=r['converged'])),flush=True)
 return coef,intercept,r

def benchmark(rep,supports,p):
 vd=load(resolve(p['populations']['march_late_validation']),['X','y']);ix=np.concatenate([np.flatnonzero(vd['y']==c)[:5]for c in range(20)]);x=torch.tensor(vd['X'][ix],dtype=torch.float32);assert len(x)==100
 qs=rep(x).cpu();rows=[]
 for name,s in supports.items():
  sup=s['features'];coef=s['coef'];inter=s['intercept']
  funcs={
   'encoder_and_normalization':lambda i:rep(x[i:i+1]),
   'resident_search_1nn':lambda i:(qs[i:i+1]@sup.T).argmax(1),
   'resident_linear_head':lambda i:(np.asarray(qs[i:i+1],dtype='f8')@coef.T+inter).argmax(1),
   'end_to_end_1nn':lambda i:(rep(x[i:i+1])@sup.T).argmax(1),
   'end_to_end_linear':lambda i:(np.asarray(rep(x[i:i+1]),dtype='f8')@coef.T+inter).argmax(1)}
  for component,fn in funcs.items():
   for j in range(10):fn(j)
   durations=[]
   for _ in range(2):
    for i in range(100):
     t=time.perf_counter_ns();fn(i);durations.append((time.perf_counter_ns()-t)/1e6)
   rows.append(dict(support=name,component=component,n=200,median_ms=float(np.median(durations)),p95_ms=float(np.quantile(durations,.95)),mean_ms=float(np.mean(durations))))
  print(json.dumps(dict(stage='benchmark',support=name)),flush=True)
 csvsave(OUT/'cpu_benchmark.csv',rows);dump(OUT/'cpu_benchmark.json',dict(protocol_sha256=sha(OUT/'protocol.json'),records=rows,query_selection='first5/class in frozen common March validation;100actual queries',device='CPU2threads,NNPACKoff',cost_scope=p['benchmarks']))
 return rows

def summarize(p,records,updates,features,bench):
 grouped=defaultdict(list)
 for r in records:grouped[r['period'],r['method'],r['population']].append(r)
 agg=[]
 for (period,method,pop),rr in grouped.items():
  row=dict(period=period,method=method,population=pop,seeds=[r['seed']for r in rr],n=rr[0]['n'])
  for key in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']:
   a=np.asarray([r[key]for r in rr]);row[key+'_mean']=float(a.mean());row[key+'_sd']=float(a.std(ddof=1))if len(a)>1 else None
  agg.append(row)
 rows=[]
 for r in records:rows.append({k:r[k]for k in ['support','period','seed','method','population','n','uniform_macro_f1','macro_f1','accuracy','balanced_accuracy','predict_seconds']})
 csvsave(OUT/'results.csv',rows);csvsave(OUT/'aggregate_results.csv',agg)
 result=dict(state='completed',protocol_sha256=sha(OUT/'protocol.json'),records=records,aggregates=agg,updates=updates,feature_caches=features,benchmarks=bench,elapsed_seconds=time.perf_counter()-START)
 dump(OUT/'summary.json',result)
 lines=['# 공개 동결448D 표현의 지원 목록·선형층 갱신 실험','',
 'E2와 같은 January/March/Q1 혼합 학습 ID, 클래스별 수량, seed401/402를 사용했다. encoder는 공개 가중치 그대로 동결했다. 같은3847개의 label로 cosine1NN 지원 목록을 갱신하거나 C=1 고정 multinomial 선형층만 학습했다. 새 사전학습·backbone 미세조정·GPU 사용은 없다.','',
 '세 조건은19서비스 각200개+Hangouts47개다. Q1은 가용 범위에서 월 균등이며, 공통3월25~31일 검증55,089행은 실제 시각상 새학습보다 뒤다. January/April/May는 이미 관찰된 고정 탐색 평가다. 전수 정제와 검증 라벨은 이3847개 외의 정보이므로 총label예산3847개 주장을 하지 않는다.','',
 '## 고정 정책 결과','',
 '수치는 두seed 평균±표본표준편차의 uniform Macro-F1(%). 주지표와 함께 natural Macro-F1·Accuracy·서비스별 혼동행렬을 JSON/CSV에 보존했다. 두seed는 같은 평가행을 공유하며 신뢰구간이 아니다.','',
 '| 지원기간 | 방법 | 3월말 검증 | 1월 평가 | 4월 평가 | 5월 평가 |','| --- | --- | ---: | ---: | ---: | ---: |']
 lookup={(r['period'],r['method'],r['population']):r for r in agg}
 for period in ['january','march','q1mix']:
  for method in ['1nn','linear']:
   vals=[]
   for pop in ['march_late_validation','202501','202504','202505']:
    r=lookup[period,method,pop];vals.append(f"{100*r['uniform_macro_f1_mean']:.2f} ± {100*r['uniform_macro_f1_sd']:.2f}")
   lines.append('| '+' | '.join([period,method]+vals)+' |')
 lines+=['','## 갱신 및 추론 비용','',
 '추출·갱신·조회 비용을 구분한다. 원본 PPI가 메모리에 있다는 조건에서 CPU2threads/NNPACKoff로 측정했다. 패킷 관측·디스크 로딩·RSS는 포함하지 않는다. 캐시된 embedding은 두방법과 여섯 지원집합의 공통 query에 재사용했다.','',
 '| 지원집합 | 지원 추출(s) | 선형층 fitting(s) | 1NN 지원벡터(MB) | 선형층(KB) |','| --- | ---: | ---: | ---: | ---: |']
 for r in updates:lines.append(f"| {r['support']} | {r['support_encoding_seconds']:.3f} | {r['linear_fit_seconds']:.3f} | {r['support_embedding_bytes']/1e6:.3f} | {r['linear_parameter_bytes']/1000:.2f} |")
 lines+=['','100개 실제 query×2round의 구성별 latency는 `cpu_benchmark.csv`에 있다. 양쪽 모두 공개 encoder가 필요하다. 1NN의 갱신은 지원벡터 추출·교체이며 gradient fitting이 없고, 선형층은 약9000개 분류계수만 fitting한다.','',
 '## 해석의 범위','',
 '- 단일 fixed C=1 결과이며 최적 선형층 상한을 주장하지 않는다. 1NN과 선형층의 정규화·class weighting·의사결정 방식도 달라 한 요소만의 효과가 아니다.',
 '- March와 Q1의 차이는 최근성과 시간 분산을 진단하지만 period별 정제 정보와47개 희소서비스 지원 한계도 포함한다.',
 '- 저장 feature의 model/input/code SHA를 검사했다. 선형층 수렴 여부와 반복 횟수는 `heads/*.json`에 보존했다.',
 '- 모든 hyperparameter는 미래 평가 readout 전에 동결했다. 결과를 보고1NN/linear를 선택한 신규 blind 성능이라고 표현하지 않는다.',
 '- 학생과의 효용 비교는 E2 실제 회수 모델을 같은 평가집합·비용 계약으로 합쳐 판단해야 한다.','',
 '재현: `frozen_update/protocol.json`, `summary.json`, `results.csv`, `aggregate_results.csv`, `heads/`, `predictions/`, `features/*.json`.']
 report=ROOT/'reports/2026-11-05_autonomous_research/frozen_update.md';report.write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(stage='completed',evaluations=len(records),report=str(report.relative_to(ROOT)),elapsed_seconds=result['elapsed_seconds'])),flush=True)

def run(p):
 rep=Representation('google_only20',401,'public448','cpu');assert rep.metadata['sha256']==p['encoder']['sha256'];assert rep.metadata['downstream_labels_used_to_fit_backbone']is False
 assert not any(t.requires_grad for t in rep.model.parameters());supports={};updates=[];features={};records=[]
 # One support encoding and one head fit per fixed input; query embeddings are shared.
 for name,spec in p['support'].items():
  ff,d,meta=cache_features(name,spec,rep,p);features[name]=meta
  seed=int(name.rsplit('s',1)[1]);period=name.split('_')[1];coef,intercept,hm=fit_linear(name,ff,d,seed,p)
  order=np.argsort(d['id'],kind='stable');sup=torch.tensor(np.array(ff[order],copy=True),dtype=torch.float32)
  supports[name]=dict(features=sup,ids=d['id'][order],labels=d['y'][order],coef=coef,intercept=intercept,period=period,seed=seed)
  updates.append(dict(support=name,rows=len(d['y']),support_encoding_seconds=meta['encoding_seconds'],support_embedding_bytes=sup.numel()*sup.element_size(),support_id_label_bytes=d['id'].nbytes+d['y'].nbytes,linear_fit_seconds=hm['fit_seconds'],linear_parameter_bytes=hm['head_parameter_bytes'],linear_iterations=hm['iterations'],linear_converged=hm['converged']))
 for pop,spec in p['populations'].items():
  ff,d,meta=cache_features('query_'+pop,spec,rep,p);features['query_'+pop]=meta
  for name,s in supports.items():
   for method in ['1nn','linear']:
    dest=OUT/'predictions'/name/pop/method;mp=dest/'metrics.json';predfile=dest/'predictions.npz'
    identity=dict(support=name,period=s['period'],seed=s['seed'],method=method,population=pop,protocol_sha256=sha(OUT/'protocol.json'),query_source_sha256=spec['sha256'],support_source_sha256=p['support'][name]['sha256'])
    if mp.exists():
     r=read(mp)
     for k,v in identity.items():assert r[k]==v,(name,pop,method,k)
     assert sha(predfile)==r['predictions_sha256'];records.append(r);continue
    started=time.perf_counter();nearest_ids=None
    if method=='1nn':
     ps=[];ni=[]
     for i in range(0,len(d['y']),512):
      q=torch.tensor(np.array(ff[i:i+512],copy=True));idx,_=nearest(q,s['features'],False);ii=idx.numpy();ps.append(s['labels'][ii]);ni.append(s['ids'][ii])
     pred=np.concatenate(ps).astype('i8');nearest_ids=np.concatenate(ni)
    else:pred=linear_predict(ff,s['coef'],s['intercept'])
    elapsed=time.perf_counter()-started
    arrays=dict(id=d['id'].astype('i8'),y=d['y'].astype('i8'),predicted_label=pred.astype('u1'))
    if nearest_ids is not None:arrays['nearest_support_id']=nearest_ids
    save_npz(predfile,**arrays)
    score=metrics(d['y'],pred,20);score['class_support']=score.pop('support')
    r=dict(**identity,**score,predict_seconds=elapsed,predictions_sha256=sha(predfile));dump(mp,r);records.append(r)
    dump(OUT/'status.json',dict(state='evaluating',completed=len(records),expected=48,last=r,elapsed_seconds=time.perf_counter()-START))
    print(json.dumps(dict(stage='readout',support=name,method=method,population=pop,uniform_f1=r['uniform_macro_f1'],natural_f1=r['macro_f1'],seconds=elapsed)),flush=True)
  # Preserve a compact first validation table before future population encoding.
  if pop=='march_late_validation':dump(OUT/'first_validation_results.json',dict(protocol_sha256=sha(OUT/'protocol.json'),records=records))
 bench=benchmark(rep,supports,p);summarize(p,records,updates,features,bench);rep.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true');args=parser.parse_args();START=time.perf_counter()
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);assert torch._C._get_nnpack_enabled()is False
 with threadpool_limits(limits=2):
  p=protocol()
  if not args.freeze_only:
   with torch.inference_mode():run(p)

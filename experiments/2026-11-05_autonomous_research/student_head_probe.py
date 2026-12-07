"""E6: frozen long-trained hybrid64 features, original head vs cosine1NN.

Same E2 labels/freshness, existing public448 1NN comparator. No backbone fitting,
new annotation or hyperparameter selection. Older student1NN experiments already
exist; this diagnosis concerns these exact long10000 hybrid checkpoints only.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,copy,hashlib,importlib.util,json,platform,time
import numpy as np
import torch
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'student_head_probe';E4=HERE/'frozen_update';OLD=HERE/'e2_evaluation/long10000'
_spec=importlib.util.spec_from_file_location('exact_e6_student_models',HERE/'models.py');student_models=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(student_models)
from frozen_update import sha,dump,load,save_npz,csvsave,nearest,metrics

def read(p):return json.loads(Path(p).read_text())
def state_sha(model):
 h=hashlib.sha256()
 for k,t in sorted(model.state_dict().items()):h.update(k.encode());h.update(str((tuple(t.shape),t.dtype)).encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
 return h.hexdigest()
def resolve(spec):return (HERE if spec.get('source_root','HERE')=='HERE'else ROOT)/spec['source']
def freeze():
 OUT.mkdir(exist_ok=True);e4=read(E4/'protocol.json');long=read(HERE/'protocol_e2_long.json');jobs={}
 for job in long['jobs']:
  folder=HERE/'recovered_e2_long/e2_long_results'/job['id'];fit=read(folder/'metrics.json');cp=folder/'best.pt'
  assert fit['completed']is True and sha(cp)==fit['artifact_sha256']['best.pt']
  jobs[job['id']]=dict(job=job,checkpoint=str(cp.relative_to(HERE)),checkpoint_sha256=sha(cp),metrics=str((folder/'metrics.json').relative_to(HERE)),metrics_sha256=sha(folder/'metrics.json'),selected_updates=fit['selected_updates'],parameters=fit['identity']['parameters'],support_sha256=fit['identity']['train_file_sha256'])
 settings=dict(classes=long['classes'],jobs=jobs,populations=e4['populations'],e4_protocol_sha256=sha(E4/'protocol.json'),e4_verification_sha256=sha(E4/'verification.json'),long_protocol_sha256=sha(HERE/'protocol_e2_long.json'),
  feature=dict(dimension=64,source='Pooled masked global mean passed into existing model.head. Verify forward-pre-hook against Identity-head copy, then use unchanged forward with Identity head.',normalization='L2 after original pooled features; zero vectors remain zero.',encoder_updates=0,checkpoint_selection='Already selected E2 long10000 checkpoints; no new selection.'),
  methods=['student_original_head','student64_1nn','public448_1nn'],
  nearest=dict(k=1,distance='Cosine dot product after L2 normalization; same existing nearest helper',support='Exactly same3847 train IDs/class budgets as original student and public448 comparator.',ties='ascending source ID; first exact maximum'),
  original_predictions='Reuse verified CPU predictions in e2_evaluation/long10000 after checkpoint/source SHA and all-row head parity checks.',public_predictions='Reuse E4 fixed public448_1nn predictions for same period/seed/support/query after source SHA/ID/y checks.',
  execution=dict(device='cpu',torch_threads=2,interop_threads=1,nnpack_enabled=torch._C._get_nnpack_enabled(),encoding_batch=512,query_batch=512,new_labels=0,new_neural_fits=0,new_heads=0),
  benchmark=dict(queries='First5 per class in common March validation:100fixed actual flows',warmup=10,rounds=2,components=['encoder_pool64_normalize','resident_cosine_search','encoder_plus_search'],excludes=['packet observation','disk IO','model load','support feature encoding','RSS']),
  code_sha256={str(x.relative_to(ROOT)):sha(x)for x in [Path(__file__),HERE/'models.py',ROOT/'experiments/2026-11-02_student_followup/knn_evaluation.py']},
  environment=dict(torch=str(torch.__version__),numpy=str(np.__version__),python=platform.python_version(),machine=platform.machine()),
  limitations=['Student64 1NN was explored previously. This new comparison fixes freshness,budget,hybrid architecture and long10000 training, rather than claiming a new method.',
    '1NN changes normalization,distance,decoder complexity and retention of training examples; a failure to close the gap does not prove no decoder can use the representation.',
    'Public448 backbone has external pretraining; this is an information/representation package comparison, not architecture alone.',
    '3847 fitting/support labels exclude original curation and validation label access; no low-total-annotation claim.',
    'All periods and prior E2/E4 outcomes were inspected; exploratory head diagnosis, not blind confirmation.',
    'Two support/model seeds share evaluation rows; SD is not an independent-environment confidence interval.'])
 pp=OUT/'protocol.json'
 if pp.exists():
  p=read(pp)
  for k,v in settings.items():assert p[k]==v,('frozen_protocol_changed',k)
  return p
 p=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='frozen_before_feature_extraction',**settings);dump(pp,p);return p

def model_for(name,spec,p):
 cp=HERE/spec['checkpoint'];assert sha(cp)==spec['checkpoint_sha256'];payload=torch.load(cp,map_location='cpu',weights_only=True);fit=read(HERE/spec['metrics'])
 assert payload['updates']==spec['selected_updates'] and payload['meta']==fit['identity']
 assert payload['meta']['classes']==p['classes'] and payload['meta']['train_file_sha256']==sha(HERE/spec['job']['train_path'])
 assert payload['meta']['code_hashes']['models.py']==sha(HERE/'models.py') and all(torch.isfinite(t).all()for t in payload['model'].values())
 m=student_models.Student(20);m.load_state_dict(payload['model'],strict=True);m.eval().requires_grad_(False)
 assert sum(t.numel()for t in m.parameters())==32956
 encoder=copy.deepcopy(m);encoder.head=torch.nn.Identity();encoder.eval().requires_grad_(False)
 return m,encoder,dict(full_state_sha256=state_sha(m),encoder_state_sha256=state_sha(encoder),full_tensor_count=len(m.state_dict()),encoder_tensor_count=len(encoder.state_dict()),full_elements=sum(t.numel()for t in m.state_dict().values()),full_parameter_bytes=sum(t.numel()*t.element_size()for t in m.parameters()),encoder_parameter_bytes=sum(t.numel()*t.element_size()for t in encoder.parameters()))

def first_parity(model,encoder,x):
 captured={};handle=model.head.register_forward_pre_hook(lambda _m,args:captured.__setitem__('pooled',args[0]))
 try:z=model(torch.tensor(x[:32],dtype=torch.float32));h=captured['pooled'];reconstructed=model.head(h)
 finally:handle.remove()
 pooled=encoder(torch.tensor(x[:32],dtype=torch.float32));assert torch.equal(z,reconstructed)and torch.equal(h,pooled)
 return dict(rows=min(32,len(x)),hook_pool_identity_exact=True,head_reconstruction_exact=True,head_max_error=float((z-reconstructed).abs().max()),pool_max_error=float((h-pooled).abs().max()))

def features(name,pop,source_spec,model,encoder,model_meta,p,expected_prediction=None):
 path=resolve(source_spec);expected=source_spec.get('sha256',source_spec.get('source_sha256'));assert sha(path)==expected
 d=load(path,['X','id','y']);folder=OUT/'features'/name;folder.mkdir(parents=True,exist_ok=True);fp=folder/f'{pop}.npy';mp=folder/f'{pop}.json'
 ident=dict(checkpoint_sha256=p['jobs'][name]['checkpoint_sha256'],source_sha256=expected,feature_dimension=64,encoder_state_sha256=model_meta['encoder_state_sha256'],normalization=p['feature']['normalization'])
 if mp.exists():
  r=read(mp)
  for k,v in ident.items():assert r[k]==v
  assert sha(fp)==r['feature_sha256'];return np.load(fp,mmap_mode='r'),d,r
 parity=first_parity(model,encoder,d['X']);tmp=fp.with_suffix('.npy.tmp');cache=np.lib.format.open_memmap(tmp,mode='w+',dtype='f4',shape=(len(d['y']),64));pred=[];zeros=0;t=time.perf_counter()
 for i in range(0,len(d['y']),512):
  raw=encoder(torch.as_tensor(d['X'][i:i+512],dtype=torch.float32));assert raw.shape[1]==64 and torch.isfinite(raw).all()
  logits=model.head(raw);pred.append(logits.argmax(1).numpy());zeros+=int((raw.norm(dim=1)==0).sum());cache[i:i+len(raw)]=F.normalize(raw,dim=1).numpy()
 cache.flush();elapsed=time.perf_counter()-t;norms=np.linalg.norm(cache,axis=1);assert np.all((norms==0)|np.isclose(norms,1,atol=1e-5));del cache;tmp.replace(fp);argmax=np.concatenate(pred)
 disagreement=None
 if expected_prediction is not None:
  old=load(expected_prediction,['id','y','predicted_label']);assert np.array_equal(old['id'],d['id'])and np.array_equal(old['y'],d['y']);disagreement=int((old['predicted_label']!=argmax).sum());assert disagreement==0,(name,pop,disagreement)
 assert state_sha(model)==model_meta['full_state_sha256']and state_sha(encoder)==model_meta['encoder_state_sha256']
 save_npz(folder/f'{pop}_head_argmax.npz',id=d['id'],y=d['y'],predicted_label=argmax)
 r=dict(**ident,rows=len(d['y']),feature_sha256=sha(fp),encoding_seconds=elapsed,zero_feature_rows=zeros,parity=parity,original_cpu_head_disagreements=disagreement,full_state_unchanged=True,encoder_state_unchanged=True,nnpack_enabled=torch._C._get_nnpack_enabled(),head_argmax_sha256=sha(folder/f'{pop}_head_argmax.npz'));dump(mp,r)
 print(json.dumps(dict(stage='features',job=name,population=pop,n=len(d['y']),seconds=elapsed,original_head_disagreements=disagreement)),flush=True)
 return np.load(fp,mmap_mode='r'),d,r

def nearest_readout(name,pop,support,query,d,spec,p):
 folder=OUT/'predictions'/name/pop;pp=folder/'predictions.npz';mp=folder/'metrics.json';ident=dict(job=name,period=spec['job']['train_path'].split('e2_')[1].split('_s')[0],seed=spec['job']['seed'],method='student64_1nn',population=pop,checkpoint_sha256=spec['checkpoint_sha256'],protocol_sha256=sha(OUT/'protocol.json'))
 if mp.exists():
  r=read(mp)
  for k,v in ident.items():assert r[k]==v
  assert sha(pp)==r['predictions_sha256'];return r
 pred=[];near=[];start=time.perf_counter()
 for i in range(0,len(d['y']),512):
  q=torch.tensor(np.array(query[i:i+512],copy=True));idx,_=nearest(q,support['features'],False);ii=idx.numpy();pred.append(support['y'][ii]);near.append(support['id'][ii])
 pred=np.concatenate(pred);near=np.concatenate(near);seconds=time.perf_counter()-start;score=metrics(d['y'],pred,20)
 save_npz(pp,id=d['id'],y=d['y'],predicted_label=pred,nearest_support_id=near)
 r=dict(**ident,**score,predict_seconds=seconds,support_vector_bytes=support['features'].numel()*4,support_id_label_bytes=support['id'].nbytes+support['y'].nbytes,predictions_sha256=sha(pp));dump(mp,r)
 print(json.dumps(dict(stage='readout',job=name,population=pop,student64_f1=r['uniform_macro_f1'])),flush=True);return r

def reuse(name,pop,spec,d,p):
 period=spec['job']['train_path'].split('e2_')[1].split('_s')[0];seed=spec['job']['seed'];rows=[]
 for method,folder in [('student_original_head',OLD/'predictions'/name/pop),('public448_1nn',E4/f'predictions/e2_{period}_s{seed}'/pop/'1nn')]:
  old=read(folder/'metrics.json');pp=folder/'predictions.npz';assert sha(pp)==old['predictions_sha256'];a=load(pp,['id','y','predicted_label']);assert np.array_equal(a['id'],d['id'])and np.array_equal(a['y'],d['y'])
  if method=='student_original_head':assert old['checkpoint_sha256']==spec['checkpoint_sha256']
  else:assert old['support_source_sha256']==spec['support_sha256']
  score=metrics(d['y'],a['predicted_label'],20)
  rows.append(dict(job=name,period=period,seed=seed,method=method,population=pop,**score,prediction_source=str(pp.relative_to(ROOT)),predictions_sha256=sha(pp),reused_existing_predictions=True))
 return rows

def benchmark(p):
 with np.load(resolve(p['populations']['march_late_validation']),allow_pickle=False)as z:
  ix=np.concatenate([np.flatnonzero(z['y']==c)[:5]for c in range(20)]);x=torch.tensor(z['X'][ix],dtype=torch.float32)
 assert len(x)==100;rows=[]
 for name,spec in p['jobs'].items():
  m,enc,meta=model_for(name,spec,p);sd=load(HERE/spec['job']['train_path'],['id']);order=np.argsort(sd['id'],kind='stable');ss=torch.tensor(np.array(np.load(OUT/f'features/{name}/support.npy',mmap_mode='r')[order],copy=True));q=F.normalize(enc(x),dim=1)
  funcs={'encoder_pool64_normalize':lambda i:F.normalize(enc(x[i:i+1]),dim=1),'resident_cosine_search':lambda i:(q[i:i+1]@ss.T).argmax(1),'encoder_plus_search':lambda i:(F.normalize(enc(x[i:i+1]),dim=1)@ss.T).argmax(1)}
  for component,fn in funcs.items():
   for i in range(10):fn(i)
   times=[]
   for _ in range(2):
    for i in range(100):
     t=time.perf_counter_ns();fn(i);times.append((time.perf_counter_ns()-t)/1e6)
   rows.append(dict(job=name,component=component,n=200,median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),mean_ms=float(np.mean(times)),encoder_parameter_bytes=meta['encoder_parameter_bytes'],original_student_parameter_bytes=meta['full_parameter_bytes'],support_vector_bytes=ss.numel()*4))
  print(json.dumps(dict(stage='benchmark',job=name)),flush=True)
 csvsave(OUT/'cpu_benchmark.csv',rows);dump(OUT/'cpu_benchmark.json',dict(protocol_sha256=sha(OUT/'protocol.json'),records=rows,scope=p['benchmark']));return rows

def finish(p,records,models,cache_meta,bench):
 groups=defaultdict(list)
 for r in records:groups[r['period'],r['method'],r['population']].append(r)
 aggregate=[]
 for (period,method,pop),rr in groups.items():
  row=dict(period=period,method=method,population=pop,n=rr[0]['n'])
  for metric in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']:
   a=np.asarray([r[metric]for r in rr]);row[metric+'_mean']=float(a.mean());row[metric+'_sd']=float(a.std(ddof=1))
  aggregate.append(row)
 flat=[{k:r[k]for k in ['job','period','seed','method','population','n','uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']}for r in records];csvsave(OUT/'results.csv',flat);csvsave(OUT/'aggregate_results.csv',aggregate)
 summary=dict(state='completed',protocol_sha256=sha(OUT/'protocol.json'),records=records,aggregates=aggregate,model_states=models,feature_caches=cache_meta,benchmarks=bench,elapsed_seconds=time.perf_counter()-START);dump(OUT/'summary.json',summary);dump(OUT/'status.json',dict(state='completed',records=len(records),new_nearest_readouts=24,elapsed_seconds=summary['elapsed_seconds']))
 lookup={(r['period'],r['method'],r['population']):r for r in aggregate};lines=['# 긴 학습 뒤 학생 표현과 분류 방식의 대응 비교','',
 '이전 연구에서도 학생1NN을 실행했다. 이번 질문은 동일한 최근성·3847개 지원·hybrid 구조·10000update 학습을 고정했을 때, 원래 선형 head를64D cosine1NN으로 바꾸면 공개448D와의 차이가 줄어드는가다. 새 backbone·head 학습과 추가 라벨은 없다.','',
 '## 고정 비교 결과','',
 '두seed 평균 uniform Macro-F1(%). 같은 평가ID와 같은 period별 support를 쓴다. 자연F1·Accuracy·혼동행렬은 JSON/CSV에 보존했다.','',
 '| 학습/지원 시기 | 방법 | 3월말 검증 | 1월 평가 | 4월 평가 | 5월 평가 |','| --- | --- | ---: | ---: | ---: | ---: |']
 for period in ['january','march','q1mix']:
  for method in ['student_original_head','student64_1nn','public448_1nn']:
   vals=[f"{100*lookup[period,method,pop]['uniform_macro_f1_mean']:.2f}"for pop in ['march_late_validation','202501','202504','202505']];lines.append('| '+' | '.join([period,method]+vals)+' |')
 lines+=['','## 무결성과 비용','',
 '원래 head의 forward-pre-hook으로 잡은 입력과 head를Identity로 바꾼 복사 모델의 출력을 first32개에서 비교했다. 이 raw64D를 원래 head에 통과시킨 logits도 원모델과 정확히 일치해야 추출을 허용했다. 모든 query에서 재구성한 원래 head의 argmax를 이전 CPU 저장 예측과 대조했다. 원모델 및 encoder의 모든 state tensor SHA를 추출 전후 비교했다.','',
 '학생 원모델은32956개 파라미터/131824B, head 제거 encoder는31656개/126624B다.3847×64 FP32 support는984832B, ID·label은61552B다. 기존 학생의 작은 가중치와 비교하면1NN은 추가 예시 메모리와 검색 비용을 쓰는 다른 배포 방식이다. 공개448D support의6893824B보다 작지만 원래 head 비용과 동일하지 않다.','',
 'CPU2threads/NNPACKoff의 고정100query×2round 구성별 비용은 cpu_benchmark.csv에 있다. Encoder+정규화와 resident검색, 전체 경로를 분리했고 패킷 수집·디스크·초기 로딩·RSS는 포함하지 않는다.','',
 '## 해석의 한계','',
 '- L2정규화·거리·decoder 복잡도·학습 예시 보존이 함께 바뀐다.1NN이 실패해도 다른 decoder가 같은 표현을 사용할 수 없다는 증명은 아니다.',
 '- 공개encoder는 외부 사전학습 정보가 있다. 두표현 차이를 구조나 차원 하나만의 효과로 해석하지 않는다.',
 '- 모든 기간과 이전 E2/E4 결과를 본 뒤 만든 후향 진단이다. 새 독립 평가나 총라벨예산3847개 연구가 아니다.',
 '- 동일 평가행의2seed 평균이다. 평가환경 불확실성의 신뢰구간을 뜻하지 않는다.','',
 '재현: student_head_probe/protocol.json, summary.json, features/*/*.json, predictions/, cpu_benchmark.csv.']
 (ROOT/'reports/2026-11-05_autonomous_research/student_head_probe.md').write_text('\n'.join(lines)+'\n')
 print(json.dumps(dict(stage='completed',records=len(records),elapsed_seconds=summary['elapsed_seconds'])),flush=True)

def main(p):
 records=[];states={};cache_meta={}
 for name,spec in p['jobs'].items():
  model,encoder,meta=model_for(name,spec,p);states[name]=meta
  support_spec=dict(source=spec['job']['train_path'],sha256=spec['support_sha256'],source_root='HERE');sf,sd,sm=features(name,'support',support_spec,model,encoder,meta,p);cache_meta[name+'/support']=sm;order=np.argsort(sd['id'],kind='stable');support=dict(features=torch.tensor(np.array(sf[order],copy=True)),id=sd['id'][order],y=sd['y'][order])
  for pop,source_spec in p['populations'].items():
   original=OLD/'predictions'/name/pop/'predictions.npz';q,d,qmeta=features(name,pop,source_spec,model,encoder,meta,p,original);cache_meta[name+'/'+pop]=qmeta
   records+=reuse(name,pop,spec,d,p);records.append(nearest_readout(name,pop,support,q,d,spec,p))
  assert state_sha(model)==meta['full_state_sha256']and state_sha(encoder)==meta['encoder_state_sha256'];dump(OUT/'partial_results.json',dict(records=records,completed_models=len(states)))
 bench=benchmark(p);finish(p,records,states,cache_meta,bench)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--freeze-only',action='store_true');args=parser.parse_args();START=time.perf_counter();torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);assert torch._C._get_nnpack_enabled()is False
 with threadpool_limits(limits=2):
  p=freeze()
  if not args.freeze_only:
   with torch.inference_mode():main(p)

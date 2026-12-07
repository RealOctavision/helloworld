"""E8 support-only centering/PCA64 of existing frozen public448 features.
No encoder extraction/training/GPU; query labels never fit projection or select arms.
"""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import argparse,json,time,platform
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
from evaluate_e2 import sha,read,dump,load,save_npz,csvsave,metrics
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];OUT=HERE/'embedding_dimension_probe';E4=HERE/'frozen_update';E6=HERE/'student_head_probe'
ARMS=['raw448','centered448','pca64'];POPS=['march_late_validation','202501','202504','202505'];METRICS=['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']
def utc():return datetime.now(timezone.utc).isoformat()
def resolve(spec):return(HERE if spec.get('source_root','HERE')=='HERE'else ROOT)/spec['source']
def labels(path):
 with np.load(path,allow_pickle=False)as d:return{k:d[k]for k in['id','y']}
def norm(z):
 n=np.linalg.norm(z,axis=1,keepdims=True)
 if np.any(n<=1e-12)or not np.isfinite(z).all():raise ValueError('Zero/nonfinite transformed vector')
 return(z/n).astype('f4')
def score(y,pred):
 r=metrics(y.astype('i8'),predicted=pred.astype('i8'));counts=np.bincount(y,minlength=20)
 independent=f1_score(y,pred,labels=np.arange(20),average='macro',sample_weight=1/counts[y],zero_division=0)
 if not np.isclose(independent,r['uniform_macro_f1'],atol=1e-12,rtol=0):raise ValueError('Independent metric differs')
 return r

def freeze():
 if OUT.exists():raise FileExistsError('Preserve existing E8 output')
 p4,p6=read(E4/'protocol.json'),read(E6/'protocol.json');assert p4['classes']==p6['classes']
 assets={};features={};predictions={}
 def bind(path):assets[str(path.relative_to(ROOT))]=sha(path);return str(path.relative_to(ROOT))
 bind(E4/'protocol.json');bind(E6/'protocol.json');bind(HERE/'evaluate_e2.py');bind(ROOT/p4['encoder']['checkpoint'])
 for name,spec in list(p4['support'].items())+[('query_'+k,v)for k,v in p4['populations'].items()]:
  source=resolve(spec);assert sha(source)==spec['sha256'];bind(source)
  f=E4/'features'/(name+'.npy');m=E4/'features'/(name+'.json');meta=read(m)
  assert meta['source_sha256']==spec['sha256']and meta['encoder_sha256']==p4['encoder']['sha256']and meta['feature_sha256']==sha(f)
  features[name]=dict(feature=bind(f),metadata=bind(m),source=str(source.relative_to(ROOT)),source_sha256=spec['sha256'],feature_sha256=meta['feature_sha256'],shape=meta['shape'])
 for support,spec in p4['support'].items():
  period=support.split('_')[1];seed=int(support.rsplit('s',1)[1]);student=f'e2_long_{period}_s{seed}'
  assert p6['jobs'][student]['support_sha256']==spec['sha256']
  student_checkpoint=HERE/p6['jobs'][student]['checkpoint']
  assert sha(student_checkpoint)==p6['jobs'][student]['checkpoint_sha256'];bind(student_checkpoint)
  for pop in POPS:
   paths=dict(raw448=E4/'predictions'/support/pop/'1nn',student64_1nn=E6/'predictions'/student/pop,student_original_head=HERE/'e2_evaluation/long10000/predictions'/student/pop)
   for arm,folder in paths.items():
    pp=folder/'predictions.npz';mp=folder/'metrics.json';meta=read(mp);assert sha(pp)==meta['predictions_sha256']
    if arm=='raw448':assert meta['support_source_sha256']==spec['sha256']and meta['query_source_sha256']==p4['populations'][pop]['sha256']
    else:assert meta['checkpoint_sha256']==p6['jobs'][student]['checkpoint_sha256']
    predictions[support+'/'+pop+'/'+arm]=dict(predictions=bind(pp),metrics=bind(mp))
 OUT.mkdir()
 dump(OUT/'protocol.json',dict(created_utc=utc(),state='frozen_before_PCA_or_readout',code_sha256=sha(Path(__file__)),assets=assets,features=features,predictions=predictions,
  support=p4['support'],populations=p4['populations'],classes=p4['classes'],encoder=p4['encoder'],arms=ARMS,
  transforms=dict(raw448='Existing L2 public448 cosine1NN; reuse24verifiedreadouts',centered448='Subtract support mean of existing L2 public448, then L2',pca64='Support-only PCA(n_components=64,whiten=False,svd_solver=full) on same L2 public448; subtract identical mean, project, L2'),
  fitting='Only support feature rows; no query features, query labels or class labels used to fit mean/PCA. PCA64fixed before readout to match student representation dimensionality.',
  nearest=dict(batch=512,k=1,similarity='float32dot',support_order='ascending source ID; first exact tie',float64_audit_queries=32,audit_rng_seed=2026110508),
  execution=dict(cpu_threads=2,blas_threads=2,gpu=False,feature_reextraction=False,encoder_weight_updates=0,formal_latency_benchmark=False),
  interpretation='centered448−raw448 isolates support centering; pca64−centered448 isolates fixed PCA projection. Public encoder/pretraining remain; neither proves cheap student architecture equivalence.',
  environment=dict(platform=platform.platform(),numpy=str(np.__version__),torch=str(torch.__version__))))
 print('FROZEN',sha(OUT/'protocol.json'),flush=True)

def existing(p,support,pop,arm,d):
 spec=p['predictions'][support+'/'+pop+'/'+arm];a=load(ROOT/spec['predictions']);meta=read(ROOT/spec['metrics'])
 if not np.array_equal(a['id'],d['id'])or not np.array_equal(a['y'],d['y']):raise ValueError('Existing prediction ID/y/order mismatch')
 r=score(d['y'],a['predicted_label'])
 for k in METRICS:
  if not np.isclose(r[k],meta[k],atol=1e-12,rtol=0):raise ValueError('Cached metric does not reproduce')
 return a,r

def transform(z,mean,components):
 x=np.asarray(z,dtype='f8')-mean
 if components is not None:x=x@components.T
 return norm(x)

@torch.inference_mode()
def search(query,support,mean,components,ids,ys,audit_indices):
 sp=torch.from_numpy(support);pred=[];nearestid=[];audit=[];projection_seconds=0.;search_seconds=0.
 for start in range(0,len(query),512):
  t=time.perf_counter();q=transform(query[start:start+512],mean,components);projection_seconds+=time.perf_counter()-t
  t=time.perf_counter();sim=torch.from_numpy(q)@sp.T;idx=sim.argmax(1).numpy();search_seconds+=time.perf_counter()-t
  pred.append(ys[idx]);nearestid.append(ids[idx])
  for absolute in audit_indices[(audit_indices>=start)&(audit_indices<start+len(q))]:
   i=int(absolute-start);scores64=q[i].astype('f8')@support.astype('f8').T;best=int(scores64.argmax());chosen=int(idx[i]);error=float(scores64[best]-scores64[chosen])
   if error>2e-6:raise ValueError('Float64 nearest score disagreement exceeds rounding tolerance')
   audit.append(dict(query_index=int(absolute),nearest_id_float32=int(ids[chosen]),nearest_id_float64=int(ids[best]),id_equal=chosen==best,selected_score_deficit_float64=error,exact_float64_max_ties=int((scores64==scores64.max()).sum())))
 return np.concatenate(pred),np.concatenate(nearestid),dict(projection_seconds=projection_seconds,search_seconds=search_seconds,timing_scope='Operational runtime under concurrent research load, not formal latency benchmark'),audit

def run():
 p=read(OUT/'protocol.json');assert sha(Path(__file__))==p['code_sha256']
 if(OUT/'summary.json').exists():raise FileExistsError('E8 already completed')
 for path,digest in p['assets'].items():assert sha(ROOT/path)==digest,path
 records=[];fits=[];changes=[];audits=[];comparisons=[];features={}
 for name,spec in p['features'].items():
  a=np.load(ROOT/spec['feature'],mmap_mode='r');d=labels(ROOT/spec['source'])
  assert list(a.shape)==spec['shape']==[len(d['y']),448]and len(np.unique(d['id']))==len(d['id'])
  if not np.isfinite(a).all()or not np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5):raise ValueError('Input feature contract violated')
  features[name]=(a,d)
 for support in sorted(p['support']):
  raw,sd=features[support];period=support.split('_')[1];seed=int(support.rsplit('s',1)[1]);order=np.argsort(sd['id'],kind='stable');ids,ys=sd['id'][order],sd['y'][order]
  t=time.perf_counter();pc=PCA(n_components=64,whiten=False,svd_solver='full');pc.fit(np.asarray(raw[order],dtype='f8'));fittime=time.perf_counter()-t
  mean=pc.mean_;components=pc.components_;assert components.shape==(64,448)and np.isfinite(components).all()
  assert np.allclose(components@components.T,np.eye(64),atol=1e-10,rtol=0)
  centered=transform(raw[order],mean,None);projected=transform(raw[order],mean,components)
  folder=OUT/'projections'/support;folder.mkdir(parents=True);save_npz(folder/'state.npz',mean=mean,components=components,explained_variance_ratio=pc.explained_variance_ratio_,singular_values=pc.singular_values_,support_id=ids,support_y=ys,centered448=centered,pca64=projected)
  fit=dict(support=support,period=period,seed=seed,rows=len(raw),dimension=64,explained_variance_ratio_sum=float(pc.explained_variance_ratio_.sum()),fit_seconds=fittime,support_raw448_bytes=raw.nbytes,support_centered448_bytes=centered.nbytes,support_pca64_bytes=projected.nbytes,mean_float64_bytes=mean.nbytes,projection_float64_bytes=components.nbytes,support_id_label_bytes=ids.nbytes+ys.nbytes,state_sha256=sha(folder/'state.npz'),fit_used_support_only=True,fit_used_labels=False)
  dump(folder/'metadata.json',fit);fits.append(fit)
  print(json.dumps(dict(stage='PCA',support=support,explained_variance=fit['explained_variance_ratio_sum'],seconds=fittime)),flush=True)
  for pop in POPS:
   query,d=features['query_'+pop];base,base_score=existing(p,support,pop,'raw448',d);allpred={'raw448':base['predicted_label']};allscores={'raw448':base_score}
   recordbase=dict(support=support,period=period,seed=seed,population=pop)
   records.append(dict(**recordbase,arm='raw448',**base_score,reused_existing=True,projection_seconds=0.,search_seconds=0.))
   ix=np.sort(np.random.default_rng(np.random.SeedSequence([2026110508,seed,int(pop) if pop.isdigit() else 3])).choice(len(query),32,replace=False))
   for arm,sp,cp in [('centered448',centered,None),('pca64',projected,components)]:
    pred,nn,timing,audit=search(query,sp,mean,cp,ids,ys,ix);s=score(d['y'],pred);allpred[arm]=pred;allscores[arm]=s
    dest=OUT/'predictions'/support/pop/arm;save_npz(dest/'predictions.npz',id=d['id'],y=d['y'],predicted_label=pred.astype('u1'),nearest_support_id=nn)
    r=dict(**recordbase,arm=arm,**s,reused_existing=False,**timing,predictions_sha256=sha(dest/'predictions.npz'),support_source_sha256=p['support'][support]['sha256'],query_source_sha256=p['populations'][pop]['sha256']);dump(dest/'metrics.json',r);records.append(r)
    audits.extend(dict(**recordbase,arm=arm,**a)for a in audit)
    print(json.dumps(dict(stage='readout',support=support,population=pop,arm=arm,uniform_f1=s['uniform_macro_f1'])),flush=True)
   for aa,bb in [('centered448','raw448'),('pca64','centered448'),('pca64','raw448')]:
    a,b=allpred[aa],allpred[bb];changes.append(dict(**recordbase,contrast=aa+'_minus_'+bb,prediction_changes=int((a!=b).sum()),gained=int(((a==d['y'])&(b!=d['y'])).sum()),harmed=int(((a!=d['y'])&(b==d['y'])).sum()),**{k+'_difference':allscores[aa][k]-allscores[bb][k]for k in METRICS}))
   for comparator in ['student64_1nn','student_original_head']:
    a,s=existing(p,support,pop,comparator,d);ap=allpred['pca64'];bp=a['predicted_label']
    comparisons.append(dict(**recordbase,contrast='public_pca64_minus_'+comparator,pca64_uniform_f1=allscores['pca64']['uniform_macro_f1'],comparator_uniform_f1=s['uniform_macro_f1'],prediction_changes=int((ap!=bp).sum()),gained=int(((ap==d['y'])&(bp!=d['y'])).sum()),harmed=int(((ap!=d['y'])&(bp==d['y'])).sum()),**{k+'_difference':allscores['pca64'][k]-s[k]for k in METRICS}))
   dump(OUT/'status.json',dict(state='running',completed_readouts=len(records),expected=72,last_support=support,last_population=pop))
 grouped=defaultdict(list)
 for r in records:grouped[r['period'],r['arm'],r['population']].append(r)
 aggregate=[]
 for(period,arm,pop),rr in grouped.items():
  row=dict(period=period,arm=arm,population=pop,n=rr[0]['n'])
  for k in METRICS:row[k+'_mean']=float(np.mean([r[k]for r in rr]));row[k+'_sd']=float(np.std([r[k]for r in rr],ddof=1))
  aggregate.append(row)
 csvsave(OUT/'results.csv',[{k:r[k]for k in['support','period','seed','arm','population','n']+METRICS+['reused_existing','projection_seconds','search_seconds']}for r in records]);csvsave(OUT/'aggregate.csv',aggregate);csvsave(OUT/'projection_fits.csv',fits);csvsave(OUT/'paired_changes.csv',changes);csvsave(OUT/'student_comparison.csv',comparisons);csvsave(OUT/'float64_nearest_audit.csv',audits)
 assert len(records)==72 and len(changes)==72 and len(comparisons)==48 and len(audits)==1536
 for path,digest in p['assets'].items():assert sha(ROOT/path)==digest,'Source changed:'+path
 summary=dict(completed_utc=utc(),protocol_sha256=sha(OUT/'protocol.json'),records=records,aggregate=aggregate,projection_fits=fits,student_comparisons=comparisons,source_assets_unchanged=True,readouts=72,new_searches=48,reused_raw_readouts=24,encoder_weight_updates=0,feature_reextractions=0,gpu_used=False,float64_audit_rows=len(audits),float64_nearest_id_disagreements=sum(not a['id_equal']for a in audits),float64_max_selected_score_deficit=max(a['selected_score_deficit_float64']for a in audits),metrics_independently_verified=True)
 dump(OUT/'summary.json',summary);report(summary);dump(OUT/'status.json',dict(state='completed',readouts=72))

def report(s):
 lookup={(r['period'],r['arm'],r['population']):r for r in s['aggregate']}
 lines=['# E8: 공개 표현의 차원과 학생64D 격차','', '동일 공개 encoder의 기존 L2-normalized448D cache를 support 기준 centering 후64D로 줄였다. PCA64는 학생 표현 차원에 맞춰 미리 고정했고 whitening이나 query 기반 fitting/선택은 없었다. 아래는 모든6support×4query×3조건이다.','', '| support 시기 | 표현 | 3월말 uniform F1 | 1월 uniform F1 | 4월 uniform F1 | 5월 uniform F1 |','|---|---|---:|---:|---:|---:|']
 for period in['january','march','q1mix']:
  for arm in ARMS:
   vals=[f"{lookup[period,arm,p]['uniform_macro_f1_mean']*100:.2f} ± {lookup[period,arm,p]['uniform_macro_f1_sd']*100:.2f}"for p in POPS];lines.append('| '+' | '.join([period,arm]+vals)+' |')
 lines+=['','수치는2seed평균±표본SD(%)이며 CI가 아니다. natural F1·accuracy·balanced accuracy는 results.csv와 aggregate.csv에 함께 있다. centered448−raw448은 support centering 변화, pca64−centered448은 동일 mean을 사용한 고정 PCA projection 변화다. pca64−raw448만으로 차원 효과를 단독 해석하지 않는다.','', '| support | PCA64 설명분산 % | raw448 support MiB | PCA64 support MiB | mean+projection KiB |','|---|---:|---:|---:|---:|']
 for r in s['projection_fits']:lines.append(f"| {r['support']} | {r['explained_variance_ratio_sum']*100:.2f} | {r['support_raw448_bytes']/2**20:.3f} | {r['support_pca64_bytes']/2**20:.3f} | {(r['mean_float64_bytes']+r['projection_float64_bytes'])/1024:.1f} |")
 lines+=['','PCA fitting은 source support feature만 사용한 full SVD이며 label도 사용하지 않았다. feature cache가 이미 L2 normalized인 만큼 raw pre-normalization encoder feature에 PCA한 실험은 아니다. mean/components는float64, 검색용 support/query는 L2 후float32다. 모든 support는 원본 source ID 오름차순이고 exact tie는 가장 앞의 ID를 선택한다.','', '| support 시기 | 월 | PCA64 − 학생64D1NN uniform F1(pp) | PCA64 − 기존 학생head uniform F1(pp) |','|---|---|---:|---:|']
 for period in['january','march','q1mix']:
  for pop in['202504','202505']:
   vals=[]
   for comp in['student64_1nn','student_original_head']:
    rr=[r for r in s['student_comparisons']if r['period']==period and r['population']==pop and r['contrast']=='public_pca64_minus_'+comp];vals.append(f"{np.mean([r['uniform_macro_f1_difference']for r in rr])*100:+.2f}")
   lines.append('| '+' | '.join([period,pop]+vals)+' |')
 gaps=[r['uniform_macro_f1_difference']for r in s['student_comparisons']if r['population']in['202504','202505']and r['contrast']=='public_pca64_minus_student64_1nn']
 delta=[(lookup[period,'pca64',pop]['uniform_macro_f1_mean']-lookup[period,'centered448',pop]['uniform_macro_f1_mean'])*100 for period in['january','march','q1mix']for pop in['202504','202505']]
 lines+=['',f"April/May에서 공개PCA64−학생64D1NN 차이는 개별 seed 기준 {min(gaps)*100:+.2f}~{max(gaps)*100:+.2f}pp였다. 공개표현의 PCA64−centered448 변화는 시기별2seed평균 기준 {min(delta):+.2f}~{max(delta):+.2f}pp다.",'', '공개 표현을 같은64차원으로 압축해도 남는 격차는 ‘64라는 좌표 수만이 학생의 문제’라는 설명을 약하게 만든다. 그러나 encoder 구조, 외부 사전학습, feature geometry, 감독학습, optimization이 동시에 다르므로 어느 원인을 확정하거나 차원 효과 전체를 부정할 수는 없다. PCA64는 공개448 encoder 전체를 계속 실행해야 하며, 저비용 학생64 구조의 구현 가능성이나 동일 연산량의 성능 증거가 아니다.','', 'student_comparison.csv는 이미 고정된 E6 학생64D1NN 및 기존 head를 동일 ID/y/order로 대조한 기술적 비교다. 새 학생 학습의 인과 효과나 미관측 blind 성능으로 주장하지 않는다. paired_changes.csv에 centering/차원축소 전후 예측 변화·구제·훼손과 지표 차이를 모두 보존했다.','',f"독립 검증: sklearn sample-weighted F1과 혼동행렬 F1 일치. 새 검색48조건마다32개 고정 query(총{s['float64_audit_rows']})를float64로 재검색했다. nearest ID 차이 {s['float64_nearest_id_disagreements']}건, 선택 점수의 최대float64손실 {s['float64_max_selected_score_deficit']:.3g}. tiny rounding near-tie와 exact tie를 구분하여 audit CSV에 기록했다.",'', 'projection/search/fit 시간은 concurrent CPU 연구 작업이 있는 운영 실행시간이다. 정식 latency benchmark나 추론 SLA로 해석하지 않는다. storage 표는 support vector와 projection tensor bytes이며 공개 encoder, 임시448D activation, ID/label, 프로세스 RSS, query cache를 포함하지 않는다. 원본가중치 변경0, feature재추출0, GPU0이다.','', f'근거: `{OUT.relative_to(ROOT)}/protocol.json`, `summary.json`, `projection_fits.csv`, `results.csv`, `paired_changes.csv`, `student_comparison.csv`, `float64_nearest_audit.csv`. 원본 E4/E6 input·feature·prediction·model hash는 실행 전후 모두 불변 확인했다.']
 dest=ROOT/'reports/2026-11-05_autonomous_research/embedding_dimension_probe.md';dest.write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','run']);args=parser.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
 with threadpool_limits(limits=2),torch.backends.nnpack.flags(enabled=False):globals()[args.action]()

"""E7 fixed public448 1NN readouts; query features are RAM-only and discarded."""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import json,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from frozen_update import Representation,nearest,metrics,sha,dump,load,save_npz,csvsave
OUT=Path(__file__).resolve().parent;HERE=OUT.parent;ROOT=HERE.parents[1]

def read(p):return json.loads(Path(p).read_text())
def encode(rep,x):
 start=time.perf_counter();a=np.concatenate([rep(x[i:i+256]).numpy()for i in range(0,len(x),256)]);assert a.shape==(len(x),448)and np.isfinite(a).all()and np.allclose(np.linalg.norm(a,axis=1),1,atol=1e-5);return a,time.perf_counter()-start

def cm_metrics(cm):
 cm=np.asarray(cm,dtype='f8');tp=np.diagonal(cm,axis1=-2,axis2=-1);support=cm.sum(-1);pred=cm.sum(-2);den=support+pred;f=np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0)
 eq=np.divide(cm,support[..., :,None],out=np.zeros_like(cm),where=support[..., :,None]>0);etp=np.diagonal(eq,axis1=-2,axis2=-1);ed=eq.sum(-1)+eq.sum(-2);ef=np.divide(2*etp,ed,out=np.zeros_like(etp),where=ed>0)
 return dict(macro_f1=f.mean(-1),uniform_macro_f1=ef.mean(-1),accuracy=tp.sum(-1)/np.maximum(cm.sum((-1,-2)),1),balanced_accuracy=etp.mean(-1))

def bootstrap(origin,qname,d,records,predictions,protocol):
 days,index=np.unique(d['day'],return_inverse=True);draws=protocol['bootstrap']['draws'];rng=np.random.default_rng(np.random.SeedSequence([protocol['bootstrap']['seed'],int(origin.split('_to_')[0]),0 if qname=='old_retention' else 1]));weights=rng.multinomial(len(days),np.ones(len(days))/len(days),size=draws)
 values={};point={}
 for r in records:
  pred=predictions[r['bank']];daily=np.bincount(index*400+d['y']*20+pred,minlength=len(days)*400).reshape(len(days),20,20);values[r['arm'],r['seed']]=cm_metrics(np.tensordot(weights,daily,axes=(1,0)));point[r['arm'],r['seed']]={k:r[k]for k in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']}
 rows=[];flow=[]
 for comparator in ['R100','R75-only']:
  for metric in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']:
   delta=100*np.mean([values['R75+old',s][metric]-values[comparator,s][metric]for s in protocol['seeds']],axis=0);pt=100*np.mean([point['R75+old',s][metric]-point[comparator,s][metric]for s in protocol['seeds']]);lo,hi=np.quantile(delta,[.025,.975]);rows.append(dict(origin=origin,query=qname,contrast='R75+old_minus_'+comparator,metric=metric,point_difference_pp=float(pt),conditional_day_bootstrap_low95_pp=float(lo),conditional_day_bootstrap_high95_pp=float(hi),sampled_days=len(days),draws=draws,unit='Original table-day clusters; same weights across policies/seeds',scope='Conditional on fixed support seeds and query month; no new-environment or origin-selection uncertainty.'))
  for seed in protocol['seeds']:
   aa=next(r for r in records if r['arm']=='R75+old'and r['seed']==seed);bb=next(r for r in records if r['arm']==comparator and r['seed']==seed);a=predictions[aa['bank']];b=predictions[bb['bank']];y=d['y'];flow.append(dict(origin=origin,query=qname,contrast='R75+old_minus_'+comparator,seed=seed,n=len(y),prediction_changed=int((a!=b).sum()),corrected=int(((a==y)&(b!=y)).sum()),harmed=int(((a!=y)&(b==y)).sum()),both_correct=int(((a==y)&(b==y)).sum()),both_wrong=int(((a!=y)&(b!=y)).sum())))
 return rows,flow

def freeze_execution(p,m):
 e4=read(HERE/'frozen_update/protocol.json');s=dict(preparation_protocol_sha256=sha(OUT/'protocol.json'),prepared_manifest_sha256=sha(OUT/'manifest.json'),run_code_sha256=sha(Path(__file__)),source_encoding_code_sha256=sha(ROOT/'experiments/2026-11-02_student_followup/knn_evaluation.py'),encoder=e4['encoder'],device='cpu',torch_threads=2,interop_threads=1,nnpack_enabled=torch._C._get_nnpack_enabled(),eligible_origins=m['eligible_origins'],new_heads=0,new_backbone_fits=0,query_feature_storage='RAM-only per query; no full-month or query embedding file',model_selection='None; all three predeclared policies, both fixed support seeds and both fixed query populations are reported.')
 path=OUT/'execution_protocol.json'
 if path.exists():
  old=read(path)
  for k,v in s.items():assert old[k]==v,('Execution protocol changed',k)
  return old
 result=dict(created_utc=datetime.now(timezone.utc).isoformat(),state='frozen_before_encoding',**s);dump(path,result);return result

def report(p,m,summary):
 rows=summary['aggregates'];lookup={(r['origin'],r['arm'],r['query']):r for r in rows};lines=['# 固定된 최근·replay 정책의 후향 rolling backtest','',
 'E4R에서 선택된75% 정책을 다른 사전 지정 시기에서 점검했다. 새로운 비율 선택·head 학습·GPU 실행은 없다. 모든 기간이 과거 연구 자료에 포함된 후향 검사이며 새로운 독립 확증이 아니다.','',
 '## Source 가용성에 따른 origin 결정','',
 '| 후보 | 상태 | 이유 |','| --- | --- | --- |']
 for r in m['origin_records']:
  why='; '.join(f"{x['service']} {x['available']}<{x['required']}"for x in r.get('shortfalls',[]))or'고정20class의 source quota 충족'
  lines.append('| '+' | '.join([r['id'],r['status'],why])+' |')
 lines+=['','처음 두 후보 중 하나가 quota를 충족하지 못해 사전 선언한 January fallback을 한 번 사용했다. 모델 점수로 origin을 선택하거나 다른 달을 더 찾지 않았다.','',
 '## 정책별 결과','',
 '두support seed 평균 uniform Macro-F1(%). 과거 보존과 미래 성능을 하나의 평균 승자로 합치지 않는다. 자연F1/accuracy는 이 고정된20서비스 hash표본과 공통 input-exclusion 조건 안의 빈도에 대한 값이다.','',
 '| origin | 정책 | 과거 보존 F1 | 다음월 F1 | 과거 natural F1 | 다음월 natural F1 | 다음월 Accuracy |','| --- | --- | ---: | ---: | ---: | ---: | ---: |']
 for origin in m['eligible_origins']:
  for arm in p['policies']:
   old=lookup[origin,arm,'old_retention'];fut=lookup[origin,arm,'future'];vals=[100*old['uniform_macro_f1_mean'],100*fut['uniform_macro_f1_mean'],100*old['macro_f1_mean'],100*fut['macro_f1_mean'],100*fut['accuracy_mean']];lines.append('| '+' | '.join([origin,arm]+[f'{x:.2f}'for x in vals])+' |')
 lines+=['','## 同じ最近ラベルで過去支援を追加する比較','',
 'R100は最近3847、R75-onlyはその同じprefix2885、R75+oldは同じ最近2885+過去962で3847個だ。R100対R75+oldは同じ容量の交換、R75-only対R75+oldは同じ最近labelに過去支援を追加した比較で、後者は容量が違う。日本語ではなく下表のpolicy名を共通識別子として使う。','',
 '| origin | query | 比較 | 均等F1差(%p) | 日付cluster条件付き95%区間 |','| --- | --- | --- | ---: | --- |']
 for r in summary['paired_bootstrap']:
  if r['metric']=='uniform_macro_f1':lines.append(f"| {r['origin']} | {r['query']} | {r['contrast']} | {r['point_difference_pp']:+.2f} | [{r['conditional_day_bootstrap_low95_pp']:+.2f}, {r['conditional_day_bootstrap_high95_pp']:+.2f}] |")
 lines+=['','## 분할·희소 서비스·계산의 범위','']
 for r in m['origin_records']:
  if r['status']!='eligible_frozen':continue
  for qname,q in r['queries'].items():lines.append(f"- {r['id']} {qname}: hash표본 {q['sampled_before_exclusion']}개에서 공통학습 ID/PPI {q['common_union_excluded']}개를 query쪽에서 제외해 {q['rows']}개를 평가했다. 부재class={q['missing_classes']}, support20미만={q['rare_below20']}.")
 lines+=['','- Old retention query는 support 선택 전에 hash로 분리하고 그 입력의 전체 PPI그룹을 source 후보에서 제외했다. query label은 source conflict 정제에 쓰지 않았다.',
 '- Recent support를 먼저 동결한 뒤 그 입력과 겹치는 old source 후보를 제거했다. 실제 support는 future query 입력이나 label을 참조하지 않았다. Future query만 모든 bank의 공통union과 겹치는 입력을 제외했으며, 빈자리를 다시 채우지 않았다.',
 '- 이input-aware 조건화와 과거 자료의 사용 이력 때문에 strict한 미사용 전향 평가라고 부르지 않는다. 날짜 단위 구간은 같은query/두support seed에 조건부인 기술통계이며 새로운 망·기기·origin 선택 불확실성을 포함하지 않는다.',
 '- 3847은 활성bank 용량이다. source 전수정제 라벨과 이미 선택된75% 정책의 개발정보는 별도다. R75+old의 최근 신규 label수는2885, 과거962는 이미 보유한 과거label 재사용이라는 계약이다.',
 '- 공개encoder는 고정했다. 지원 feature는 origin별 합집합에서 공유하고 query448D는 필요한20k block만RAM에서 공유 후 버렸다. 전체월 feature 파일을 만들지 않았다.',
 '- 모든20class를 유지하고 부족한source를 복제하지 않았다. query가희소하거나없는class도 지원수와함께공개한다.','',
 '재현: rolling_backtest/protocol.json, manifest.json, execution_protocol.json, supports/, queries/, predictions/, results.csv, per_class.csv, paired_bootstrap.csv, paired_flow_cases.csv.']
 # Keep the report in the user's language; policy identifiers stay unchanged.
 text='\n'.join(lines)+'\n';text=text.replace('# 固定된','# 고정된').replace('## 同じ最近ラベルで過去支援を追加する比較','## 같은 최근 라벨에서 과거 지원을 추가한 효과').replace('R100は最近3847、R75-onlyはその同じprefix2885、R75+oldは同じ最近2885+過去962で3847個だ。R100対R75+oldは同じ容量の交換、R75-only対R75+oldは同じ最近labelに過去支援を追加した比較で、後者は容量が違う。日本語ではなく下表のpolicy名を共通識別子として使う。','R100은 최근3847개, R75-only는 그중 같은prefix2885개, R75+old는 같은 최근2885+과거962로3847개다. R100 대 R75+old는 같은 용량의 교체 정책이다. R75-only 대 R75+old는 같은 최근 라벨에 과거 지원을 추가한 비교이며 활성 용량도 달라진다.').replace('query | 比較','query | 비교').replace('均等F1差','균등F1 차이').replace('日付cluster条件付き95%区間','날짜cluster 조건부95%구간')
 (ROOT/'reports/2026-11-05_autonomous_research/rolling_backtest.md').write_text(text)

def main():
 started=time.perf_counter();p=read(OUT/'protocol.json');m=read(OUT/'manifest.json');assert m['protocol_sha256']==sha(OUT/'protocol.json')
 for rel,h in m['preparation_code_sha256'].items():assert sha(ROOT/rel)==h
 for a in m['artifacts']:assert sha(HERE/a['path'])==a['sha256']
 torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False);assert torch._C._get_nnpack_enabled()is False
 with threadpool_limits(limits=2),torch.inference_mode():
  execution=freeze_execution(p,m)
  if not m['eligible_origins']:
   summary=dict(state='no_eligible_origins',aggregates=[],paired_bootstrap=[],records=[],elapsed_seconds=time.perf_counter()-started);dump(OUT/'summary.json',summary);report(p,m,summary);return
  rep=Representation('google_only20',401,'public448','cpu');assert rep.metadata['sha256']==execution['encoder']['sha256'];assert all(not v.requires_grad for v in rep.model.parameters());all_records=[];all_intervals=[];all_flows=[];per_class=[];encoding=[]
  for origin_record in m['origin_records']:
   if origin_record['status']!='eligible_frozen':continue
   origin=origin_record['id'];rawbanks={}
   for b in origin_record['banks']:rawbanks[b['arm']+'_s'+str(b['seed'])]=(b,load(HERE/b['path']))
   ids=np.concatenate([d['id']for b,d in rawbanks.values()]);x=np.concatenate([d['X']for b,d in rawbanks.values()]);y=np.concatenate([d['y']for b,d in rawbanks.values()]);uid,first,inverse=np.unique(ids,return_index=True,return_inverse=True)
   assert np.array_equal(y,y[first[inverse]])and np.array_equal(x,x[first[inverse]])
   f,seconds=encode(rep,x[first]);save_npz(OUT/'support_features'/f'{origin}.npz',id=uid,y=y[first],features=f);encoding.append(dict(origin=origin,kind='support_union',rows=len(uid),seconds=seconds,permanent_feature_storage='small support union only'))
   banks={}
   for name,(spec,d)in rawbanks.items():
    j=np.searchsorted(uid,d['id']);assert np.array_equal(uid[j],d['id']);banks[name]=dict(spec=spec,data=d,features=torch.tensor(f[j]))
   for qname,qspec in origin_record['queries'].items():
    d=load(HERE/qspec['path']);qfeatures,seconds=encode(rep,d['X']);encoding.append(dict(origin=origin,kind=qname,rows=len(d['y']),seconds=seconds,permanent_feature_storage=False));qt=torch.tensor(qfeatures);records=[];predictions={}
    for name,b in banks.items():
     dest=OUT/'predictions'/origin/qname/name;mp=dest/'metrics.json';pp=dest/'predictions.npz';ident=dict(origin=origin,query=qname,bank=name,arm=b['spec']['arm'],seed=b['spec']['seed'],source_query_sha256=qspec['sha256'],source_support_sha256=b['spec']['sha256'],execution_protocol_sha256=sha(OUT/'execution_protocol.json'))
     if mp.exists():
      r=read(mp)
      for k,v in ident.items():assert r[k]==v
      assert sha(pp)==r['predictions_sha256'];pred=load(pp,['predicted_label'])['predicted_label']
     else:
      predictions_list=[];neighbors=[];begin=time.perf_counter()
      for off in range(0,len(qt),512):
       nn,_=nearest(qt[off:off+512],b['features'],False);ix=nn.numpy();predictions_list.append(b['data']['y'][ix]);neighbors.append(b['data']['id'][ix])
      pred=np.concatenate(predictions_list);neighbors=np.concatenate(neighbors);score=metrics(d['y'],pred,20);cm=np.asarray(score['confusion']);den=cm.sum(0);precision=np.divide(cm.diagonal(),den,out=np.zeros(20),where=den>0)
      save_npz(pp,id=d['id'],y=d['y'],day=d['day'],predicted_label=pred,nearest_support_id=neighbors);r=dict(**ident,**score,precision=precision.tolist(),present_classes=int((np.asarray(score['support'])>0).sum()),present_class_macro_f1=float(np.mean(np.asarray(score['per_class_f1'])[np.asarray(score['support'])>0])),query_seconds=time.perf_counter()-begin,predictions_sha256=sha(pp));dump(mp,r)
     records.append(r);predictions[name]=pred;all_records.append(r)
     for c,service in enumerate(p['classes']):per_class.append(dict(origin=origin,query=qname,bank=name,arm=r['arm'],seed=r['seed'],service=service,n=r['support'][c],precision=r['precision'][c],recall=r['recall'][c],natural_f1=r['per_class_f1'][c]))
     print(json.dumps(dict(stage='readout',origin=origin,query=qname,bank=name,n=r['n'],uniform_f1=r['uniform_macro_f1'],natural_f1=r['macro_f1'])),flush=True)
    intervals,flow=bootstrap(origin,qname,d,records,predictions,p);all_intervals+=intervals;all_flows+=flow;del qfeatures,qt,predictions
   dump(OUT/'partial_results.json',dict(completed_origin=origin,records=all_records,encoding=encoding))
   del rawbanks,banks,x,y,f
  rep.close();grouped=defaultdict(list)
  for r in all_records:grouped[r['origin'],r['arm'],r['query']].append(r)
  aggregates=[]
  for (origin,arm,qname),rr in grouped.items():
   row=dict(origin=origin,arm=arm,query=qname,n=rr[0]['n'])
   for metric in ['uniform_macro_f1','macro_f1','accuracy','balanced_accuracy']:
    values=np.asarray([r[metric]for r in rr]);row[metric+'_mean']=float(values.mean());row[metric+'_sd']=float(values.std(ddof=1))
   aggregates.append(row)
  flat=[{k:r[k]for k in ['origin','query','bank','arm','seed','n','uniform_macro_f1','macro_f1','accuracy','balanced_accuracy','query_seconds']}for r in all_records];csvsave(OUT/'results.csv',flat);csvsave(OUT/'aggregate_results.csv',aggregates);csvsave(OUT/'per_class.csv',per_class);csvsave(OUT/'paired_bootstrap.csv',all_intervals);csvsave(OUT/'paired_flow_cases.csv',all_flows)
  summary=dict(state='completed',protocol_sha256=sha(OUT/'protocol.json'),manifest_sha256=sha(OUT/'manifest.json'),execution_protocol_sha256=sha(OUT/'execution_protocol.json'),records=all_records,aggregates=aggregates,paired_bootstrap=all_intervals,paired_flow_cases=all_flows,encoding=encoding,elapsed_seconds=time.perf_counter()-started);dump(OUT/'summary.json',summary);dump(OUT/'status.json',dict(state='completed',readouts=len(all_records),eligible_origins=m['eligible_origins'],elapsed_seconds=summary['elapsed_seconds']));report(p,m,summary);print(json.dumps(dict(stage='completed',readouts=len(all_records),elapsed_seconds=summary['elapsed_seconds'])),flush=True)

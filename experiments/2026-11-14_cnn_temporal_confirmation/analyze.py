"""Summarize the fixed experiment; this script cannot train/select new models."""
from pathlib import Path
import csv,json,hashlib,time
import numpy as np
from scipy.stats import t
O=Path(__file__).resolve().parent
p=json.loads((O/'protocol.json').read_text());res=json.loads((O/'results.json').read_text());rows=res['results'];assert len(rows)==45

def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,x):path.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def f1(cm):
 d=cm.sum(0)+cm.sum(1);return 100*np.divide(2*np.diag(cm),d,out=np.zeros(20),where=d>0).mean()
def paired(a,b):
 d=np.asarray(b)-a;h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d));return {'differences_pp':d.tolist(),'mean_pp':float(d.mean()),'sd_pp':float(d.std(ddof=1)),'paired_t95_pp':[float(d.mean()-h),float(d.mean()+h)],'positive_seeds':int((d>0).sum())}
summary={'protocol_sha256':sha(O/'protocol.json'),'fits':45,'windows':{},'invariants':{}}
lookup={(r['train_month'],r['seed'],r['arm']):r for r in rows}
for month in p['train_months']:
 for seed in p['seeds']:
  done=[json.loads((O/f'fits/{month}_{seed}_{a}/done.json').read_text()) for a in p['arms']]
  for k in ['initial_state_sha256','train_ids_sha256','train_labels_sha256','val_ids_sha256','batch_order_sha256','updates']:
   assert len(set(x[k] for x in done))==1,(month,seed,k)
  for a in p['arms']:
   r=lookup[month,seed,a];pred=np.load(O/f'evaluation/{month}_{seed}_{a}_pred.npz');cm=np.bincount(pred['y']*20+pred['pred'],minlength=400).reshape(20,20);assert np.array_equal(cm,np.array(r['scores']['all']['confusion']));assert np.array_equal(cm,pred['day_confusion'].sum(0));assert r['best_sha256']==sha(O/f'fits/{month}_{seed}_{a}/best.pt')
  # Every arm uses the identical secondary evaluation masks.
  masks=[np.load(O/f'evaluation/{month}_{seed}_{a}_pred.npz') for a in p['arms']]
  for key in ['id','y','common_unseen','drop_empty','dates']:
   assert all(np.array_equal(masks[0][key],v[key]) for v in masks[1:])
summary['invariants']={'matched_initialization_training_ids_labels_validation_ids_batch_order_updates':True,'predictions_reproduce_all_saved_confusions':True,'same_secondary_masks_and_target_ids':True,'all_checkpoint_hashes_verified':True}
classes=json.loads((O/'prepared/manifest.json').read_text())['classes']
for month in p['train_months']:
 window={'target_month':p['target_months'][str(month)],'arms':{},'comparisons':{},'service_delta_drop_minus_raw':{},'validation_vs_test':{}}
 for arm in p['arms']:
  rr=[lookup[month,s,arm] for s in p['seeds']];v=[r['scores']['all']['macro_f1'] for r in rr];window['arms'][arm]={'mean_macro_f1':float(np.mean(v)),'sd_macro_f1':float(np.std(v,ddof=1)),'per_seed_f1':v,'mean_accuracy':float(np.mean([r['scores']['all']['accuracy'] for r in rr])),'n':rr[0]['scores']['all']['n'],'drop_empty_n':rr[0]['scores']['drop_empty']['n'],'mean_common_unseen_f1':float(np.mean([r['scores']['common_unseen']['macro_f1'] for r in rr])),'mean_nonempty_f1':float(np.mean([r['scores']['drop_nonempty']['macro_f1'] for r in rr])),'mean_empty_f1':float(np.mean([r['scores']['drop_empty']['macro_f1'] for r in rr]))}
  done=[json.loads((O/f'fits/{month}_{s}_{arm}/done.json').read_text()) for s in p['seeds']];window['validation_vs_test'][arm]={'validation_f1_mean':float(np.mean([d['best_validation_f1'] for d in done])),'selected_epochs':[d['best_epoch'] for d in done],'seconds_sum':sum(d['seconds'] for d in done),'train_empty_counts':[d['train_empty'] for d in done],'validation_transformed_overlap':[d['validation_transformed_overlap'] for d in done]}
 for group in ['all','common_unseen','drop_nonempty','drop_empty']:
  for first,second in [('raw','drop_long'),('zero8','drop_long'),('raw','zero8')]:
   a=[lookup[month,s,first]['scores'][group]['macro_f1'] for s in p['seeds']];b=[lookup[month,s,second]['scores'][group]['macro_f1'] for s in p['seeds']];window['comparisons'][group+'_'+second+'_minus_'+first]=paired(a,b)
 for i,c in enumerate(classes):
  a=[lookup[month,s,'raw']['scores']['all']['f1'][i] for s in p['seeds']];b=[lookup[month,s,'drop_long']['scores']['all']['f1'][i] for s in p['seeds']];window['service_delta_drop_minus_raw'][c]={'raw_mean':float(np.mean(a)),'drop_mean':float(np.mean(b)),**paired(a,b)}
 # Date-cluster paired bootstrap, frozen models averaged across five seeds.
 dc={a:np.stack([np.load(O/f'evaluation/{month}_{s}_{a}_pred.npz')['day_confusion'] for s in p['seeds']]) for a in ['raw','drop_long']};D=dc['raw'].shape[1];rng=np.random.default_rng(1642);delta=[]
 for _ in range(2000):
  ix=rng.integers(0,D,D);delta.append(np.mean([f1(dc['drop_long'][s,ix].sum(0))-f1(dc['raw'][s,ix].sum(0)) for s in range(5)]))
 window['fixed_5_models_date_bootstrap_delta95_pp']=np.quantile(delta,[.025,.975]).tolist();window['observed_UTC_date_bins']=D;summary['windows'][str(month)]=window
checks={}
for m in ['202407','202501']:
 v=summary['windows'][m]['comparisons']['all_drop_long_minus_raw'];checks[m+'_mean_gain_at_least_2pp']=v['mean_pp']>=2;checks[m+'_paired_t95_lower_above_zero']=v['paired_t95_pp'][0]>0
checks['202407_beats_zero8_mean']=summary['windows']['202407']['comparisons']['all_drop_long_minus_zero8']['mean_pp']>0
summary['frozen_go_criteria']=checks;summary['passes_frozen_go_criteria']=all(checks.values());summary['total_fit_seconds']=sum(v['seconds_sum'] for w in summary['windows'].values() for v in w['validation_vs_test'].values());dump(O/'summary.json',summary)
with (O/'scores.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['train_month','test_month','seed','arm','macro_f1_percent','accuracy_percent','selected_epoch','n','common_unseen_f1_percent'])
 for r in rows:wr.writerow([r['train_month'],r['test_month'],r['seed'],r['arm'],r['scores']['all']['macro_f1'],r['scores']['all']['accuracy'],r['best_epoch'],r['scores']['all']['n'],r['scores']['common_unseen']['macro_f1']])
with (O/'services.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow(['train_month','test_month','service','raw_f1_mean_percent','drop_f1_mean_percent','difference_pp','positive_seeds'])
 for mo,w in summary['windows'].items():
  for c,v in w['service_delta_drop_minus_raw'].items():wr.writerow([mo,w['target_month'],c,v['raw_mean'],v['drop_mean'],v['mean_pp'],v['positive_seeds']])
print(json.dumps({'windows':{m:{'means':{a:round(v['mean_macro_f1'],3) for a,v in w['arms'].items()},'drop_minus_raw':w['comparisons']['all_drop_long_minus_raw'],'drop_minus_zero8':w['comparisons']['all_drop_long_minus_zero8']} for m,w in summary['windows'].items()},'pass':summary['passes_frozen_go_criteria']},ensure_ascii=False,indent=2))
# Secondary matched-data tree diagnostic, excluded from the frozen CNN go rule.
tree=json.loads((O/'matched_tree/results.json').read_text());assert len(tree)==10
for r in tree:
 d=json.loads((O/f"fits/202501_{r['seed']}_{r['arm']}/done.json").read_text());assert r['train_ids_sha256']==d['train_ids_sha256']
a=[next(r['macro_f1'] for r in tree if r['seed']==s and r['arm']=='raw') for s in p['seeds']];b=[next(r['macro_f1'] for r in tree if r['seed']==s and r['arm']=='drop_long') for s in p['seeds']];summary['matched_tree']={'raw_mean':float(np.mean(a)),'drop_mean':float(np.mean(b)),**paired(a,b)};dump(O/'summary.json',summary)
lines=['# CNN의 유형별 제거·당김: 시간 구간 확인 실험','',
'2026-11-14에 조건을 고정해 실제 사전학습 M2 CNN 45회를 학습했다. 이 문서는 코드로 집계한 결과표이며 최종 해석은 REVIEW.md에 정리한다.','',
'## 고정 조건','',
'- CNN: 기존 pooled448 M2, 695,593 parameters. 같은 공개 QUIC22 체크포인트, 학습 가능한 전체 가중치/BN affine/GeM p, 고정된 pretrained BN running statistics. 모든 arm에 대수적으로 같은 log-space GeM을 적용했다.',
'- 학습 월별 서비스당 학습 200개(총 4,000), 별도 검증 100개(총 2,000). 학습 월 안에서만 원본 PPI 동일 그룹을 정리하고 라벨 충돌 그룹을 제외했다. 검증 자료는 같은 월의 고정 표본이다.',
'- 5개 새 시드(801~805). 같은 시드의 모든 처리에서 학습 ID, 검증 ID, 초기 가중치, 배치 순서, 총 1,600 업데이트가 일치한다.',
'- AdamW lr=1e-4, weight decay=1e-4, batch 128, 50 epochs, 5-epoch warmup+cosine. 검증 Macro-F1/CE/가장 이른 epoch 순으로 체크포인트 선택. 타깃 월을 이용한 학습 설정 탐색 없음.',
'- raw: 원본 첫 30개. zero8: 첫 8개 위치의 세 채널을 0으로 만듦. drop_long: QP&31 표시 데이터그램을 제거하고 나머지를 앞으로 당김. 원래 IPT를 보존하고 부족한 자리는 0으로 채움. 빈 흐름의 별도 fallback 없음.',
'- CPU/MPS 및 원본/안정화 GeM의 초기 출력 일치와 유한한 역전파를 preflight에서 확인했다. MPS에서 deterministic algorithms를 요청했다. 다른 하드웨어까지 bitwise 재현을 보증하는 것은 아니다.',
'- CNN 45회 학습을 모두 마친 후 타깃 평가를 실행한다. 보조 HGB는 독립적으로 병행한 진단 대조이며 CNN의 규칙/선택 기준을 바꾸는 데 사용하지 않는다.','',
'## 전체 자연 빈도 평가','',
'표의 ±는 다섯 시드의 표준편차다. 변화 구간은 같은 시드끼리의 차이에 대한 paired-t 95% 구간으로, 새로운 월·기관의 불확실성을 뜻하지 않는다.','',
'| 학습→평가 | 평가 흐름 | 원본 | 고정 8개 zeroing | 유형 제거·당김 | 제거−원본 (%p, 95% 구간) |','|---|---:|---:|---:|---:|---:|']
for mo,w in summary['windows'].items():
 vals=[f"{w['arms'][a]['mean_macro_f1']:.3f} ± {w['arms'][a]['sd_macro_f1']:.3f}" for a in p['arms']];d=w['comparisons']['all_drop_long_minus_raw'];lo,hi=d['paired_t95_pp'];lines.append(f"| {mo}→{w['target_month']} | {w['arms']['raw']['n']:,} | "+' | '.join(vals)+f" | {d['mean_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
lines+=['','## 미리 고정한 진행 기준','',p['decision_rule'],'',f"통과 여부: **{summary['passes_frozen_go_criteria']}**. 이 기준은 다음 연구로 진행할지 정하는 실용적 기준이며 신규성이나 논문 채택을 보장하지 않는다.",'']
for k,v in checks.items():lines.append(f'- {k}: {v}')
lines+=['','## 같은 평가 부분집합의 민감도','',
'common_unseen은 해당 시드의 세 처리 중 어느 하나라도 변환 입력이 학습에 정확히 재등장한 평가 흐름을 공통으로 제외한다. 원천 ID 중복과 변환 후 벡터 충돌은 다르다. 제외 기준은 학습 후 평가 민감도 분석에만 사용했다.','',
'| 학습→평가 | 빈 입력 수 | 전체 Δ | 공통 미중복 Δ | 제거 후 비어 있지 않은 흐름 Δ |','|---|---:|---:|---:|---:|']
for mo,w in summary['windows'].items():
 d=w['comparisons'];lines.append(f"| {mo}→{w['target_month']} | {w['arms']['raw']['drop_empty_n']:,} | {d['all_drop_long_minus_raw']['mean_pp']:+.3f} | {d['common_unseen_drop_long_minus_raw']['mean_pp']:+.3f} | {d['drop_nonempty_drop_long_minus_raw']['mean_pp']:+.3f} |")
lines+=['','## 시드별 결과','', '| 학습→평가 | 시드 | 원본 | 고정8개 | 제거·당김 | Δ |','|---|---:|---:|---:|---:|---:|']
for mo,w in summary['windows'].items():
 for i,s in enumerate(p['seeds']):
  v=[w['arms'][a]['per_seed_f1'][i] for a in p['arms']];lines.append(f"| {mo}→{w['target_month']} | {s} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {v[2]-v[0]:+.3f} |")
tr=summary['matched_tree'];lines+=['','## 같은 4천 표본의 트리 대조','',f"1월→4월, raw {tr['raw_mean']:.3f}%, drop_long {tr['drop_mean']:.3f}%, paired Δ {tr['mean_pp']:+.3f}%p, 95% 구간 {tr['paired_t95_pp']}. CNN과 학습 ID가 같다는 것을 확인했다. 이 대조는 원래 작은 예산 HGB 설정(100 iterations)을 사용한다. 학습량 효과만을 분리한 완전한 학습곡선은 아니다.",'',
'## 해석의 범위','',
'- 7월→10월은 이 제거 규칙의 성능을 선택하는 데 쓰지 않은 새 평가 구간이다. 하지만 12개월 유형 비율과 일부 역사적 실험은 이미 검토했으므로 완전히 미접근한 데이터셋이라고 주장하지 않는다.',
'- 1월→4월은 이미 방법 선택에 사용한 재현 구간이고, 3월→4월은 최근 학습 자료에서의 절충을 확인하는 구간이다.',
'- source ID와 원본 PPI 동일 그룹은 분리했으나 사용자·장치·세션 그룹 독립성을 입증한 것은 아니다. 한 수집망의 고정 20개 서비스, 한 학습 예산, 한 사전학습 CNN 구조에 대한 결과다.',
'- long header를 핸드셰이크와 동일시하지 않는다. 0-RTT/동시 수록 패킷도 제거될 수 있다. 처음 30개 안에서 제거하며 이후 패킷으로 보충하지 않는다.',
'- 모든 결과는 단일 모델별 F1 평균이다. 다섯 모델을 앙상블한 성능이 아니다.',
'- 시간 원인(인증서·브라우저 등)을 분리한 인과 실험은 아니다. 선행연구 차별성은 LITERATURE_NOTE.md 참조.','',
'## 재현 파일','',
'`protocol.json`, `prepared/manifest.json`, `preflight.json`, `fits/*/best.pt`, `fits/*/history.json`, `evaluation/*_pred.npz`, `scores.csv`, `services.csv`, `summary.json`. 원본 실험은 변경하지 않았다.','',
f"총 CNN 학습 시간 합: {summary['total_fit_seconds']/60:.1f}분. 모든 모델의 기록된 초기화·표본·배치순서 일치, 정수 예측에서의 혼동행렬 재계산, 체크포인트 해시를 확인했다."]
(O/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('MATCHED_TREE',summary['matched_tree'])

"""Read-only paired analysis of the frozen fits and full-population predictions."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
from scipy.stats import t

O=Path(__file__).resolve().parent;P=O.parent/'2026-11-14_cnn_temporal_confirmation'
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def f1(cm):
    d=cm.sum(0)+cm.sum(1);return 100*np.divide(2*np.diag(cm),d,out=np.zeros(20),where=d>0).mean()
def paired(a,b):
    d=np.asarray(b)-a;h=t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
    return {'differences_pp':d.tolist(),'mean_pp':float(d.mean()),'sd_pp':float(d.std(ddof=1)),'paired_t95_pp':[float(d.mean()-h),float(d.mean()+h)],'positive_seeds':int((d>0).sum())}
def dump(path,v):path.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')

p=json.loads((O/'protocol.json').read_text());rows=json.loads((O/'results.json').read_text())['results']
complete=json.loads((O/'training_complete.json').read_text());assert len(rows)==45
assert complete['protocol_sha256']==sha(O/'protocol.json')
for name,h in p['code_sha256'].items():assert sha(O/name)==h
assert sha(O/'prepared/manifest.json')==p['manifest_sha256']
classes=json.loads((O/'prepared/manifest.json').read_text())['classes']
lookup={(r['train_month'],r['test_month'],r['seed'],r['arm']):r for r in rows}
assert len(lookup)==45
new_seconds=0
for source in p['train_months']:
    for seed in p['seeds']:
        old=json.loads((P/f'fits/{source}_{seed}_raw/done.json').read_text())
        dd=[json.loads((O/f'fits/{source}_{seed}_{a}/done.json').read_text()) for a in p['train_arms']]
        assert dd[0]['initial_state_sha256']==dd[1]['initial_state_sha256']
        for d in dd:
            for k in ['train_ids_sha256','train_labels_sha256','val_ids_sha256','batch_order_sha256','updates']:
                assert d[k]==old[k],(source,seed,k)
            assert d['base_initial_state_sha256']==old['initial_state_sha256']
            assert d['train_ppi_sha256']==old['train_input_sha256']
            assert d['protocol_sha256']==sha(O/'protocol.json')
            new_seconds+=d['seconds']

summary={'protocol_sha256':sha(O/'protocol.json'),'new_fits':20,'reused_baselines':10,'new_fit_seconds':new_seconds,'windows':{},'invariants':{}}
for source,target in p['evaluations']:
    w={'source':source,'target':target,'arms':{},'comparisons':{},'services':{},'validation':{},'prediction_changes':[]}
    dcs={a:[] for a in p['arms']}
    for seed in p['seeds']:
        reference=None; seed_predictions={}
        for arm in p['arms']:
            r=lookup[source,target,seed,arm];path=O/f'evaluation/{source}_{target}_{seed}_{arm}_pred.npz'
            assert sha(path)==r['prediction_sha256']
            pred=dict(np.load(path));cm=np.bincount(pred['y']*20+pred['pred'],minlength=400).reshape(20,20)
            assert np.array_equal(cm,r['scores']['all']['confusion'])
            assert np.array_equal(cm,pred['day_confusion'].sum(0))
            assert abs(f1(cm)-r['scores']['all']['macro_f1'])<1e-10
            folder=(P if arm=='raw' else O)/f'fits/{source}_{seed}_{arm}'
            assert sha(folder/'best.pt')==r['best_sha256']
            assert r['protocol_sha256']==sha(O/'protocol.json')
            if reference is not None:
                for key in ['id','y','common_unseen','observed_0rtt','source_minority_type','dates']:
                    assert np.array_equal(reference[key],pred[key])
            else:reference=pred
            if source==202501 and arm=='raw':assert r['previous_raw_predictions_exact']
            dcs[arm].append(pred['day_confusion'])
            seed_predictions[arm]=pred['pred']
        for baseline in ['raw','shuffled']:
            a=seed_predictions[baseline];b=seed_predictions['typed'];y=reference['y']
            w['prediction_changes'].append({'seed':seed,'baseline':baseline,'n':len(y),'changed_predictions':int((a!=b).sum()),'changed_percent':float((a!=b).mean()*100),'typed_only_correct':int(((b==y)&(a!=y)).sum()),'baseline_only_correct':int(((a==y)&(b!=y)).sum())})
    groups=list(lookup[source,target,801,'raw']['scores'])
    for arm in p['arms']:
        rr=[lookup[source,target,s,arm] for s in p['seeds']]
        vals=[r['scores']['all']['macro_f1'] for r in rr]
        w['arms'][arm]={'mean_macro_f1':float(np.mean(vals)),'sd_macro_f1':float(np.std(vals,ddof=1)),'per_seed_f1':vals,'mean_accuracy':float(np.mean([r['scores']['all']['accuracy'] for r in rr])),'n':rr[0]['scores']['all']['n'],'groups':{}}
        for group in groups:
            gg=[r['scores'][group] for r in rr]
            w['arms'][arm]['groups'][group]={key:float(np.mean([g[key] for g in gg])) for key in ['n','macro_f1','accuracy','macro_recall']}
            w['arms'][arm]['groups'][group]['classes_with_support_per_seed']=[int((np.array(g['confusion']).sum(1)>0).sum()) for g in gg]
        dd=[json.loads(((P if arm=='raw' else O)/f'fits/{source}_{s}_{arm}/done.json').read_text()) for s in p['seeds']]
        w['validation'][arm]={'mean_best_f1':float(np.mean([d['best_validation_f1'] for d in dd])),'selected_epochs':[d['best_epoch'] for d in dd]}
    for group in groups:
        for first,second in [('raw','typed'),('shuffled','typed'),('raw','shuffled')]:
            a=[lookup[source,target,s,first]['scores'][group]['macro_f1'] for s in p['seeds']]
            b=[lookup[source,target,s,second]['scores'][group]['macro_f1'] for s in p['seeds']]
            w['comparisons'][group+'_'+second+'_minus_'+first]=paired(a,b)
    for i,c in enumerate(classes):
        service={'means':{a:float(np.mean([lookup[source,target,s,a]['scores']['all']['f1'][i] for s in p['seeds']])) for a in p['arms']}}
        for first in ['raw','shuffled']:
            a=[lookup[source,target,s,first]['scores']['all']['f1'][i] for s in p['seeds']]
            b=[lookup[source,target,s,'typed']['scores']['all']['f1'][i] for s in p['seeds']]
            service['typed_minus_'+first]=paired(a,b)
        w['services'][c]=service
    dcs={a:np.stack(v) for a,v in dcs.items()};D=dcs['raw'].shape[1];rng=np.random.default_rng(161114)
    bs={a:[] for a in ['raw','shuffled']}
    for _ in range(2000):
        ix=rng.integers(0,D,D);typed=np.mean([f1(dcs['typed'][s,ix].sum(0)) for s in range(5)])
        for a in bs:bs[a].append(typed-np.mean([f1(dcs[a][s,ix].sum(0)) for s in range(5)]))
    w['fixed_models_day_bootstrap_typed_difference95']={a:np.quantile(v,[.025,.975]).tolist() for a,v in bs.items()}
    w['observed_UTC_date_bins']=D;summary['windows'][f'{source}_{target}']=w

summary['invariants']={'same_training_validation_ids_labels_base_initial_weights_batch_order_updates':True,'true_and_shuffle_same_capacity_and_full_initial_state':True,'all_arms_original_PPI_unchanged':True,'all_prediction_confusions_reproduced':True,'same_target_ids_and_secondary_masks':True,'all_frozen_code_data_checkpoint_prediction_hashes_verified':True,'April_raw_predictions_exactly_reproduce_previous_run':True,'all_new_fits_completed_before_target_inference':complete['completed_utc']}
checks={}
for target in [202411,202412]:
    w=summary['windows'][f'202407_{target}'];d=w['comparisons']
    checks[f'{target}_mean_gain_over_raw_at_least_2pp']=d['all_typed_minus_raw']['mean_pp']>=2
    for a in ['raw','shuffled']:checks[f'{target}_paired_t95_lower_over_{a}_positive']=d[f'all_typed_minus_{a}']['paired_t95_pp'][0]>0
checks['April_mean_typed_minus_raw_nonnegative']=summary['windows']['202501_202504']['comparisons']['all_typed_minus_raw']['mean_pp']>=0
summary['frozen_go_criteria']=checks;summary['passes_frozen_go_criteria']=all(checks.values());dump(O/'summary.json',summary)
with (O/'scores.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['source','target','seed','arm','n','macro_f1_percent','accuracy_percent','selected_epoch','common_unseen_f1'])
    for r in rows:wr.writerow([r['train_month'],r['test_month'],r['seed'],r['arm'],r['scores']['all']['n'],r['scores']['all']['macro_f1'],r['scores']['all']['accuracy'],r['best_epoch'],r['scores']['common_unseen']['macro_f1']])
with (O/'services.csv').open('w',newline='') as f:
    wr=csv.writer(f);wr.writerow(['source','target','service','raw_f1','typed_f1','shuffled_f1','typed_minus_raw_pp','typed_minus_shuffled_pp','positive_seeds_vs_raw'])
    for w in summary['windows'].values():
        for c,v in w['services'].items():wr.writerow([w['source'],w['target'],c,*[v['means'][a] for a in ['raw','typed','shuffled']],v['typed_minus_raw']['mean_pp'],v['typed_minus_shuffled']['mean_pp'],v['typed_minus_raw']['positive_seeds']])

lines=['# 패킷 보존 + 유형 입력 CNN 비교','',
'고정한 M2 구조와 학습 조건에서 실제 유형과 흐름 내 무작위 유형을 비교했다. 아래 수치는 5개 단일 모델의 평균이며 앙상블 결과가 아니다. ±는 시드 표준편차다.','',
'| 학습→평가 | 흐름 수 | 기존 CNN | 실제 유형 | 무작위 유형 | 실제−기존 (%p) | 실제−무작위 (%p) |',
'|---|---:|---:|---:|---:|---:|---:|']
for w in summary['windows'].values():
    vals=[f"{w['arms'][a]['mean_macro_f1']:.3f} ± {w['arms'][a]['sd_macro_f1']:.3f}" for a in ['raw','typed','shuffled']]
    diffs=[]
    for a in ['raw','shuffled']:
        d=w['comparisons'][f'all_typed_minus_{a}'];lo,hi=d['paired_t95_pp'];diffs.append(f"{d['mean_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    lines.append(f"| {w['source']}→{w['target']} | {w['arms']['raw']['n']:,} | "+' | '.join(vals+diffs)+' |')
lines+=['','차이 뒤의 구간은 같은 시드끼리의 차이에 대한 paired-t 95% 구간이다. 5개 시드의 불확실성이며 새 기관·새 월 전체의 불확실성은 아니다.','',
'## 사전 고정한 판단','',p['decision_rule'],'',f"통과: **{summary['passes_frozen_go_criteria']}**.",'',
'## 입력과 학습','',
'- 원래 첫 30개 PPI의 크기·방향·IPT·순서·패딩을 모두 보존한다. 제거, 재배열, 보충을 하지 않는다.',
'- 공개 QUIC22 사전학습 M2의 32차원 패킷 임베딩에 7개 유형 채널의 선형 임베딩을 더한다. 새 224개 가중치는 0으로 초기화한다. 원본 695,593개, 실제/무작위 695,817개 파라미터다.',
'- 유형: Initial, 0-RTT, Handshake, Retry, Version Negotiation, fixed bit, 유효 위치의 기록 비트 없음. 복수 유형을 동시에 표시한다. 128을 확정 1-RTT로 해석하거나 인증서/응용 바이트를 추정하지 않는다.',
'- 무작위 대조군은 같은 흐름의 유효 위치끼리 완전한 유형 벡터를 순열한다. 유형별 개수와 조합을 보존하므로 서비스와 상관된 흐름 수준 정보는 남는다. 학습/검증/평가의 순열은 독립이며 epoch마다 재추첨하지 않는다.',
'- 각 학습 월에서 모델/시드당 20개 서비스 × 200개 = 4,000개 학습, 별도 2,000개 검증. 공개 사전학습을 제외한 추가 라벨 예산은 모델 한 번의 학습과 검증을 합쳐 6,000개다. 시드마다 학습 표본이 달라 전체 실험의 고유 라벨 수가 6,000개라는 뜻은 아니다. 기존 source-month curation을 그대로 재사용한다.',
'- 시드 801–805, AdamW lr=1e-4, batch 128, 50 epochs/1,600 updates, warmup 5 epochs + cosine. BN running stats 고정, affine/GeM p 포함 전체 가중치 학습. source validation Macro-F1, CE, 더 이른 epoch 순 선택.',
'- 기존 raw 10개 체크포인트를 해시로 고정해 재사용하고 실제/무작위 20회를 새 학습했다. 기저 초기 가중치, 학습·검증 ID, 라벨, 배치순서, 총 업데이트를 대조했다. 1월→4월 raw 예측은 이전 실행과 행별로 정확히 일치한다.',
'- 20회 학습 완료 후에만 45개 미래월 예측을 실행했다. 평가 결과에 따라 구조·학습률·유형 정의를 바꾸지 않았다.','',
'## 중복 제외와 유형별 결과','',
'common_unseen은 해당 시드 source 학습 또는 검증의 원본 PPI와 완전히 같은 평가 입력을 세 모델에서 공통 제외한다. 사용자·장치·세션 독립성을 보장하는 조건은 아니다.','',
'| 학습→평가 | 중복 제외 실제−기존 | 중복 제외 실제−무작위 | 0-RTT 관측군 실제−기존 | 비관측군 실제−기존 |','|---|---:|---:|---:|---:|']
for w in summary['windows'].values():
    cs=w['comparisons'];ks=['common_unseen_typed_minus_raw','common_unseen_typed_minus_shuffled','observed_0rtt_typed_minus_raw','no_observed_0rtt_typed_minus_raw']
    lines.append(f"| {w['source']}→{w['target']} | "+' | '.join(f"{cs[k]['mean_pp']:+.3f}" for k in ks)+' |')
lines+=['','유형별 부분집합에 없는 서비스는 full-20 Macro-F1에서 0으로 계산한다. 서비스별 지지 수 및 존재 클래스 수는 JSON에 기록했다. 비관측군을 완전 핸드셰이크/인증서 전송군이라고 부르지 않는다.','',
'## 시간 검증 범위','',p['confirmation'],'',p['exposure_limit'],'',
'1월→4월은 이미 본 재현 구간이다. 7월→11월·12월은 이번 방법 선택과 모델 학습/체크포인트 선택에서 제외한 시간 구간이지만, 프로젝트 전체에서 완전히 처음 보는 데이터는 아니다. 한 수집망, 한 pretrained CNN, 한 예산에 대한 후향 확인이다.','',
'## 재현 산출물','',
'protocol.json, preflight.json, prepared/manifest.json, fits/*/best.pt 및 history.json, evaluation/*_pred.npz, scores.csv, services.csv, summary.json. 초기 preflight의 type_signal_after_update는 train-mode dropout도 포함하므로 유형 효과의 증거로 사용하지 않는다. 별도 eval-mode 입력 민감도 검사를 verification.json에 기록한다.','',
f"추가 학습 20회의 기록 시간 합: {new_seconds/60:.1f}분. 최종 연구 판단은 REVIEW.md 참조."]
(O/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'windows':{k:{'means':{a:v['mean_macro_f1'] for a,v in w['arms'].items()},'typed_minus_raw':w['comparisons']['all_typed_minus_raw'],'typed_minus_shuffled':w['comparisons']['all_typed_minus_shuffled']} for k,w in summary['windows'].items()},'pass':summary['passes_frozen_go_criteria']},indent=2))

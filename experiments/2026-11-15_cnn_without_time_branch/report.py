"""Report the controlled comparison, including every service and shared test support."""
import csv
from core import *


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    protocol=json.loads((HERE/'PROTOCOL.json').read_text());old_run=Path(protocol['baseline_run'])
    parent=old_run.parent.parent;candidate=HERE/'runs/physical_no_ipt_mlp_medium30k_s815'
    old_dir=parent/'full_test'/old_run.name;new_dir=HERE/'full_test'/candidate.name
    a=json.loads((old_dir/'metrics.json').read_text());b=json.loads((new_dir/'metrics.json').read_text())
    assert a['overall']['support']==b['overall']['support']
    meta=json.loads((DATA/'manifest.json').read_text());classes=meta['classes']
    y=np.load(DATA/'y.npy',mmap_mode='r');indices=np.load(DATA/'test_indices.npy');truth=y[indices]
    old_pred=np.load(old_dir/'predictions.npy');new_pred=np.load(new_dir/'predictions.npy')
    assert len(old_pred)==len(new_pred)==len(indices)
    # The same exact-input partition used by the parent campaign: test never trains.
    train=np.load(HERE/'medium/train_cap30000.npy')
    train_ids=np.load(HERE/'medium/id.npy',mmap_mode='r')[train]
    test_ids=np.load(DATA/'id.npy',mmap_mode='r')[indices]
    train_group=np.ascontiguousarray(np.load(HERE/'medium/group_hash.npy',mmap_mode='r')[train]).view('V16').ravel()
    test_group=np.ascontiguousarray(np.load(DATA/'group_hash.npy',mmap_mode='r')[indices]).view('V16').ravel()
    id_overlap=int(np.isin(test_ids,train_ids).sum());input_overlap=int(np.isin(test_group,train_group).sum())
    assert id_overlap==input_overlap==0
    overall=[];services=[]
    for subset in ['all',*a['by_month']]:
        aa=a['overall'] if subset=='all' else a['by_month'][subset]
        bb=b['overall'] if subset=='all' else b['by_month'][subset]
        assert aa['support']==bb['support']
        overall.append({'subset':subset,'rows':aa['rows'],'baseline_f1_pct':100*aa['macro_f1'],
            'physical_f1_pct':100*bb['macro_f1'],'delta_f1_pp':100*(bb['macro_f1']-aa['macro_f1']),
            'baseline_accuracy_pct':100*aa['accuracy'],'physical_accuracy_pct':100*bb['accuracy']})
        for c,name in enumerate(classes):
            services.append({'subset':subset,'service':name,'support':aa['support'][c],
                'baseline_precision_pct':100*aa['precision'][c],'physical_precision_pct':100*bb['precision'][c],
                'baseline_recall_pct':100*aa['recall'][c],'physical_recall_pct':100*bb['recall'][c],
                'baseline_f1_pct':100*aa['f1'][c],'physical_f1_pct':100*bb['f1'][c],
                'delta_f1_pp':100*(bb['f1'][c]-aa['f1'][c])})
    write_csv(HERE/'overall_comparison.csv',overall);write_csv(HERE/'services_comparison.csv',services)
    # Separate raw-classifier effects from the identically selected bias procedure.
    raw={}
    for key,path in [('baseline',old_dir),('physical',new_dir)]:
        logits=np.load(path/'logits.npy',mmap_mode='r');raw[key]=metric(truth,logits.argmax(1))
    # Paired bootstrap by exact input group, preserving duplicate/label-conflict rows.
    unique,inverse=np.unique(test_group,return_inverse=True);rng=np.random.default_rng(20261115)
    old_codes=truth.astype('i8')*C+old_pred;new_codes=truth.astype('i8')*C+new_pred;deltas=[]
    def f1(codes,weights):
        mat=np.bincount(codes,weights=weights,minlength=C*C).reshape(C,C);den=mat.sum(0)+mat.sum(1)
        return np.divide(2*mat.diagonal(),den,out=np.zeros(C),where=den>0).mean()
    for _ in range(300):
        counts=np.bincount(rng.integers(len(unique),size=len(unique)),minlength=len(unique))
        weight=counts[inverse];deltas.append(100*(f1(new_codes,weight)-f1(old_codes,weight)))
    interval=np.percentile(deltas,[2.5,97.5]).tolist()
    benchmark=json.loads((HERE/'benchmark.json').read_text())
    conversion=json.loads((HERE/'converted/comparison.json').read_text())
    result={'overall':overall[0],'raw_macro_f1_pct':{k:v['macro_f1']*100 for k,v in raw.items()},
        'prediction_disagreements':int((old_pred!=new_pred).sum()),
        'test_train_id_overlap':id_overlap,'test_train_input_group_overlap':input_overlap,
        'paired_group_bootstrap_delta_f1_95pct_pp':interval,'bootstrap_replicates':300,
        'bootstrap_limit':'Conditional on this one fitted model pair and corpus; not training-seed or external-domain uncertainty',
        'benchmark':{k:v for k,v in benchmark.items() if k!='observations'},'conversion_control':conversion,
        'baseline_sha256':sha(old_run/'best.pt'),'candidate_sha256':sha(candidate/'best.pt')}
    dump(HERE/'comparison.json',result)
    matching=json.loads((HERE/'matching_verification.json').read_text())
    assert matching['all_match'] and matching['same_batch_order'] and matching['baseline_checkpoint_unchanged']
    frozen=json.loads((HERE/'frozen_selection.json').read_text())['candidates'][0]
    size=benchmark['sizes'];bp=size['baseline']['parameters'];np_=size['physical']['parameters']
    lines=['# 시간 처리 부분을 제거한 CNN 대조 실험','',
        '기존 시간 제외 CNN과 실제 시간 처리 부분을 제거한 CNN의 53클래스 비교. 기존 결과는 재사용하고 새 모델은 공개 초기 가중치에서 재학습했다.','',
        '## 동일 조건과 변경점','',
        '- 학습 1,307,507건, 클래스당 최대30,000건, seed815,48,000 update,batch128,LR0.0005,AdamW wd0.01,BN train,MLP head. 실제 미니배치 순서 해시까지 일치.',
        '- 첫30패킷 DIR/SIZE만 입력. 시간 임베딩200×10, 구간 경계, bucketize, 시간 입력 및 첫 블록의 관련 convolution 가중치2,400개를 제거.',
        '- 나머지 초기 가중치는 정확히 동일. CPU/MPS 초기 예측 일치. 입력은 N×3×30에서 N×2×30으로 변경.',
        f'- 파라미터 {bp:,} → {np_:,}: {bp-np_:,}개({100*(bp-np_)/bp:.4f}%) 감소.',
        f'- 동일 시험 {len(indices):,}건. 학습과 행 ID 중복 {id_overlap}건, 크기·방향 입력 그룹 중복 {input_overlap}건.',
        '- 공개 사전학습 초기값을 사용하며, 기존 과제 학습 완료 가중치에서 이어 학습하지 않았다.',
        '- 보정은 calibration에서, 체크포인트 및 보정 방식은 selection에서 결정하고 최종시험 전 고정. 기존 모델과 동일한 후보·규칙 사용.',
        f"- 새 모델의 선택된 보정: {frozen['decision']}. 원시 argmax 성능도 함께 보고.",'',
        '## 전체 성능','', '| 판정 | 기존 시간0 CNN | 시간 처리 제거 CNN | 차이(%p) |','|---|---:|---:|---:|',
        f"| 일반 Macro-F1(%) | {100*a['overall']['macro_f1']:.4f} | {100*b['overall']['macro_f1']:.4f} | {overall[0]['delta_f1_pp']:+.4f} |",
        f"| 정확도(%) | {100*a['overall']['accuracy']:.4f} | {100*b['overall']['accuracy']:.4f} | {100*(b['overall']['accuracy']-a['overall']['accuracy']):+.4f} |",
        f"| 보정 전 Macro-F1(%) | {raw['baseline']['macro_f1']*100:.4f} | {raw['physical']['macro_f1']*100:.4f} | {(raw['physical']['macro_f1']-raw['baseline']['macro_f1'])*100:+.4f} |",'',
        f'입력 그룹 단위 paired bootstrap300회, Macro-F1 차이95%구간 {interval[0]:+.4f}~{interval[1]:+.4f}%p. 단일 학습시드 결과이므로 학습 변동까지 포함한 동등성 증명은 아니다.','',
        '## 기존 학습 가중치에서 직접 삭제한 대조군','',
        '재학습 검증값의 변동이 관찰되어, 기존 학습 완료 가중치와 판정 보정을 그대로 유지하고 불필요한 시간 경로만 삭제한 대조군도 추가했다. 추가 학습은0회이며, 삭제 효과와 재학습 변동을 구분하는 용도다.','',
        f"- 동일 시험 {conversion['rows']:,}건의 기존 모델 대비 예측 불일치: {conversion['prediction_disagreements_vs_baseline']:,}건.",
        f"- 일반 Macro-F1: {conversion['macro_f1_pct']:.4f}%, 정확도: {conversion['accuracy_pct']:.4f}%.",
        '- 모델과 보정은 해당 대조군의 시험 평가 전에 고정했고 시험값으로 조정하지 않았다. 전체 서비스별 결과는 converted/services.csv에 있다.',
        "- 사용: Predictor(variant='converted').predict(dir_size_array). 기본 variant='retrained'는 독립 재학습본이다.",'',
        '## 크기와 실제 추론 비용','', '| 모델 | 파라미터 | 가중치 파일(MiB) | 입력 FP32 bytes/흐름 |','|---|---:|---:|---:|']
    for key,title in [('baseline','기존'),('physical','제거 후 재학습'),('converted','기존 가중치에서 직접 삭제')]:
        s=size[key];lines.append(f"| {title} | {s['parameters']:,} | {s['serialized_weights_bytes']/2**20:.4f} | {s['input_float32_bytes_per_flow']} |")
    lines+=['','CPU4threads,FP32.각모델20회워밍업후120회교차측정.전처리검증·클리핑·패딩·전송·모델·보정·argmax포함.GPU동기화포함.PCAP읽기·모델로딩·첫30패킷수집대기제외.','',
        '| 장치 | batch | 모델 | p50(ms) | p95(ms) | p50 기준 흐름/초 |','|---|---:|---|---:|---:|---:|']
    for r in benchmark['rows']:
        lines.append(f"| {r['device']} | {r['batch']} | {r['model']} | {r['p50_ms']:.4f} | {r['p95_ms']:.4f} | {r['flows_per_second_at_median']:,.1f} |")
    lines+=['','## 서비스별 성능','', '| 서비스 | 시험 수 | 기존 F1(%) | 제거 F1(%) | 차이(%p) |','|---|---:|---:|---:|---:|']
    for r in services[:C]:lines.append(f"| {r['service']} | {r['support']:,} | {r['baseline_f1_pct']:.2f} | {r['physical_f1_pct']:.2f} | {r['delta_f1_pp']:+.2f} |")
    lines+=['','## 해석 범위','',
        '전체 월 혼합 학습의 미사용 입력 그룹 시험이며 미래 월·다른 위치의 독립 검증이 아니다. 기존에 확인한 시험을 요청에 따라 재사용한 후속 대조 실험이다. 동일 세션/기기의 변형 입력까지 독립이라고 보장하지 않는다.',
        '구조적으로 사용하지 않던 시간 경로를 제거한 대조이며, 모델의 나머지 폭/깊이는 변경하지 않았다. 입력 데이터량 감소와 전체 모델 연산/파일 크기 감소는 구분해야 한다.',
        '공유 초기 가중치의 예측은 일치한다. 재학습 후 작은 성능 차이에는 수치 계산/학습 궤적 변동이 포함되므로, 단일 시드 결과를 일반화 성능 개선의 증명으로 해석하지 않는다.',
        '새 모델 사용: predict.py의 Predictor.predict에 [N,2,30] DIR,SIZE 배열을 전달한다. 시간채널은 받지 않는다.','',
        '전체·월별 지표: overall_comparison.csv. 전체53클래스 및 월별 precision/recall/F1/support: services_comparison.csv. 원시 측정: benchmark.json.']
    (HERE/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n')
    print('COMPARISON',json.dumps({k:v for k,v in result.items() if k!='benchmark'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()

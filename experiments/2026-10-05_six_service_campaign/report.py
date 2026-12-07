"""Readable campaign results from registered comparisons, with explicit scope."""
import json
import statistics
from datetime import datetime,timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(name,default=None):
    f=HERE/name;return json.loads(f.read_text()) if f.exists() else default


def main():
    result=read('comparison_readout.json');status=read('status.json',{})
    final=read('temporal_evaluation.json',{});frozen=read('frozen_selection.json',{})
    data=read('data/manifest.json');prefix_data=read('prefix_data/manifest.json')
    metric='march_macro_f1' if final.get('status')=='complete' else 'development_macro_f1'
    label='3월 시간 분리 평가' if metric=='march_macro_f1' else '2월 개발 검증 — 최종 평가 전'
    groups={(x['cohort'],x['packet_count'],x['budget'],x['arm']):x for x in result['aggregates'] if x['metric']==metric}
    def score(cohort,packets,budget,arm):
        a=groups.get((cohort,packets,budget,arm))
        if a is None:return '진행/미평가'
        suffix=f" ± {a['seed_sd']:.2f}" if a['seed_sd'] is not None else ''
        if not a.get('all_expected_seeds_present',a['all_three_seeds_present']):suffix+=f" ({a['n']}/{a.get('expected_seed_count',3)} seed)"
        return f"{a['mean']:.2f}{suffix}"
    elapsed=None
    if status.get('finished_utc'):
        elapsed=(datetime.fromisoformat(status['finished_utc'])-datetime(2026,10,4,18,5,29,tzinfo=timezone.utc)).total_seconds()
    lines=['# 6개 서비스 로컬 실험 결과', '',f"상태: `{status.get('status','unknown')}`. 집계 시각: {result['updated_utc']}.",
        '시작: 2026-10-05 03:05:29 KST. 종료 제한: 2026-10-05 11:05:29 KST. 준비·분석·평가도 8시간에 포함한다.', '',
        f"**현재 표는 {label} macro F1(%)이다.** ±는 seed 간 표준편차이며 신뢰구간이 아니다. 1 seed만 있는 표는 반복이 완료되지 않았다.", '',
        f"완료한 학습 {result['complete_fit_count']}개, 합계 학습 시간 {result['total_fit_seconds']/60:.1f}분. 데이터 준비, 타깃 생성, 체크포인트 저장 등 전체 벽시계 시간은 별도로 추가된다. 로컬 Mac GPU를 사용했고 유료 클라우드 자원은 사용하지 않았다.", '',
        '모델 평가의 complete는 동결한 모델의 평가가 모두 끝났다는 뜻이다. 캠페인 안의 후속 학습 단계가 모두 끝났는지는 아래 진행 범위와 별도로 확인한다.', '',
        '## 단계별 완료 범위', '',
        f"- 기본 비교: {len(read('main_results.json',{}))}/9 seed·예산 조합."]
    if final.get('status')=='complete':
        findings=['## 주요 결과', '',
            f"- 시간 분리 평가: {final['evaluated']}/{final['requested']}개 동결 모델 완료. 최종 비교에 등록하지 않은 설정 탐색 pilot도 2월 결과와 체크포인트를 보존했다.",
            f"- 56,122개 파라미터의30패킷 추가입력KD 학생: 라벨50/200/1000의3월 F1은 각각 {score('original_full30',30,50,'embedded_pseudo_KD')} / {score('original_full30',30,200,'embedded_pseudo_KD')} / {score('original_full30',30,1000,'embedded_pseudo_KD')}%.",
            f"- 5패킷·라벨50의 새10seed: 반복KD {score('common_prefix',5,50,'robust_embedded_supervised_KD')} → 추가입력KD {score('common_prefix',5,50,'robust_embedded_pseudo_KD')}%. 원래3seed의개발 점수94.52%를 최종성능으로 제시하지 않는다.",
            '- 추가 입력의 개선은 3월에서도 유지됐지만 기존 라벨만 사용하는 잔차 학생의 출력KD 개선은 작았고, 사전에 정한 조건부구간은0을 포함했다. 입력 다양성과 표현을 바꾸는 효과를 단순 출력KD의 효과와 구분해야 한다.',
            '- 다음 우선순위는 동결한56k학생의 다른기간·실제클래스비율·미지서비스 오탐 검증이다. 현재 조건에서 더큰교사를 새로 사전학습하는 실험의 우선순위는 낮다.', '']
        if elapsed is not None:findings.insert(2,f"- 준비부터 평가완료까지 {int(elapsed//3600)}시간 {int(elapsed%3600//60)}분. 유용한 예정 비교와 비용 측정이 모두 끝나8시간 한도 안에서 설정을 일찍 동결했다. 보고/프로세스 정리 시간은 이후에 추가된다.")
        index=lines.index('## 단계별 완료 범위');lines[index:index]=findings
    for name,file,planned,pilot in [('동일 샘플 패킷 수','prefix_summary.json',135,135),
        ('패킷 임베딩','representation_summary.json',36,8),('최적화 횟수','optimization_summary.json',30,10),
        ('추가 교사 패킷','privileged_summary.json',36,4),('교사 라벨 추가 입력','semi_summary.json',36,8),
        ('짧은 입력의 패킷 임베딩','prefix_representation_summary.json',108,24),
        ('예산별 교사 설정','budget_teacher_summary.json',42,42),('추가 입력의 고유 개수','volume_summary.json',72,72),
        ('짧은 입력의 교사 라벨 추가 데이터','prefix_semi_summary.json',48,8),
        ('고정 조건의 새로운 seed 반복','robustness_summary.json',50,50)]:
        phase=read(file)
        if phase is None:
            lines.append(f'- {name}: 미시작/진행 중. 완료된 단계 요약이 아직 없다.')
        else:
            expected=phase.get('expected_rows',pilot if phase.get('replicate') is False else planned)
            done=len(phase['rows']);complete=phase['status']=='development_phase_complete' and done==expected
            detail='완료' if complete else '미완료/진행 중'
            if phase.get('replicate') is False:detail+='; pilot 기준에 따라 추가 반복을 선택하지 않음'
            unit='등록 arm' if file in ['budget_teacher_summary.json','volume_summary.json'] else '학습'
            lines.append(f'- {name}: {done}/{expected} {unit}, {detail}.')
    partial=[p.name for p in (HERE/'results').iterdir() if p.is_dir() and (p/'config.json').exists() and not (p/'metrics.json').exists()]
    if partial:lines.append('- 완료 지표가 없는 시작된 학습: '+', '.join(partial)+'. 체크포인트/로그를 보존했다.')
    lines.extend(['',
        '## 데이터와 학습 방법', '',
        'YouTube, Instagram, TikTok, Snapchat, Spotify, Discord의 CESNET-QUICEXT-25-XS 데이터를 사용한다. 2025년 1월은 학습, 2월은 개발 검증, 3월은 설정 동결 뒤 시간 분리 평가에 사용한다. 공식 첫 30패킷 입력/클리핑과 전체 256차원 neck을 유지한다.',
        '클래스당 라벨 50/200/1000개는 각각 학습 40/160/800개와 개발 검증 10/40/200개의 합계다. 50/200 조건은 1000 조건에서 선택한 설정을 이어받으므로 총 라벨 비용이 50/200개뿐인 실험으로 해석할 수 없다.',
        '교사는 공개 CESNET 사전학습 가중치를 복원한 전이학습 모델이다. 공식 AdamW 그룹·layerwise LR·배치별 warmup/cosine·후반부 체크포인트 선택을 재사용했다. 이번 캠페인에서 2025년 데이터를 ArcFace+KoLeo로 새로 사전학습한 것은 아니다. 원 논문의 도메인 정확도와 이번 서비스 macro F1은 대상과 지표가 다르다.',
        'MPS FP32를 사용하고 GeM은 값/기울기가 검증된 CPU FP64 구현으로 계산한다. 실행은 비트 단위로 결정적이지 않다. 데이터는 정확한 입력 중복을 제거하고 월 간 입력 겹침을 제외한 조건부 집합이며 모든 운영 트래픽을 대표한다고 단정할 수 없다.', '',
        '## 원래 30패킷 집합', '',
        '| 모델 | 라벨 50 | 라벨 200 | 라벨 1000 |', '|---|---:|---:|---:|'])
    arms=['teacher_pretrained','teacher_scratch_matched','small_CE','small_KD','small_selectedKD','width4_CE','width4_KD','residual_CE','residual_KD']
    for arm in arms:lines.append('| '+arm+' | '+' | '.join(score('original_full30',30,b,arm) for b in [50,200,1000])+' |')
    lines.extend(['', '## 동일 샘플의 패킷 수 비교', '',
        '5·10·30패킷에서 샘플 ID·라벨·날짜를 동일하게 유지한다. 짧은 입력이 같은데 라벨이 다른 사례도 남긴다. 이 집합은 위의 원래 30패킷 집합과 다르므로 두 표의 절대 점수 차이를 모델 개선으로 해석할 수 없다. 패킷 개수는 실제 서비스의 대기 시간 보장을 뜻하지 않는다.', '',
        '| 패킷 | 라벨 | 교사 | 작은 CE | 작은 KD | 잔차 CE | 잔차 KD |', '|---:|---:|---:|---:|---:|---:|---:|'])
    for packets in [5,10,30]:
        for budget in [50,200,1000]:
            lines.append(f'| {packets} | {budget} | '+' | '.join(score('common_prefix',packets,budget,arm) for arm in ['teacher_pretrained','small_CE','small_KD','residual_CE','residual_KD'])+' |')
    if any('embedded_' in x['arm'] for x in result['registered_rows']):
        lines.extend(['','## 패킷 표현과 부분 가중치 전이', '',
            '56,122개 파라미터의 같은 CNN에서 임베딩 표만 무작위/공개 사전학습 가중치로 바꾼다. CNN/head 초기화와 CE/KD 쌍의 초기화는 일치한다. 이 비교는 출력 KD에 더해 부분 가중치 전이의 효과를 구분한다. 입력이 연속값인 기존 작은 CNN과는 파라미터 수도 다르다.', '',
            '| 모델 | 라벨 50 | 라벨 200 | 라벨 1000 |','|---|---:|---:|---:|'])
        for arm in ['embedded_random_CE','embedded_random_KD','embedded_public_CE','embedded_public_KD']:
            lines.append('| '+arm+' | '+' | '.join(score('original_full30',30,b,arm) for b in [50,200,1000])+' |')
    if any('_e' in x['arm'] for x in result['registered_rows']):
        lines.extend(['','## 학생 학습 횟수', '',
            '작은 CNN의 낮은 라벨 조건에서 학습 손실이 높았으므로 고정 라벨로 최적화 횟수를 늘렸다. 새 100 epoch 대조군도 조기 종료 없이 학습한다. 가장 긴 조건은 7,500 업데이트로, 원래 라벨 1000 조건의 예정 업데이트 수와 같다. cosine 길이와 후반부 체크포인트 선택 시점도 변하므로 학습 일정 전체의 비교다.', '',
            '| 라벨 | epoch | CE | KD |', '|---:|---:|---:|---:|'])
        for budget,epochs in [(50,[100,500,2500]),(200,[100,500])]:
            for epoch in epochs:lines.append(f'| {budget} | {epoch} | '+score('original_full30',30,budget,f'small_e{epoch}_CE')+' | '+score('original_full30',30,budget,f'small_e{epoch}_KD')+' |')
    if any('_privilegedKD' in x['arm'] for x in result['registered_rows']):
        lines.extend(['','## 교사에게만 추가 패킷을 제공', '',
            '학생의 입력과 라벨, 초기화, 학습 일정은 유지하고, 같은 샘플의 30패킷 교사 출력으로 KD한다. 아래에서 기본 KD의 교사는 학생과 같은 5/10패킷을 보고, 추가 KD의 교사는 30패킷을 본다. 학생의 추론에서는 뒤쪽 패킷을 사용하지 않는다. 관측되지 않은 정보 때문에 교사의 높은 점수가 학생의 개선을 보장하지는 않는다.', '',
            '| 학생 패킷 | 라벨 | 작은 기본 KD | 작은 추가 KD | 잔차 기본 KD | 잔차 추가 KD |', '|---:|---:|---:|---:|---:|---:|'])
        for packets in [5,10]:
            for budget in [50,200,1000]:
                lines.append(f'| {packets} | {budget} | '+' | '.join(score('common_prefix',packets,budget,arm) for arm in ['small_KD','small_privilegedKD','residual_KD','residual_privilegedKD'])+' |')
    if any('embedded_pseudo_' in x['arm'] for x in result['registered_rows']):
        lines.extend(['','## 교사가 라벨을 붙인 추가 1월 입력', '',
            '같은 56,122개 파라미터 학생에서 기존 정답 라벨 입력만 반복하는 조건과, 기존 라벨 입력을 한 번씩 유지하고 교사가 라벨을 붙인 추가 입력으로 채우는 조건을 비교한다. 두 조건 모두 9,600행, 50epoch, 7,500업데이트이며 초기화·배치·warmup·cosine 일정은 같다. 추가 입력은 교사의 예측 클래스 안에서 균등 추출하고 현재 모델의 기존 라벨 입력 ID를 제외한다. 원본 ID와 라벨 출처를 별도 기록했다.',
            '추가 입력의 저장된 정답 라벨은 선택/학습에 읽지 않는다. 그러나 원본 벤치마크의 클래스 필터와 다른 캠페인 모델에는 라벨이 사용됐고, 임베딩 초기화도 이전 개발 결과로 선택했다. 따라서 현재 모델의 추가 수동 라벨 없이 학습한 진단이며 엄격한 총 라벨 비용 절감의 증거로 해석하지 않는다.', '',
            '| 모델 | 라벨 50 | 라벨 200 | 라벨 1000 |','|---|---:|---:|---:|'])
        for arm in ['embedded_supervised_CE','embedded_supervised_KD','embedded_pseudo_CE','embedded_pseudo_KD']:
            lines.append('| '+arm+' | '+' | '.join(score('original_full30',30,b,arm) for b in [50,200,1000])+' |')
    if any(x['cohort']=='common_prefix' and x['arm'].startswith('embedded_') for x in result['registered_rows']):
        lines.extend(['','## 같은 샘플에서 패킷 표현과 관측 개수', '',
            '위의 동일 ID 5/10/30패킷 집합에 같은 lookup CNN을 적용한다. 공개/무작위 lookup을 구분하고, KD 교사도 학생과 같은 패킷 개수를 본다. 아래의30패킷은 원래 full30 집합과 다르다.', '',
            '| 패킷 | 라벨 | random CE | random KD | public CE | public KD |', '|---:|---:|---:|---:|---:|---:|'])
        for packets in [5,10,30]:
            for budget in [50,200,1000]:
                lines.append(f'| {packets} | {budget} | '+' | '.join(score('common_prefix',packets,budget,arm) for arm in ['embedded_random_CE','embedded_random_KD','embedded_public_CE','embedded_public_KD'])+' |')
    if any(x['arm'].endswith('_selectedteacherKD') for x in result['registered_rows']):
        lines.extend(['','## 라벨 예산별 교사 설정 선택', '',
            '처음 정한 네 전이학습 설정을 각 seed의 라벨50/200 개발 데이터로 비교하고 accuracy·F1·CE 순으로 고른다. 같은 학생의 기존 KD와 새 교사 KD를 비교하며 학생 입력·라벨·초기화·학습 일정은 같다. 같은 설정이 선택되면 원래 체크포인트를 재사용한다. 별칭 등록은 추가 학습으로 세지 않는다.',
            '교사 설정 선택에 높은 예산의 점수를 쓰지 않았지만, 클래스 필터·학생 구조·후보 설계는 앞선 개발 실험에 영향받았으므로 전체 캠페인의 엄격한 저라벨 비용 보장으로 해석하지 않는다.', '',
            '| 라벨 | 기존 교사 | 예산별 교사 | public 기존 KD | public 새 KD | 잔차 기존 KD | 잔차 새 KD |', '|---:|---:|---:|---:|---:|---:|---:|'])
        for budget in [50,200]:
            lines.append(f'| {budget} | '+' | '.join(score('original_full30',30,budget,arm) for arm in ['teacher_pretrained','teacher_budgetselected','embedded_public_KD','embedded_public_selectedteacherKD','residual_KD','residual_selectedteacherKD'])+' |')
    if any(x['arm'].startswith('embedded_v') for x in result['registered_rows']):
        lines.extend(['','## 서로 다른 추가 입력은 얼마나 필요한가', '',
            '교사가 라벨을 붙인 추가 입력을 기존9600행 집합 안에서 줄인다. 클래스당 고유 입력 수320/800/1600은 기존 수동 라벨 입력을 포함하며, 작은 조건의 추가 입력 집합은 큰 조건의 부분집합이다. 수동 라벨 입력은 같은 위치에 한 번씩 유지하고 추가 입력만 반복하므로 총9600행·라벨 벡터·수동/교사 라벨 비중·50epoch·7500업데이트·체크포인트 주기가 같다. 추가 데이터의 다양성만 바꾸는 비교다.',
            '수동 라벨만 반복하는 대조군은 모든 조건에서 정확히 같은 기존 CE/KD 모델을 재사용하며1600 조건도 기존 결과를 참조한다. 24개를 새로 학습하고 나머지 등록 arm은 별칭이다. 클래스당 고유320/800 조건의 실제 추가 입력은 n50에서1680/4560개, n200에서960/3840개다.', '',
            '| 라벨 | 클래스당 고유 입력 | 반복 대조 CE | 반복 대조 KD | 추가 입력 CE | 추가 입력 KD |', '|---:|---:|---:|---:|---:|---:|'])
        for budget in [50,200]:
            for volume in [320,800,1600]:
                lines.append(f'| {budget} | {volume} | '+' | '.join(score('original_full30',30,budget,f'embedded_v{volume}_{regime}_{method}') for regime,method in [('supervised','CE'),('supervised','KD'),('pseudo','CE'),('pseudo','KD')])+' |')
    if any(x['cohort']=='common_prefix' and x['arm'].startswith('embedded_pseudo_') for x in result['registered_rows']):
        lines.extend(['','## 5·10패킷만 관측하는 추가 데이터 증류', '',
            '교사와 학생 모두5/10패킷만 본다. 기존 원본 ID의 January common-prefix pool 입력에서 뒤쪽 패킷을 먼저0으로 만들고, 추가 입력은 현재 수동 라벨 입력과 보이는 값이 겹치지 않도록 제외·중복 제거한다. 이 선택은 source-pool의 정답 라벨을 읽지 않는다. 수동 라벨이 충돌하는 동일 short input은 기존 학습에 그대로 유지한다.',
            '클래스당800개 고유 입력(수동 라벨 포함)을 선택하고 교사 라벨 입력만 반복해9600행으로 만든다. 기존 라벨만 반복한 대조군과 동일한50epoch/7500업데이트이며 public lookup CNN을 사용한다. 입력 개수와 초기화는 이전 개발 결과에서 선택했고, source 클래스 필터는 라벨을 사용했으므로 엄격한 총 라벨 비용 절감의 주장으로 해석하지 않는다.', '',
            '| 학생 패킷 | 라벨 | 반복 CE | 반복 KD | 추가 입력 CE | 추가 입력 KD |', '|---:|---:|---:|---:|---:|---:|'])
        for packets in [5,10]:
            for budget in [50,200]:
                lines.append(f'| {packets} | {budget} | '+' | '.join(score('common_prefix',packets,budget,arm) for arm in ['embedded_supervised_CE','embedded_supervised_KD','embedded_pseudo_CE','embedded_pseudo_KD'])+' |')
    if any(x['arm'].startswith('robust_') for x in result['registered_rows']):
        lines.extend(['','## 고정한5패킷 조건의 새로운10개 seed', '',
            '발견 실험의seed42..44와 구분해서seed45..54를 처음부터 고정했다. 클래스당학습40/개발10개를 다시 추출하고 교사와학생을 새로 학습한다. 교사 설정,public lookup,800고유입력/class,9600행/50epoch/7500업데이트를 모두 고정하며 새 hyperparameter 탐색은 하지 않는다. 원래3seed 표와 합쳐서 보고하지 않는다.',
            '이는 같은January/February pool에서 추출과 초기화를 바꾼 반복이다. 서로 독립적인10개 트래픽 기간이 아니며, 추가한 개발 라벨 비용도 있으므로 엄격한 총라벨50개 실험으로 주장하지 않는다.', '',
            '| 모델 | 새로운10seed F1 평균 ± SD |','|---|---:|'])
        for arm in ['robust_teacher_pretrained','robust_embedded_supervised_CE','robust_embedded_supervised_KD','robust_embedded_pseudo_CE','robust_embedded_pseudo_KD']:
            lines.append('| '+arm+' | '+score('common_prefix',5,50,arm)+' |')
        by_seed={}
        for r in result['registered_rows']:
            if r['arm'].startswith('robust_embedded_') and r[metric] is not None:by_seed.setdefault(r['seed'],{})[r['arm']]=r[metric]
        for method in ['CE','KD']:
            a=f'robust_embedded_pseudo_{method}';b=f'robust_embedded_supervised_{method}'
            gains=[r[a]-r[b] for r in by_seed.values() if a in r and b in r]
            if gains:
                sd=f" ± {statistics.stdev(gains):.2f}" if len(gains)>1 else ''
                lines.append(f"- 같은seed의추가입력 {method} − 반복 {method}: 평균 {statistics.mean(gains):+.2f}{sd}%p; 양의차이 {sum(g>0 for g in gains)}/{len(gains)}회. 완료쌍 {len(gains)}/10, 표준편차는 신뢰구간이 아니다.")
    uncertainty=read('paired_uncertainty.json')
    if uncertainty:
        lines.extend(['','## 사전에 정한 비교의 평가 샘플 불확실성', '',
            '3월의 동일flow ID를 클래스 안에서2000회 짝지어재추출하고, 같은고정model/seed들의 평균F1 차이를 계산했다. 아래구간은 학습된모델과 이달샘플에 조건부다. 재학습seed·다른기간·운영클래스비율의 불확실성을 포함하지 않으며 여러비교의 가설검정을 보정한구간도 아니다. 3월을 보기전에 정한세비교만 계산했다.', '',
            '| 비교 | 차이 %p | 조건부95%구간 %p |','|---|---:|---:|'])
        for r in uncertainty['rows']:
            low,high=r['conditional_95pct_interval_pp']
            lines.append(f"| {r['name']} | {r['mean_difference_pp']:+.2f} | [{low:+.2f}, {high:+.2f}] |")
    benchmark=read('inference_benchmark.json')
    if benchmark:
        lines.extend(['','## 이 Mac에서 측정한 추론 비용', '',
            f"상태: {benchmark['status']}. CPU: {benchmark.get('hardware',{}).get('cpu','확인 중')}. CPU2threads, FP32, 각조건10회 warmup 뒤100회 측정. 2월 입력을 사용하며 학습 중인 GPU와 겹치지 않는다.",
            '아래는 전처리·입력 전송·출력 회수까지 포함한 배치1의 중앙값/95분위다. 교사의 GeM은 검증된 CPU FP64 경로를 사용하므로 native GPU-only CESNET의 속도 비교로 해석할 수 없다. 패킷 수집/파싱/네트워크 대기 시간은 포함하지 않는다. 가중치 크기는 저장된tensor 크기이며 peak 실행 메모리가 아니다.', '',
            '| 모델 | 파라미터 | 가중치 MiB | CPU median/p95 ms | MPS median/p95 ms |','|---|---:|---:|---:|---:|'])
        arms=list(dict.fromkeys(r['arm'] for r in benchmark['rows']))
        for arm in arms:
            samples={r['device']:r for r in benchmark['rows'] if r['arm']==arm and r['batch']==1 and r['scope']=='host_to_host_with_preprocessing'}
            if not samples:continue
            anyrow=next(iter(samples.values()))
            cells=[f"{samples[d]['median_ms']:.3f}/{samples[d]['p95_ms']:.3f}" if d in samples else '진행 중' for d in ['cpu','mps']]
            lines.append(f"| {arm} | {anyrow['parameters']:,} | {anyrow['fp32_parameter_bytes']/1048576:.3f} | "+' | '.join(cells)+' |')
        lines.extend(['', '배치1에서는CPU가 빨랐고, 배치64에서는MPS가 빨랐다. 아래는 같은host-to-host 측정의배치64 중앙값이다.', '',
            '| 모델 | CPU batch64 ms | MPS batch64 ms |','|---|---:|---:|'])
        for arm in arms:
            samples={r['device']:r for r in benchmark['rows'] if r['arm']==arm and r['batch']==64 and r['scope']=='host_to_host_with_preprocessing'}
            cells=[f"{samples[d]['median_ms']:.3f}" if d in samples else '진행 중' for d in ['cpu','mps']]
            if samples:lines.append('| '+arm+' | '+' | '.join(cells)+' |')
    lines.extend(['','## 비교의 해석', '',
        'CE는 제공된 하드 라벨로 학습하고, KD는 같은 학생 초기화·샘플에 교사의 출력 분포를 추가한다. 추가 입력의 CE 하드 라벨은 교사의 예측이며 수동 정답 라벨과 구분한다. 표준 KD는 alpha=.5, T=2와 T² KL을 사용한다. 선택된 KD는 2월 검증으로 alpha/T 또는 특징 정렬을 선택했고, 추가 선택 편향이 있으므로 표준 KD 대조군도 함께 보존한다.',
        '2월 점수는 설정/체크포인트 선택에 사용됐다. 3월 점수는 이 캠페인의 시간 분리 평가이며 프로젝트의 모든 과거 실험에서도 전혀 열리지 않았다고 주장하지 않는다. 균등 클래스 집합이므로 운영 환경의 클래스 비율로 가중한 성능은 별도 평가가 필요하다.', '',
        f"동결 후 평가 완료: {final.get('evaluated',0)}/{final.get('requested','아직 동결 전')} 모델.", '',
        '## 산출물', '',
        '- `comparisons.csv`: 각 seed·예산·모델의 개발/3월 점수, 파라미터, 학습 시간.',
        '- `paired_KD.csv`: 같은 학생의 CE 대비 KD 차이와 초기화 일치 여부.',
        '- `aggregates.csv`: 세 seed의 평균과 표준편차. 원래 집합/공통 패킷 집합을 분리한다.',
        '- `decisions.json`, `campaign.log`: 실패와 후속 선택 이유를 포함한 전체 진행 기록.',
        '- `frozen_selection.json`, `temporal_evaluation.json`: 평가 전 동결한 모델과 실제 평가 바인딩.',
        '- `results/*/`: 재개 체크포인트, 입력/코드 해시, 예측과 클래스별 혼동행렬.', ''])
    if frozen.get('development_recommendations'):
        lines.extend(['## 평가 전 정한 후보', '',
            '같은 집합·예산에서 세 seed의 개발 점수가 모두 있는 학생 중 최고점 1%p 이내의 가장 작은 모델을 후보로 동결했다. 평가 결과에 따라 보류할 수 있으며, 3월 점수로 새 설정을 튜닝하지 않는다.', ''])
        for candidate in frozen['development_recommendations']:
            lines.append(f"- {candidate['dataset']}, 라벨 {candidate['budget']}: {candidate['arm']} ({candidate['parameters']:,}개, 개발 평균 {candidate['mean_development_macro_f1']*100:.2f}%).")
    lines.extend(['','## 다음 작업', '',
        '패킷 수, 입력 표현, 최적화 횟수, 교사에게만 추가 패킷을 제공하는KD, 교사 라벨의 추가 입력을 비교했다. 이어 예산별 교사 설정, 고유 추가입력 수, 짧은입력 증류와 새로운10seed 반복, 로컬 추론 비용을 확인했다.',
        '최종 평가 뒤에는 동결한 작은 모델이 3월에도 CE/KD 개선을 유지하는지 먼저 판단한다. 유지되면 후속 검증의 우선순위는 추가 시기의 시간 변화, 실제 클래스 비율, 여섯 클래스 밖의 미지 서비스 오탐, 장치에서의 지연/메모리 측정이다. 이번 캠페인의 3월 결과를 같은 테스트에서 다시 튜닝하는 근거로 쓰지 않는다.',
        '라벨 1000 조건의 교사는 이미 개발 점수가 거의 포화돼 있으므로, 새 대형 교사를 다시 사전학습하는 비용의 필요성은 낮은 라벨 조건과 최종 시간 분리 결과를 보고 결정한다.', ''])
    (HERE/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(report=str(HERE/'REPORT.md'),metric=metric,status=status.get('status'))))


if __name__=='__main__':main()

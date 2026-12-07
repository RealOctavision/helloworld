"""Write the requested attribution, main-study recommendation and Google results."""
from pathlib import Path
import csv,json
HERE=Path(__file__).resolve().parent;O=HERE/'controls_google';G=HERE/'google_specialist'
def read(p):return json.loads(p.read_text())
def rows(p):return list(csv.DictReader(p.open()))
def table(h,rs):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|',*['| '+' | '.join(map(str,r))+' |' for r in rs]])
def link(label,p):return f'[{label}]({p.resolve()})'

def main():
    assert (G/'followup_complete.json').exists()
    controls=rows(O/'controlled_comparisons.csv');decision=rows(O/'decision_rule_controls.csv')
    test=rows(HERE/'final_results/all_test_models.csv');selection=rows(HERE/'full_selection_overview.csv')
    gt=rows(O/'google_specialist_summary.csv');existing=rows(O/'google_existing_summary.csv');gs=rows(O/'google_specialist_services.csv')
    routing=read(O/'routing_summary.json');ci=read(O/'google_specialist_paired_ci.json')['rows']
    ef=read(O/'paired_effects.json')['rows'];membership=read(O/'diagnostic_verification.json')['records']
    matched=[]
    labels=[('Linear to MLP,30k','선형층→MLP · 3만 cap'),('Scratch to public init,30k','새 초기화→공개 초기화 · 3만 cap'),
            ('MLP readout,2k','선형층→MLP · 2000 cap'),('Position readout,2k','선형층→위치 구간층 · 2000 cap'),
            ('LR1e-4 to5e-4,10k','학습률1e-4→5e-4 · 1만 cap'),('BN frozen to adaptive,10k','BN통계 고정→적응 · 1만 cap'),
            ('Hard vs matched random,2k','무작위→hard-negative · 2000 cap'),('Diversity vs matched random,10k','무작위→다양성 우선 · 1만 cap')]
    for key,label in labels:
        rr=[next(r for r in controls if r['comparison']==key and r['arm']==a) for a in ['no_ipt','with_ipt']]
        matched.append([label,*[f"{float(r['before_f1_pct']):.2f}→{float(r['after_f1_pct']):.2f} ({float(r['delta_pp']):+.2f})" for r in rr],rr[0]['split']])
    dr=[]
    for k,label in [('raw','보정 없이 argmax'),('prior_alpha1','train prior를 고정계수1로 반영'),('selected','calibration/selection에서 고정한 최종 판정')]:
        dr.append([label,*[f"{float(next(r['macro_f1_pct'] for r in decision if r['run']==f'public_trainbn_mlp_medium30k_{a}_s815' and r['decision']==k)):.2f}" for a in ['no_ipt','with_ipt']]])
    data_rows=[]
    for arm in ['no_ipt','with_ipt']:
        r=next(r for r in controls if r['comparison']=='Data10k to30k,linear' and r['arm']==arm)
        data_rows.append([arm,'477,626 /24,000','1,307,507 /48,000',f"{float(r['before_f1_pct']):.2f}→{float(r['after_f1_pct']):.2f}",f"{float(r['delta_pp']):+.2f}"])
    trace=[]
    for stem,label in [('base','XS2000 cap·12k update·LR1e-4·BN고정'),('medium10k','M1만 cap·24k update·LR1e-4·BN고정'),
        ('public_frozenbn_lr5_medium10k','같은1만 데이터·LR5e-4'),('public_trainbn_medium10k','같은1만 데이터·BN적응'),
        ('public_trainbn_medium30k','M3만 cap·48k update·선형층'),('public_trainbn_mlp_medium30k','같은3만 데이터·MLP층')]:
        trace.append([label,*[f"{float(next(r['macro_f1_pct'] for r in selection if r['run']==f'{stem}_{a}_s815')):.2f}" for a in ['no_ipt','with_ipt']]])
    google=[]
    for mode,label in [('full53_google_classes','전체53종 시험의 Google25종별 F1 평균'),('google_rows_unrestricted53','Google행만 평가·53종 출력 유지'),('oracle_google25','Google행만 평가·후보25종 제한')]:
        google.append([label,*[f"{float(next(r['macro_f1_pct'] for r in existing if r['run']==f'public_trainbn_mlp_medium30k_{a}_s815' and r['mode']==mode and r['subset']=='all')):.2f}" for a in ['no_ipt','with_ipt']]])
    for mode,label in [('frozen53_google_recalibrated','기존53종CNN·Google용 판정 재보정'),('trained_google25','Google전용 새 학습CNN')]:
        google.append([label,*[f"{float(next(r['macro_f1_pct'] for r in gt if r['arm']==a and r['mode']==mode and r['subset']=='all')):.2f}" for a in ['no_ipt','with_ipt']]])
    weak=[]
    for n in ['google-drive','google-imasdk','google-docs','google-translate','google-fonts','google-background']:
        vals=[next(r for r in gs if r['arm']==a and r['mode']==mode and r['subset']=='all' and r['service']==n) for a,mode in
            [('no_ipt','frozen53_google_recalibrated'),('no_ipt','trained_google25'),('with_ipt','frozen53_google_recalibrated'),('with_ipt','trained_google25')]]
        weak.append([n,vals[0]['support'],*[f"{float(r['f1_pct']):.2f}" for r in vals]])
    route=[[a,f"{v['base_macro_f1_pct']:.2f}",f"{v['bias_only_routed_macro_f1_pct']:.2f}",f"{v['routed_macro_f1_pct']:.2f}",f"{v['routed_macro_f1_pct']-v['bias_only_routed_macro_f1_pct']:+.2f}"] for a,v in routing.items()]
    gp=read(G/'PROTOCOL.json');complete=read(G/'pair_verification.json')
    lines=['# 개선 원인 구분과 구글 전용 후속 실험',
        '기존53종 결과는 보존하고, 요청한 동일 조건 대조와 Google계열 분류를 추가 분석했다. **전체 상승분을 데이터 증가의 효과와 구조 개선 효과로 정확히 나눌 수는 없다.** 기존 데이터 확대에서 업데이트 수도 함께 늘었기 때문이다. 대신 동일 데이터·학습 예산의 대조에서 확인된 효과는 아래처럼 분리할 수 있다. 단위는 일반 Macro-F1 %, 괄호는%p다.',
        '## 1. 같은 데이터와 학습 조건에서 확인한 효과',table(['변경','시간 제외','시간 포함','평가 구역'],matched),
        '3만 cap의 초기화/MLP 대조는 학습행1,307,507개, 배치128,48,000update, 학습률5e-4, BN적응, seed815, MPS와 표본 순서를 맞췄고 선택 체크포인트도 모두48,000이다. 초기화 비교는 가중치 초기값만 다르고, MLP비교는 읽기층의 정규화·비선형·용량이 함께 달라진다. 이를 비선형 하나의 효과로 부르지 않는다.',
        '모델별 판정 보정의 차이를 줄인 공통 규칙에서도MLP이득이 남았다. 동일한train-prior계수1을 적용하면 선형83.34/84.70%→MLP84.59/85.47%(제외+1.24/포함+0.77%p)다. 보정 없이argmax할 때도 선형64.62/66.36%→MLP66.48/68.49%였다.',
        '2000 cap 읽기층과1만 cap 학습률 비교는 최대 학습 예산과 선택 규칙이 같지만 선택된 체크포인트 step이 다른 경우가 있다. 따라서 동일 최종step만의 대조보다 근거가 약하다. 표본 선택 비교는 클래스·월별 수를 맞췄지만 개별 학습행은 의도적으로 다르다. selection에서 확인한 효과와 최종test 결과를 섞어 같은 검증 수준으로 제시하지 않는다.',
        table(['3만 cap 대조','시간 트랙','시험 차이%p','일자 대응 bootstrap95%구간'],[[r['effect'],r['arm'],f"{r['delta_pp']:+.3f}",f"{r['paired_day_ci95_pp'][0]:+.3f} ~ {r['paired_day_ci95_pp'][1]:+.3f}"] for r in ef]),
        '위 구간은 고정된 한 학습시드에서 시험 일자의 표본 변동을 나타낸다. 여러 학습시드의 재현성이나 외부 환경의 효과를 입증하지 않는다.',
        '## 2. 판정 보정 효과는 구조 개선과 별개다',table(['동일한 최종 단일CNN의 판정','시간 제외 test','시간 포함 test'],dr),
        '**84.91%/85.99%는 CNN가중치와 판정 보정을 함께 사용하는 시스템의 점수다.** 클래스 균등 샘플링으로 학습한 모델을 자연 빈도 데이터에 그대로 적용할 때 일부 희귀 서비스를 과다 예측하는 문제가 크다. train prior는 원래 학습 모집단의 클래스 비율을 반영하는 고정 로그점수 보정이다. 최종 클래스/관측길이 보정은 별도 calibration에서 학습하고 selection에서 선택한 것을 test에 그대로 적용했다. 확률이 잘 보정됐다는 뜻은 아니다.',
        '이번 raw/prior/selected 분해는 저장된 동일 가중치의 시험 logits에 대한 요청 후속 진단이다. 추가로 모델이나 보정값을 test에 맞추지 않았다. cap은 gradient 학습행 상한이며, 전체 학습 모집단의 prior와 대규모 calibration 라벨도 사용하므로 cap만큼의 라벨만 쓴 few-shot 실험이 아니다.',
        '## 3. 데이터 증가만의 효과는 아직 분리하지 못했다',table(['트랙','기존 행/update','확대 행/update','selection F1','차이%p'],data_rows),
        '위 약+2.24%p는 **데이터와 학습량을 함께 확대한 효과**다. 기존2000개와 최종3만개 사이의 전체 약12%p 상승을 전부 데이터 효과 또는 새 모델 구조 효과라고 말하면 안 된다. 다음 표는 같은 전체selection에서의 개발 경로이며, 순서에 따른 관측 차이를 원인별 독립 기여율로 해석하지 않는다.',
        table(['개발 경로','제외 selection','포함 selection'],trace),
        '데이터만의 효과를 확인할 최소 추가 대조는 **동일한 선형CNN에서1만/3만 cap ×24k/48k update의2×2**다. 기존1만24k·3만48k를 재사용하고3만24k·1만48k만 새로 실행하면 된다(시간 유무 각각). 같은 LR·BN·초기화·배치·스케줄 규칙·판정 선택 규칙을 유지한다. 24k와48k의 차이는 학습 지속시간과 해당 길이에 맞춘 cosine schedule의 효과를 포함한다. 이번 요청에서는 이4개 추가 학습을 실행하지 않았고, Google전용 학습2개를 실행했다.',
        '## 4. 주실험과 최종 모델 권고',
        '- **주실험:** 같은3만 cap·48k update에서 새 초기화+선형 / 공개 초기화+선형 / 공개 초기화+MLP를 시간 유무로 비교한다. 이6개 결과는 이미 같은test에 있다. 판정 보정 전/후를 같은 가중치에서 따로 제시한다.\n- **주력 모델:** 공개 초기화 CNN+MLP+저장된 판정 보정. 시간 제외를 기본 모델로, 시간 포함을 성능/강건성 대조 트랙으로 유지한다. 분할·표본·조건을 고정한 추가 학습시드 재현을 우선 보강한다.\n- **추가 실험:** 데이터×업데이트 대조, 시간 교란, 월별/서비스별 분석, Google전용 후속 비교를 분리한다. 새로운 모델 선택에는 새 개발/시험 구역을 확보한다.\n- **최고 성능 구성:** CNN+Graph는 별도 추가 결과로 보존한다. 새 독창적 최적 구조라는 주장보다 정확도와 비용의 교환으로 설명한다.',
        'Graph결합은 같은test에서 제외+0.309%p/포함+0.206%p다. Graph학습행477,626개는 CNN3만cap학습행의 부분집합이므로 새 고유 학습행은 늘지 않지만,24k update의 별도 모델 학습과 추가 추론이 든다. 파라미터는816,074→1,517,267개다. 기존MPS batch256 측정에서 단일CNN약9ms→결합약27~28ms로 약3배다. 단일CNN도 목표를 넘기 때문에 주실험의 설명력과 운용 비용을 고려하면 단일 모델이 중심으로 적합하다. 이는 기존 최고성능 시험 결과를 없애거나 시험 후 새최고 모델을 고른다는 뜻이 아니다.',
        '## 5. 구글만 구분하는 성능',
        '범위는Google-prefixed라벨에YouTube·Firebase Crashlytics·Chrome Remote Desktop을 더한 **24서비스+google-background=25종**이다. Google25종 시험은530,540행이다. 전체53종 시험에서 Google클래스 F1만 평균하는 경우에는 비구글에서 들어오는 오탐도 포함한다. Google행만 평가하는 경우에는 그 오탐이 없어지므로 수치가 달라진다.',
        table(['평가/구성','시간 제외 F1','시간 포함 F1'],google),
        '후보25종 제한은 입력이Google이라고 미리 알려준 조건이다. Google전용 모델은 기존53종CNN의Google학습행656,601개만 사용해 새로 학습했고 두 트랙의 초기값/행/표본 순서/설정을 확인했다. 전체22640 update로 서비스별 기대 표본 노출을 기존48000/53과 거의 같게 맞췄다(비율0.999933). **전체 업데이트 수가 같은 대조는 아니다.** 출력 수25개, 비구글 음성 학습표본 제거, Google용 체크포인트 선택이라는 차이를 함께 포함한 전용 학습 구성의 비교다.',
        '기존53종 모델에도Google calibration/selection으로 같은 prior·클래스·길이 보정 후보를 적용하고 원래 판정을 추가 fallback으로 보존했다. 새학습 없이 가능한 보정의 이득을 전용 학습 효과로 오인하지 않기 위한 대조다. 전용 모델2개와 보정은 시험 전에 고정했다. 이번test는 기존에53종을 평가한 데이터의 부분집합이므로 새로운 블라인드 외부 검증은 아니다.',
        table(['전용 학습 − 기존53종 Google재보정','시험 차이%p','일자 대응95%구간'],[[r['arm'],f"{r['delta_pp']:+.3f}",f"{r['paired_day_ci95_pp'][0]:+.3f} ~ {r['paired_day_ci95_pp'][1]:+.3f}"] for r in ci]),
        '전용 학습의 관측 이득은 약+0.17/+0.19%p이고, 두 대응 구간이 모두0을 포함하므로 이 조건에서 안정적인 우위를 확인했다고 말하기 어렵다. Google25종 평균은80%를 넘지만 Drive·IMASDK는 여전히50%대다. 구글 내부 서비스 구분의 핵심 오류가 전용 학습만으로 해결되지는 않았다.',
        table(['서비스','시험 수','기존 제외','전용 제외','기존 포함','전용 포함'],weak),
        f"![Google서비스별 비교]({(O/'google_specialist_services.png').resolve()})",
        '## 6. Google여부를 모델이 판단하게 했을 때',
        '기존53종 단일CNN은 Google계열 여부에 대해 정밀도 약99%, 재현율 약98.4~98.6%다. 하지만 Google 내부의 Drive/Docs/Translate/IMASDK 혼동이 남는다. 실제정답으로 라우팅한25종 점수를 전체53종 개선으로 주장하지 않기 위해, **기존53종CNN이Google이라고 예측한 경우에만 전용CNN으로 세분화**하는 규칙도 전용모델의test 확인 전에 기록했다. 임계값이나 가중치를 조정하지 않았다.',
        table(['트랙','기존 단일CNN 53종F1','Google판정 보정만 추가','전용CNN으로 세분화','전용−보정만 %p'],route),
        '같은Google예측 게이트에서 기존CNN의25개 출력에Google용 판정 보정만 적용하는 대조도 계산했다. 이 대조는 새신경망 추론이 필요하지 않으며, 전용CNN 추가의 이득을 판정 보정만의 이득과 구분한다.',
        '원래 단일CNN에 비해 전체53종 F1은약+0.09/+0.08%p이고, 판정 보정만 추가한 대조에 비해서는약+0.05/+0.07%p다. 현재 근거에서는 추가CNN 비용을 들여Google전용2단계를 주모델로 채택할 이유가 약하다. **주력은53종 단일CNN+MLP+판정 보정으로 유지하고, Google전용 모델은 완료된 보조/음성 결과로 보존한다.**',
        '2단계 결과는 전체912,170행에서 평가했고, 실제 라벨은 라우팅 결정에 사용하지 않았다. 추가 모델·추론 비용이 드는 후속 진단이며, 이 결과로 기존53종 주모델을 자동 교체하지 않는다. 두 단계의 서비스별/월별 결과도 저장했다.',
        '## 파일',
        '\n'.join('- '+link(label,p) for label,p in [
            ('동일 조건 대조 CSV',O/'controlled_comparisons.csv'),('판정 규칙 분해',O/'decision_rule_controls.csv'),
            ('기존 모델 Google 분석',O/'google_existing_summary.csv'),('Google전용 전체·월별 비교',O/'google_specialist_summary.csv'),
            ('Google전용 서비스별 비교',O/'google_specialist_services.csv'),('Google주요 혼동',O/'google_specialist_confusions.csv'),
            ('Google모델 사용법',G/'model_bundle/README.md'),('Google실험 사전 조건',G/'PROTOCOL_KO.md'),
            ('예측 기반2단계 제외 결과',G/'routing_no_ipt/overall.csv'),('예측 기반2단계 포함 결과',G/'routing_with_ipt/overall.csv')])]
    (HERE/'FOLLOWUP_CONTROLS_GOOGLE.md').write_text('\n\n'.join(lines)+'\n')
    print('REPORT_WRITTEN',HERE/'FOLLOWUP_CONTROLS_GOOGLE.md')

if __name__=='__main__':main()

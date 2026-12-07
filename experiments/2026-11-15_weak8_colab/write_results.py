"""Build the Korean results report exclusively from recovered measurements."""
from pathlib import Path
import csv,json,numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads((H/p).read_text())
def table(lines,header,rows):
    lines += ['','|'+'|'.join(header)+'|','|'+'|'.join(['---']*len(header))+'|']
    lines += ['|'+'|'.join(str(v) for v in r)+'|' for r in rows]
def main():
    frozen=read('frozen.json');overall=list(csv.DictReader((H/'overall_results.csv').open()));services=list(csv.DictReader((H/'service_results.csv').open()));months=list(csv.DictReader((H/'month_results.csv').open()));ci=read('uncertainty.json');aug=read('augmentation_manifest.json');classes=read('assets/classes_manifest.json')['classes'];weak=[49,20,9,30,13,45,10,8]
    def result(cohort,track,version):return next(r for r in overall if r['cohort']==cohort and r['track']==track and r['version']==version)
    primary=frozen['primary_track'];selected=frozen['deployment'][primary]['source'];r=result('natural_confirmation',primary,selected);target=float(r['macro_f1_pct'])>=90
    primary_base=result('natural_confirmation',primary,'legacy')
    primary_ci=next(v for v in ci if v['cohort']=='natural_confirmation' and v['track']==primary and v['group']=='all53')
    lines=['# 취약 8종 개선 실험 결과','',f'**전체53 Macro-F1 90% 목표: {"추가 원본 확인셋에서 달성" if target else "아직 미달성"}.** 검증으로 미리 고른 주 모델 `{primary}` / `{selected}`의 추가 원본 확인셋 Macro-F1은 **{float(r["macro_f1_pct"]):.4f}%**다. 정확도·Google 일부 평균·학습 점수로 목표를 대체하지 않았다.','',
      f'주 모델 점수의 수집일 부트스트랩95% 구간은 **{primary_ci[selected+"_low95_pct"]:.3f}~{primary_ci[selected+"_high95_pct"]:.3f}%**다. 고정 모델의 표본 불확실성을 나타내며 학습 시드나 외부 네트워크의 변화를 포함하지 않는다.','',
      f'같은 원본 신규 행에서 이전 모델 대비 전체53 Macro-F1은 **{float(primary_base["macro_f1_pct"]):.4f}%→{float(r["macro_f1_pct"]):.4f}%**, 전체 정확도는 **{float(primary_base["accuracy_pct"]):.4f}%→{float(r["accuracy_pct"]):.4f}%**다. 정확도와 Macro-F1은 서로 다른 지표다.','',
      '학습과 보정값 학습은 Colab CLI의 L4 GPU 런타임에서 실행했다. 로컬에서는 자료 준비·진단·결과 집계와 배포 모델의 추론 확인을 수행했다. 패킷 내용 복호화, IP·도메인·SNI·포트·행ID·월·절대시각을 예측 입력으로 사용하지 않았다.','',
      '![전체53과 취약8의 같은 신규 원본 평가 비교](results_comparison.png)','',
      '## 1. 무엇이 어려웠나','',
      '기존 참고 시험에서 전체53은87.20%, 취약8 평균은65.22%, 나머지45 평균은91.11%였다. 나머지45가 그대로라면 취약8 평균이83.74%까지 올라야 전체90%가 된다. 따라서 약한 서비스 몇 개의 임계값을 조금 바꾸는 것으로 해결되는 작은 차이는 아니다.','',
      '정밀도는 “이 서비스라고 예측한 것 중 얼마나 맞는가”, 재현율은 “실제 이 서비스인 것을 얼마나 찾았는가”다. 아래 혼동은 기존 모델의 진단이며 원인을 단정한 인과 분석은 아니다.']
    diagnosis=read('diagnostic.json')['with_ipt']
    lines += ['','학습 풀에서 원 배열을 대조한 구체적인 예도 있다. 한 그룹은 첫30패킷의 크기·방향이 정확히 같은44건인데 Fonts12건·Ads3건·Gstatic11건 등6개 라벨로 나뉘었다. Messenger·Facebook 웹을 포함한4개 라벨도30개 입력이 같은 예가 있었다. 크기·방향만 보는 분류기에 실제 모호성이 있음을 보여주지만, 선택한 몇 개 예시로 전체 성능 상한이나90% 불가능성을 추정할 수는 없다. [입력 일치 예시](ambiguity_examples.json)']
    explanations={49:'짧은 흐름에서 누락이 많고, 일반 배경의 작은 오탐률도 희귀 서비스 정밀도를 크게 떨어뜨림',20:'광고·Google 배경·Fonts와 겹치는 초기 패턴; 짧은 흐름도 취약',9:'틀린 사례도 대체로30패킷을 채움; 단순 길이 부족만으로 설명 안 됨',30:'Facebook 웹과 양방향 혼동, 기존 M 학습 보유량4,543건',13:'배경·Ads로 놓치는 문제와 일반 배경을 Translate로 잡는 문제 동시 발생',45:'배경과 양방향 혼동, 기존 M 학습2,584건과 이전 시험355건으로 불확실성 큼',10:'30패킷을 채워도 YouTube·Google 배경으로 누락; 재현율이 낮음',8:'이미 학습10만 건; Ads·Gstatic·Google 배경과의 경계 문제'}
    table(lines,['서비스','기존 F1','주로 놓친 대상','진단'],[[classes[c],f'{100*diagnosis[classes[c]]["f1"]:.2f}%',', '.join(v['service'] for v in diagnosis[classes[c]]['FN'][:3]),explanations[c]] for c in weak])
    lines += ['','정답 서비스→오분류 대상과 반대로 잘못 유입된 오탐 건수, 패킷 길이·월별 분해는 [취약8 상세 진단](DIAGNOSIS_KO.md)에 모두 정리했다. 예를 들어 일반 배경650,104건 중539건(0.083%)만 Usercentrics로 넘어와도 실제로 맞힌 Usercentrics635건과 비슷한 규모다. 희귀 서비스의 누락만 줄이는 접근은 오탐 때문에 실패할 수 있다.','',
      '공개 익명 목적지를 진단용으로만 대조했다. Messenger→Facebook 웹171건, Docs→YouTube620건은 혼동 상대 라벨도 같은 목적지에서 관측됐다. 반면 Fonts→Ads5,902건과 IMA→Ads885건은 그렇지 않았다. 맞힌 Google/Facebook 사례도 대부분 다중 라벨 목적지이므로 공통 서버가 오류의 원인이라고 단정할 수 없다. 개별 식별자를 저장하거나 모델 입력으로 쓰지 않았다. [집계](server_diagnostic.json)','',
      '수집기의 QUIC_MULTIPLEXED 표시를 진단에만 사용해 보니, 양성 비율이 Drive의 오분류/정답 사례에서21.71%/3.03%, Docs에서27.60%/4.16%, Messenger에서20.43%/4.68%였다. 복수 연결 징후와 오류가 함께 나타나는 단서다. 반면 Usercentrics·Joinhoney에서는 오분류 쪽 비율이 더 높지 않았다. 이 값은 추출기 정의에 따른 지표이며 HTTP/3 스트림 혼합의 직접 증거나 인과관계는 아니다. SNI 비교가 관련된 필드여서 예측 입력으로는 사용하지 않았고, 해당 사례를 평가에서 제거하지도 않았다. [집계](multiplex_diagnostic.json)','',
      '## 2. 비교 자료와 시험 구분','',
      f'기존 CNN 학습 행 **{aug["old_rows"]:,}개**를 모두 보존하고 공식 전체 자료에서 **{aug["added_rows"]:,}개**를 추가해 **{aug["rows"]:,}개**로 확장했다. 추가 행의 크기·방향 패턴 중 기존 학습에 없던 고유 그룹은 **{aug["added_unique_size_direction_groups_absent_old"]:,}개**다. 새 행 수와 독립적인 패턴 수는 같은 개념이 아니다.','',
      '추가 표본은 기존 그룹 해시의 학습 구간0에서만 가져왔다. 기존 학습의 ID·라벨·첫30패킷·전체흐름 통계가 원본과 모두 같은지 확인했다. 학습량 확대는 새로운 알고리즘의 효과와 별도로 취급한다.']
    lines += ['','확장 상한은 일반 서비스당100,000행, 배경 라벨당200,000행이다. 기존100,000행을 이미 채운 서비스는 기존 행을 그대로 보존하므로 새 원본 행이 추가되지 않았다. 예를 들어 Fonts의 학습 풀은 그대로100,000행이다. 따라서 “모든 서비스의 데이터가 똑같이 늘었다”는 실험이 아니며, 서비스별 실제 증가량과 실제 학습 노출을 함께 확인해야 한다.']
    table(lines,['서비스','기존 M 학습 풀','확장 후 학습 풀','증가'],[[classes[c],f'{aug["old_support"][c]:,}',f'{aug["support"][c]:,}',f'{aug["support"][c]-aug["old_support"][c]:+,}'] for c in weak])
    coverage=read('sample_coverage.json');co=coverage['expanded_control_with_ipt'];cn=coverage['expanded_data_with_ipt']
    lines += ['',f'위 숫자는 **사용 가능한 학습 풀**이다. 이번 CNN 추가16,000회에서는 두 조건 모두 {co["draws"]:,}번 표본을 뽑았다. 그중 실제로 본 고유 행은 기존 자료 조건 **{co["unique_rows_seen"]:,}개**, 확장 자료 조건 **{cn["unique_rows_seen"]:,}개**이며, 확장 조건에서 새 원본 행을 실제로 본 수는 **{cn["unique_added_source_rows_seen"]:,}개**다. 초기 모델의 이전 학습 노출은 이 집계에 포함하지 않았다. 저장된 배치 순서 해시와 일치하는 난수 재생으로 확인했으며 모델을 다시 학습한 것은 아니다. [표본 노출 집계](sample_coverage.json)']
    table(lines,['평가 코호트','성격','해석'],[
      ['기존 참고 시험','4,327,793행, 이전에 결과를 분석함','기존 모델의 진단용. 새 모델 후속 참고 평가는 세션 종료로 완전한 결과를 회수하지 못해 최종 비교표에서 제외'],
      ['M 새 확인셋',f'{result("confirmation",primary,"legacy")["rows"]}행, XS와 같은 패턴 그룹 제외','이 조건의 표본에서 검증. 원래 전체 분포보다 쉬울 수 있어 점수를 직접 섞지 않음'],
      ['추가 원본 확인셋',f'{r["rows"]}행, 기존 M·XS에 없는 행','클래스당 수를 맞추지 않고 XS 패턴도 제외하지 않음. 학습·선택에 사용하지 않고 모델 고정 후 평가']])
    overlap=read('confirmation_overlap_audit.json')['natural_confirmation']
    lines += ['',f'추가 원본 확인셋은 **행 ID가 새롭지만 모든 과거 검증 패턴까지 새로운 것은 아니다.** {overlap["rows_with_historical_XS_selection_pattern"]:,}행({overlap["historical_selection_pattern_pct"]:.2f}%)의 첫30 크기·방향 패턴은 과거 XS 개발 검증에도 있었다. 시간·전체흐름 특징까지 정확히 같다는 뜻은 아니다. 두 새 확인셋 모두 이번53종 지도학습 풀의 패턴과 중복은0행이며, M 새 확인셋은 과거 XS 검증 패턴과도0행이다. 공개 기반 모델의2022년 사전학습 자료까지 원 배열로 중복 검증한 것은 아니다. 따라서 원본 신규 행 결과와 완전히 새 크기·방향 패턴 결과를 구분해 함께 보고한다. [라벨·예측을 열지 않고 수행한 중복 감사](confirmation_overlap_audit.json)']
    lines += ['','모두 같은 CESNET 수집 환경에서 나온 자료다. “새 행에서 확인”과 “다른 네트워크·다른 위치에서 검증”은 다르다. 그룹 해시로 나눈 코호트의 분포도 전체 원본과 완전히 같다고 보장하지 않는다.','',
      '## 3. 어떤 실험을 했고 무엇이 효과가 있었나','',
      '아래는 같은 개발 검증 부분표본의 수치다. 최종 확인셋 점수가 아니며, 개선안 선택에 사용한 값이다. 실험마다 자료 수나 관측 범위가 다른 부분은 구분한다.','',
      '통계69는 전체흐름 원시37열(방향별 바이트·패킷 수, 크기 히스토그램, 지속시간, 시간간격 히스토그램)을 로그·비율 등으로 변환한69차원이다. 시간 제외에서는 그중 시간에 관련된33차원을0으로 두어 실질36차원만 사용한다. 예전에 첫30패킷만으로 계산했던 통계20/37과는 다르다. train30k/100k는 서비스당 최대 행 수이며 각각 실제 총1,307,507/3,388,608행이다.']
    runs={p.parent.name:json.loads(p.read_text())['selected'] for p in (H/'runs').glob('*/complete.json')}
    def score(n):return f'{runs[n]["macro_f1"]*100:.4f}' if n in runs else '미실행'
    candidates=[('통계69 + 기존 CNN','stats_{arm}_d7_r400','기존 train30k, 400회·깊이7'),('위치별 첫30 특징 + CNN','packet_{arm}_d7_r400','같은 행·트리 조건, 전체흐름 없음'),('첫30+통계 결합 특징','hybrid_{arm}_d7_r400','같은 행·트리 조건, 특징 확장'),('비율 특징 추가','ratios_{arm}_d7_r400','같은 행·트리 조건, 비율 확장'),('패킷값 수치형 CatBoost','cat_numeric_{arm}_d8_r600','같은 train30k, 600회·깊이8'),('동일 패킷값 범주형 CatBoost','cat_categorical_{arm}_d8_r600','위 수치형과 같은 행·조건'),('클래스별 중심1개','prototype1_{arm}','같은 추가8,000회, 중심 수 대조'),('클래스별 중심4개','prototype4_{arm}','같은 추가8,000회, 중심 수 대조'),('통계69의 학습 행 증가','stats_{arm}_d7_r400_cap100000','train30k→train100k, 같은400회·깊이7'),('기존 자료 CNN 추가 학습','expanded_control_{arm}','동일 초기 모델, 16,000회·batch128'),('확장 자료 CNN 추가 학습','expanded_data_{arm}','바로 위와 동일 조건·클래스 추출 순서'),('확장 자료 통계69','stats_{arm}_d7_r400_augmented','M100k 트리와 같은400회·깊이7')]
    table(lines,['실험','시간 제외 F1','시간 포함 F1','대조 조건'],[[label,score(pattern.format(arm='no_ipt')),score(pattern.format(arm='with_ipt')),note] for label,pattern,note in candidates])
    if 'expanded_uniform_with_ipt' in runs:
        table(lines,['확장 자료 CNN의 추출 방식','시간 제외 F1','시간 포함 F1'],[['빈도 제곱근 비율',score('expanded_data_no_ipt'),score('expanded_data_with_ipt')],['서비스별 균등 추출',score('expanded_uniform_no_ipt'),score('expanded_uniform_with_ipt')]])
        uniform=coverage['expanded_uniform_with_ipt']
        lines += ['',f'균등 추출 조건은 확장 자료 CNN과 학습 풀·초기 가중치·총16,000회·배치128·학습률·시드를 맞추고 서비스별 추출 확률만 바꿨다. 실제 본 고유 행은 **{uniform["unique_rows_seen"]:,}개**, 그중 새 원본 행은 **{uniform["unique_added_source_rows_seen"]:,}개**다. 이는 데이터 보유량 증가나 모델 구조 변경과 구분되는 학습 표본 배분 효과다. 중간 검증 점수와 관계없이 최종16,000회 체크포인트를 사용했다.']
        table(lines,['취약 서비스','빈도 제곱근 조건의 고유 행','균등 조건의 고유 행'],[[classes[c],cn['unique_seen_per_class'][c],uniform['unique_seen_per_class'][c]] for c in weak])
    table(lines,['추가 관측 정보 실험','시간 제외 F1','시간 포함 F1','대조 조건'],[['통계69+표시 QUIC 헤더12',score('visible_no_ipt_d7_r400_augmented'),score('visible_with_ipt_d7_r400_augmented'),'확장 자료 통계69와 동일 행·400회·깊이7']])
    table(lines,['결합 구조 실험','시간 제외 F1','시간 포함 F1'],[['CNN 내부 표현+전체흐름 통계 공동 학습',score('context_stats_no_ipt'),score('context_stats_with_ipt')],['위 공동 학습+표시 QUIC 헤더',score('context_visible_no_ipt'),score('context_visible_with_ipt')]])
    table(lines,['첫30 패킷 유형 추가 실험','시간 제외 F1','시간 포함 F1'],[['첫30 CNN+첫30 QUIC 유형 순서',score('context_events_first30_no_ipt'),score('context_events_first30_with_ipt')],['전체흐름 공동 학습+첫30 QUIC 유형 순서',score('context_events_full_no_ipt'),score('context_events_full_with_ipt')]])
    context_blends=[]
    for cnn,scope in [('context_events_first30','stats'),('context_events_first30','visible'),('context_stats','stats'),('context_visible','visible'),('context_events_full','visible')]:
        for arm in ['no_ipt','with_ipt']:
            name=f'combo_{cnn}_{scope}_{arm}_d7_r400_augmented'
            if name in runs:
                rr=read('runs/'+name+'/screen.json')['candidates']
                context_blends.append([cnn,scope,arm,*[f'{100*next(v["macro_f1"] for v in rr if v["tree_weight"]==w):.4f}' for w in [.25,.5]]])
    table(lines,['공동 학습 CNN','통계 트리 입력','시간 조건','트리25% F1','트리50% F1'],context_blends)
    joint_controls=[]
    for scope in ['stats','visible']:
        for arm in ['no_ipt','with_ipt']:
            aa=read(f'runs/combo_expanded_data_{scope}_{arm}_d7_r400_augmented/screen.json')['candidates'];bb=read(f'runs/combo_context_{scope}_{scope}_{arm}_d7_r400_augmented/screen.json')['candidates']
            a=next(v for v in aa if v['tree_weight']==.25);b=next(v for v in bb if v['tree_weight']==.25)
            joint_controls.append([scope,arm,f'{100*a["macro_f1"]:.4f}',f'{100*b["macro_f1"]:.4f}',f'{100*(b["macro_f1"]-a["macro_f1"]):+.4f}'])
    table(lines,['동일한 관측 정보','시간 조건','별도 학습 CNN+트리','공동 학습 CNN+같은 트리','차이(%p)'],joint_controls)
    lines += ['','이 네 쌍은 확장 학습 풀·초기 CNN·16,000회·배치 순서·같은 깊이7 트리·트리 비중25%를 맞췄다. 최종적으로 관측하는 정보의 합집합도 같다. 차이는 통계(또는 헤더 포함 통계)를 CNN의 잔차 헤드에도 넣어 공동 학습하는가다. 신경망의 매개변수와 추가 연산은 늘어난다.']
    lines += ['','이 결합 표는 저장된 모델의 출력을 결합한 것으로 CNN이나 트리를 다시 학습하지 않았다. `context_stats+stats`, `context_visible+visible`, `context_events_full+visible`는 해당 공동 학습 모델과 관측 정보의 합집합이 같다. 반면 첫30 유형 모델에 전체흐름 트리를 결합한 후보는 전체흐름 트랙에만 포함했다. 결합 비중과 보정값 선택의 효과를 새로운 패킷 표현 학습의 효과와 구분해야 한다.']
    if (H/'depth_decisions.json').exists():
        depth_rows=[]
        for decision in read('depth_decisions.json'):
            arm=decision['arm'];cnn=decision['cnn'];name=f'{decision["scope"]}_{arm}_d9_r400_augmented'
            if cnn not in ['mlp','position']:name='combo_'+cnn+'_'+name
            old=read('runs/'+decision['depth7_control']+'/screen.json')['candidates'];new=read('runs/'+name+'/screen.json')['candidates']
            for weight in [.25,.5]:
                a=next(v['macro_f1'] for v in old if v['cnn']==cnn and v['tree_weight']==weight);b=next(v['macro_f1'] for v in new if v['cnn']==cnn and v['tree_weight']==weight)
                depth_rows.append([arm,decision['scope'],cnn,weight,f'{100*a:.4f}',f'{100*b:.4f}',f'{100*(b-a):+.4f}'])
        table(lines,['시간 조건','트리 입력','고정 CNN','트리 비중','깊이7 F1','깊이9 F1','차이(%p)'],depth_rows)
        lines += ['','깊이 대조군은 같은 확장 학습 행·샘플 가중치·시드·400회·학습률·히스토그램 설정을 유지하고 최대 깊이7→9만 바꿨다. 입력 종류와 결합할 CNN은 앞선 개발 검증에서 가장 높았던 확장 자료 후보로 정했으며, 위 표에서는 CNN과 결합 비중도 고정했다. 자료 수나 업데이트 수의 효과는 아니지만 더 깊은 트리는 연산량과 모델 크기가 증가한다.']
    lines += ['','QUIC_PACKETS는 첫30 데이터그램의 Initial·0-RTT·Handshake·Retry·버전협상·QUIC 비트를 기록한 배열이다. 이를 위치별6비트180개와 유형별 빈도6개·첫 등장 위치6개로 변환한192차원을 추가했다. 첫30 모델은 전체흐름 통계나 전체흐름의4개 헤더 요약값을 쓰지 않는다. 전체흐름 모델은 기존81차원에192차원을 더한273차원을 사용한다. 원래 크기·방향·시간간격만 보던 조건에서 **관측 가능한 정보가 늘어난 실험**으로 해석해야 한다. 패킷 유형은 헤더에서 읽을 수 있으며 SNI·TLS 내용·CID 값은 사용하지 않았다. [공식 필드](https://cesnet.github.io/cesnet-datazoo/features/) · [추출기 비트 정의](https://github.com/CESNET/ipfixprobe/blob/master/src/plugins/process/quic/src/quic_parser.hpp)','',
      '유형 배열과 PPI의 유효 길이가 일부 행에서 달랐다. 따라서 유형의 i번째 항목과 크기·방향의 i번째 패킷이 항상 일대일 대응한다고 가정하지 않고, 유형의 순서를 별도 특징 분기로 처리했다. 각 코호트의 길이 불일치 수와 원본 행 대조 결과는 [events_ready.json](events_ready.json)에 있다.','',
      'QUIC_MULTIPLEXED는 모델에서 제외했다. 공개 추출기 코드가 이 값을 판단할 때 SNI 비교를 사용하므로, 이를 단순한 복호화 없는 헤더 특징이라고 취급하지 않았다. 데이터셋의 추출기 특성이 영향을 줄 수 있어, 실제 패킷 수집기로 이 유형 배열을 재현하는 검증은 별도로 필요하다. [해당 코드](https://github.com/CESNET/ipfixprobe/blob/master/src/plugins/process/quic/src/quic.cpp)']
    lines += ['','공동 학습은 CNN의 위치별 표현1792차원과 통계69(또는 헤더 포함81)차원을 각각128차원으로 투영하고, 두 표현을256차원 잔차 분류 헤드에 넣는 방식이다. 마지막 층을0으로 시작해 초기 예측은 기존 CNN과 정확히 같으며, 이후 전체 흐름에 따라 같은 패킷 패턴을 다르게 해석하도록 학습한다. 새 사전학습 모델이나 논문 알고리즘의 재현을 주장하지 않는다.','',
      '공동 학습8개(통계·헤더·첫30 유형·전체흐름 유형 × 시간 포함/제외)는 확장 자료 CNN과 학습 행·배치 순서·초기 CNN·16,000회·batch128·CNN 학습률을 맞췄다. 통계 전용과 헤더 포함끼리는 관측 정보 추가 효과를 비교할 수 있지만 입력 차원에 따라 매개변수 수도 일부 변한다. 첫30 CNN과 비교하면 입력 정보와 구조가 함께 바뀐다. 기존 CNN+통계 트리 결합과는 관측 정보를 맞출 수 있지만 학습기와 연산량까지 같지는 않다. 추가 헤드 학습률은5e-4, CNN은5e-5이며 최종 업데이트의 체크포인트를 고정해 평가했다.']
    lines += ['','추가 헤더 조건은 클라이언트/서버 QUIC 버전, 토큰 **길이**, 0-RTT **패킷 수**만 사용한다. 버전을0/1/v2/기타 원핫으로, 나머지는 로그값·존재 여부로 변환해12차원을 추가한다. 토큰 값·CID·SNI·TLS 확장은 사용하지 않는다. 같은 메타데이터만으로 모델 구조를 개선한 것이 아니라 **관측 정보를 추가한 효과**다. 0-RTT 수는 패킷간 시간간격이 아니므로 시간 제외 트랙에서도 사용할 수 있다. [공식 필드](https://cesnet.github.io/cesnet-datazoo/features/) · [RFC9000](https://www.rfc-editor.org/rfc/rfc9000.html#section-17.2)']
    lines += ['','취약8 각각을 나머지52개와 구분하는 전용 이진 분류기도 학습했지만, 전체53 검증에서는 그 보정 출력을 사용하지 않는 비중0이 선택됐다. 서비스 전용 모듈을 추가했다고 자동으로 개선되는 것은 아니었다.','',
      '다중 중심은 SoftTriple의 아이디어를 참고한 변형이며 논문 전체의 재현이나 원천 알고리즘 발명을 주장하지 않는다. 패킷 크기 범주화는 CatBoost 수치형 대조군과 비교할 때의 효과만 표현 효과로 해석한다. XGBoost와 비교하면 학습기·연산량 차이도 함께 있다.','',
      '이번 CNN 자료량 대조군은 모두 같은 기존 모델에서 시작하고16,000회를 추가 학습했다. 기존48,000회 모델과 바로 비교해 오른 부분을 전부 “자료 증가 효과”라고 부를 수 없다. 아래 차이는 같은 추가 학습 조건끼리의 비교다.']
    effects=[]
    def fixed_score(name):
        rows=read('runs/'+name+'/screen.json')['candidates']
        return next(v['macro_f1'] for v in rows if v['cnn']=='position' and v['tree_weight']==.25)
    for arm in ['no_ipt','with_ipt']:
        for title,old,new in [('CNN 자료 증가',f'expanded_control_{arm}',f'expanded_data_{arm}'),('통계 트리30k→100k',f'stats_{arm}_d7_r400',f'stats_{arm}_d7_r400_cap100000'),('통계 트리 M→ORIG 추가',f'stats_{arm}_d7_r400_cap100000',f'stats_{arm}_d7_r400_augmented'),('CatBoost 수치→범주',f'cat_numeric_{arm}_d8_r600',f'cat_categorical_{arm}_d8_r600'),('관측 가능한 QUIC 정보 추가',f'stats_{arm}_d7_r400_augmented',f'visible_{arm}_d7_r400_augmented')]:
            a,b=(runs[old]['macro_f1'],runs[new]['macro_f1']) if title=='CNN 자료 증가' else (fixed_score(old),fixed_score(new))
            effects.append([title,arm,f'{100*a:.4f}',f'{100*b:.4f}',f'{100*(b-a):+.4f}%p'])
    table(lines,['비교','시간 조건','이전','이후','차이'],effects)
    factorial=[]
    for arm in ['no_ipt','with_ipt']:
        for cnn in ['expanded_control','expanded_data']:
            for tree_pool in ['cap100000','augmented']:
                name=f'combo_{cnn}_stats_{arm}_d7_r400_{tree_pool}';rr=read('runs/'+name+'/screen.json')['candidates']
                factorial.append([arm,'기존 M' if cnn=='expanded_control' else '확장 ORIG','기존 M100k' if tree_pool=='cap100000' else '확장 ORIG',*[f'{100*next(v["macro_f1"] for v in rr if v["tree_weight"]==w):.4f}' for w in [.25,.5]]])
    table(lines,['시간 조건','CNN 학습 자료','트리 학습 자료','트리25% 결합 F1','트리50% 결합 F1'],factorial)
    lines += ['','위 표의 CNN은 모두 같은 초기 모델에서16,000회를 추가 학습했다. 행을 바꿔 비교할 때 CNN 자료·트리 자료·결합 비중 중 하나를 고정하면 나머지 요인의 영향을 볼 수 있다. CNN 단독에서 효과가 작더라도 통계 모델과 결합한 결과는 달라질 수 있다. 최고 점수끼리만 비교하면 이 상호작용과 결합 비중 변경이 함께 섞이므로 고정 비중도 제공했다.']
    lines += ['','효과 분리 표의 트리/CatBoost 비교는 **같은 기존 positionCNN + 트리25%**로 고정했다. 위 실험 개요 표의 “검증에서 고른 최고 결합”과 구분된다. 두 모델 모두 같은 절차로 보정값을 다시 학습했다. CNN 자료 대조군은 모델 구조·초기 가중치·학습횟수·클래스 추출 순서가 같지만, 자료 풀이 달라 실제 뽑힌 행은 다르다. 트리는400회를 유지해도 매회 처리하는 행이 늘어 연산량도 증가한다. CNN처럼 총 배치 표본 수까지 동일한 비교는 아니다.','',
      '## 4. 고정한 후보의 최종 성능','',
      '전체 보정자료에서 클래스·길이별 보정값을 학습하고 전체 개발 검증으로 선택했다. 취약8에 대해서만 CNN/트리 결합 비중을 보정자료에서 정하는 후보도 비교했다. 이는 **보정/결합 매개변수의 효과**이며 CNN 구조 변경 효과가 아니다. 모든 예측은53출력을 계산하며 정답에 따라 분기하지 않는다.','',
      '트랙별로 개발 검증에서 새 후보가 이전 모델보다 낮으면 이전 모델을 배포 기본값으로 유지했다. 아래는 새 후보 자체와 이전 모델의 고정 비교이며, 시험 점수를 보고 모델을 바꾸지 않았다. 이전 최종 모델과 새 후보의 전체 차이는 자료·학습·보정·결합 변경의 합계다. 그 차이 전체를 순수한 구조 개선으로 해석하지 않는다.']
    for cohort,label in [('natural_confirmation','추가 원본 확인셋'),('confirmation','M의 새 패턴 확인셋'),('reference','기존 참고 시험 — 탐색적')]:
        if not any(v['cohort']==cohort for v in overall):continue
        lines += ['',f'### {label}']
        rr=[]
        for track in frozen['models']:
            a=result(cohort,track,'legacy');b=result(cohort,track,'new');interval=next(v for v in ci if v['cohort']==cohort and v['track']==track and v['group']=='all53')
            rec=frozen['models'][track];name=track+(' +QUIC헤더' if rec['scope'] in ['visible','events_full'] else '')+(' +패킷유형' if rec['cnn'].startswith('context_events_') else '')
            rr.append([name,f'{float(a["macro_f1_pct"]):.4f}',f'{float(b["macro_f1_pct"]):.4f}',f'{interval["delta_pp"]:+.4f}',f'[{interval["low95_pp"]:+.3f}, {interval["high95_pp"]:+.3f}]',frozen['deployment'][track]['source']])
        table(lines,['트랙','이전 F1','새 후보 F1','차이(%p)','차이의95% 구간','검증에서 고른 배포본'],rr)
    architecture=[]
    for track,rec in frozen['models'].items():
        tree='없음'
        if rec['tree_weight']:
            protocol=read('runs/'+rec['run']+'/protocol.json')
            depth=protocol.get('depth',protocol.get('params',{}).get('depth',''))
            rounds=protocol.get('rounds',protocol.get('params',{}).get('iterations',''))
            tree=f'{rec["scope"]} / 깊이{depth}, {rounds}회'
        weight='취약8 클래스별 비중' if 'class_weights' in rec else str(rec['tree_weight'])
        architecture.append([track,rec['cnn'],tree,weight,f'{rec["full_selection_macro_f1"]*100:.4f}'])
    table(lines,['새 후보 트랙','CNN 체크포인트 종류','통계 모델','트리 결합 비중','전체 개발 검증 F1'],architecture)
    bias_rows=[]
    for track in frozen['models']:
        v=result('natural_confirmation',track,'new')
        bias_rows.append([track,f'{float(v["raw_macro_f1_pct"]):.4f}',f'{float(v["macro_f1_pct"]):.4f}'])
    table(lines,['새 후보 / 추가 원본 확인셋','클래스·길이 편향값 적용 전 F1','적용 후 F1'],bias_rows)
    lines += ['','위 “적용 전”에도 학습된 CNN·트리와 선택된 결합 비중은 포함된다. 출력의 클래스·길이별 편향값을 더하는 마지막 단계만 뺀 비교다. 따라서 보정으로 좋아진 부분을 데이터 증가나 CNN 구조 개선의 효과로 설명하지 않는다. 보정값은 확인셋이 아닌 별도 보정자료로 학습했다.']
    lines += ['','시간 포함/제외의 최종 후보는 각 트랙에서 따로 선택했으므로 추가 헤더 입력이나 구조가 서로 다를 수 있다. 두 최종 점수의 차이를 전부 시간간격의 효과라고 해석하지 않는다. 시간 정보 자체의 효과는 위 개발 실험 표에서 입력 종류·구조·학습 조건이 같은 포함/제외 쌍을 비교해야 한다.']
    lines += ['','기본 CNN은 공개30pktTCNET 계열을 출발점으로 미세조정한 모델이며, 위치별 요약을 보존하는 기존 position 헤드를 이어 사용했다. `expanded_control`은 기존 자료 추가 학습, `expanded_data`는 확장 자료·빈도 제곱근 추출, `expanded_uniform`은 같은 확장 자료·서비스별 균등 추출이다. `context_`는 패킷 표현과 추가 메타데이터를 공동 학습한 잔차 헤드다. 최종 모델 전체를 처음부터 새로 사전학습한 모델이라고 부르지 않는다. 모든 후보는 보정자료로 학습한 클래스·길이별 출력 보정값을 사용한다.']
    lines += ['','95% 구간은 수집일을 함께 재표집한 paired bootstrap1,000회다. 같은 고정 모델을 비교하며 학습 시드에 따른 불확실성은 포함하지 않는다. 하루 안의 상관은 보존하지만 주·장기 상관까지 완전히 보장하지 않는다.','',
      '## 5. 취약8과 Google 세부 분류는 어떻게 바뀌었나','',
      '같은 전체흐름·시간 포함 후보의 추가 원본 확인셋 결과다. 전체53 경쟁을 그대로 유지한 서비스별 점수이며, Google만 남긴 쉬운 시험으로 바꾼 결과가 아니다.']
    wr=[next(v for v in services if v['cohort']=='natural_confirmation' and v['track']=='whole_flow_with_ipt' and v['service']==classes[c]) for c in weak]
    table(lines,['서비스','실제 사례','이전 F1','새 F1','차이(%p)','차이의95% 구간','새 정밀도','새 재현율'],[[v['service'],v['support'],f'{float(v["legacy_f1_pct"]):.2f}',f'{float(v["new_f1_pct"]):.2f}',f'{float(v["delta_pp"]):+.2f}',f'[{float(v["delta_low95_pp"]):+.2f}, {float(v["delta_high95_pp"]):+.2f}]',f'{float(v["new_precision_pct"]):.2f}',f'{float(v["new_recall_pct"]):.2f}'] for v in wr])
    lines += ['','서비스별 구간은 동일한 수집일 재표집으로 계산한 개별95% 구간이다. 여러 서비스를 동시에 비교하는 다중비교 보정이나 학습 시드 변동을 포함하지 않는다. 작은 표본에서의 소폭 상승을 확정적인 개선으로 해석하지 않는다.']
    all_primary=[v for v in services if v['cohort']=='natural_confirmation' and v['track']=='whole_flow_with_ipt']
    regressions=sorted([v for v in all_primary if float(v['delta_pp'])<0],key=lambda v:float(v['delta_pp']))
    lines += ['',f'취약8의 점 추정치는 모두 올랐지만 전체53 중 **{len(regressions)}종은 낮아졌다.** 아래는 같은 신규 원본에서의 하락 사례다. 전체 평균 상승을 모든 서비스의 개선으로 표현하지 않는다.']
    table(lines,['하락 서비스','이전 F1','새 F1','차이(%p)','차이의95% 구간'],[[v['service'],f'{float(v["legacy_f1_pct"]):.2f}',f'{float(v["new_f1_pct"]):.2f}',f'{float(v["delta_pp"]):+.2f}',f'[{float(v["delta_low95_pp"]):+.2f}, {float(v["delta_high95_pp"]):+.2f}]'] for v in regressions])
    confusions=list(csv.DictReader((H/'weak8_after_confusions.csv').open()))
    def confusion_text(service,version,direction):
        rr=[v for v in confusions if v['cohort']=='natural_confirmation' and v['service']==service and v['version']==version and v['direction']==direction]
        return ', '.join(f'{v["other"]} {v["count"]}건' for v in rr[:3]) or '없음'
    table(lines,['서비스','이전 모델의 주요 누락 대상','새 후보의 주요 누락 대상','새 후보로 잘못 유입된 오탐'],[[classes[c],confusion_text(classes[c],'legacy','FN'),confusion_text(classes[c],'new','FN'),confusion_text(classes[c],'new','FP')] for c in weak])
    lines += ['','위 혼동 표는 양쪽 모델에 **동일한 추가 원본 확인셋**을 사용했다. 앞의 기존 참고 시험 진단과는 사례 수가 다르므로 두 표의 건수를 직접 빼서 개선량으로 해석하면 안 된다.']
    a=result('natural_confirmation','whole_flow_with_ipt','legacy');b=result('natural_confirmation','whole_flow_with_ipt','new')
    other45=(53*float(b['macro_f1_pct'])-8*float(b['weak8_f1_pct']))/45
    required8=(53*90-45*other45)/8
    if float(b['macro_f1_pct'])<90:
        lines += ['',f'이 새 후보의 나머지45종 평균 F1은 **{other45:.2f}%**다. 그45종이 그대로 유지된다는 산술 조건에서 전체90%에 도달하려면 취약8 평균이 **{required8:.2f}%**가 되어야 한다. 현재 취약8 평균은 **{float(b["weak8_f1_pct"]):.2f}%**다. 필요한 개선 규모를 보여주는 계산이며, 특정 방법으로 이 값까지 올릴 수 있다는 보장은 아니다.']
    lines += ['',f'전체53 분류 안에서 Google 계열25종의 F1 평균은 **{float(a["google25_f1_in53_pct"]):.2f}%→{float(b["google25_f1_in53_pct"]):.2f}%**, 취약8 평균은 **{float(a["weak8_f1_pct"]):.2f}%→{float(b["weak8_f1_pct"]):.2f}%**다. Google 전용 모델을 이번에 새로 학습했다는 뜻은 아니다.','',
      '모든53개 서비스의 정밀도·재현율·F1은 [service_results.csv](service_results.csv), 최종 후보의 취약8 혼동 상대는 [weak8_after_confusions.csv](weak8_after_confusions.csv)에 있다.','',
      '## 6. 월별 결과와 사용할 모델','',
      '학습에는 모든 월을 혼합했다. 아래는 추가 원본 확인셋에서 검증으로 미리 선택한 주 모델의 월별 결과다. 월별 결과를 보고 월마다 다른 모델을 골라 쓰지 않는다.']
    mm=sorted([v for v in months if v['cohort']=='natural_confirmation' and v['track']==primary and v['version']==selected],key=lambda r:r['month'])
    table(lines,['월','사례 수','존재 클래스','고정53 Macro-F1'],[[v['month'],v['rows'],v['supported_classes'],f'{float(v["fixed53_macro_f1_pct"]):.2f}%'] for v in mm])
    lines += ['','전 트랙·전 코호트의 월별 점수는 [month_results.csv](month_results.csv)에 있다. 실제 등장 클래스가53개보다 적은 월은 고정53 점수와 등장 클래스 평균을 함께 제공한다.','',
      f'기본 주 모델은 `{primary}` / `{selected}`다. 첫30패킷 조기 분류와 전체흐름 분류는 관측 비용이 다르므로 별도 트랙으로 유지한다. 시간 제외 트랙은 시간값 변경에 불변인지 추론으로 확인하고, 시간 포함 트랙의 성능을 다른 위치까지 강건하다고 해석하지 않는다.','',
      '## 7. 산출물과 연구 해석','',
      '- [model_bundle.zip](model_bundle.zip): 검증에서 고른 기본 모델과 새/이전 후보를 모두 추론할 수 있는 묶음.','- [model_bundle/README_KO.md](model_bundle/README_KO.md): 입력 형식과 실행 방법.','- [overall_results.csv](overall_results.csv): 전체53·취약8·Google25 성능.','- [PROTOCOL.md](PROTOCOL.md): 실제 비교 조건과 확인셋 사용 규칙.','- [frozen.json](frozen.json): 확인셋 평가 전 모델 선택과 해시.','',
      '논문의 주장은 암호화된 QUIC 메타데이터만을 이용한53종 분류와, 자료량·표현·샘플링·보정 효과의 분리다. 증류를 중심 결론으로 삼지 않는다. 이 실험은 단일 학습 시드와 같은 수집 환경의 자료를 사용했으며, 최종 주장의 재현성에는 여러 시드와 외부 위치의 라벨 정합 검증이 추가로 필요하다.']
    lines += ['','주 평가와 M 새 패턴 평가의 새/기존4트랙은 모두 완료해 예측값과 지표를 회수했다. 이후 기존 참고 시험을 다시 계산하던 중 Colab 세션이 사라졌으며 종료 원인은 확인하지 못했다. 해당 참고 시험의 미회수 결과는 보고하지 않는다. 선택된 CNN·트리·보정값은 앞서 회수한 단계별 백업에서 복구했으며, 평가 전 frozen.json의 SHA256과 전부 일치한다. 모델을 다시 학습하거나 시험 점수로 조정하지 않았다. [복구 기록](recovery_manifest.json)']
    if (H/'bundle_verification.json').exists():
        checks=read('bundle_verification.json')['rows']
        table(lines,['추론 확인','버전','표본','Colab GPU 대비 CPU 불일치','단건 CPU 중앙값(ms)'],[[v['track'],v['version'],v['rows'],v['mismatches'],f'{v["single_flow_cpu_median_ms"]:.3f}'] for v in checks])
        lines += ['','새 기본 모델4개는4096행씩 Colab 예측과 전부 일치했다. 시간 제외 모델은1024행의 시간 채널·전체흐름 시간 통계를 바꿔도 예측이 그대로였다. 비교용 이전 전체흐름·시간 포함 모델에는1건 불일치가 있었고, 이전 배포 폴더를 그대로 실행해도 같은 CPU 결과가 재현됐다. CPU 상위2개 점수 차이는 약0.00420였지만 GPU 원점수는 회수하지 못해 원인을 확정하지 않았다. 따라서 새/이전8개 전체의 완전 일치 검사는 실패했으며, 새 기본 모델4개의 표본 일치 결과와 구분한다. 시험 성능은 모두 저장된 Colab 예측에서 계산했고, CPU 출력으로 바꾸지 않았다. 위 속도는 해당 로컬 CPU의 짧은 반복 측정이며 패킷 관측 시간·전처리 수집 비용을 포함하지 않는다. [실행 결과](bundle_verification.json) · [이전 원본 배포본 대조](legacy_parity_original.json)']
    lines += ['','## 8. 최근 연구에서 참고한 점과 이번 적용 범위','',
      '[Curv-Tail, 2026-09 사전공개](https://arxiv.org/html/2609.32242v1)는 이산 패킷 길이, 길이 정보 보존 보조 손실, 프로토타입을 결합한다. 다만 원 모델은 최대64패킷과 방향별 바이트 입력을 사용하므로 우리 첫30 메타데이터 조건의 직접 비교 대상은 아니다. 우리 기반 CNN에는 이미 패킷 크기 임베딩이 있고, 이번 범주형 트리와 다중 중심 실험은 해당 논문의 재현 실험이 아니다.','',
      '[NetLexicon, 2026-09 사전공개](https://arxiv.org/html/2609.37672v1)는 통신의 상태 전이 예측과 창 단위 통계 정렬을 사전학습 목표로 삼는다. 앞으로 단순 분류 헤드 변경의 효과가 작을 때 검토할 표현 학습 방향이다. 원문의 TCP 관련 입력은 현재 QUIC PPI에서 제공되지 않으므로 그대로 재현했다고 주장할 수 없다. 이 논문 방식의 사전학습은 이번 실행에서 새로 수행하지 않았다.','',
      '[The Split Protocol Decides the Result, 2026-11 사전공개](https://arxiv.org/abs/2611.06290)는 자료 수집 방식에 따라 중요한 분할 축이 다를 수 있음을 보고한다. 우리 입력 패턴 그룹 분할·수집일 부트스트랩도 서버/네트워크가 분리된 외부 검증을 대체하지 않는다. 다른 논문의90% 이상 수치를 우리53종 문제에서의 달성 증거로 사용하지 않았다.']
    (H/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n')
    with (H/'training_counts.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['service','M_training_pool','expanded_training_pool','pool_added','M_additional16k_unique_seen','expanded_additional16k_unique_seen','new_source_unique_seen'])
        for c,name in enumerate(classes):w.writerow([name,aug['old_support'][c],aug['support'][c],aug['support'][c]-aug['old_support'][c],co['unique_seen_per_class'][c],cn['unique_seen_per_class'][c],cn['unique_added_per_class'][c]])
    print('RESULTS_KO.md written; target90=',target,flush=True)
if __name__=='__main__':main()

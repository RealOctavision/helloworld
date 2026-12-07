from pathlib import Path
import csv,json,re,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
REPORT=ROOT/'reports/2026-11-02_student_followup/google_packet_analysis.md'
OLD=ROOT/'experiments/2026-11-01_flow_diagnosis'
def read(n):return list(csv.DictReader((HERE/n).open(encoding='utf-8-sig')))
def pct(v):return f'{100*float(v):.1f}%'
def num(v):return f'{float(v):,.1f}'.rstrip('0').rstrip('.')
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |'for r in rows])
def rel(n):return '../../experiments/2026-11-02_student_followup/google_analysis/'+n
def main():
 s=read('service_summary.csv');sp=read('service_prefix.csv');pref=read('prefix_summary.csv');conf=read('top_confusions.csv');cond=read('conditional_late_packet.csv');align=read('aligned_motif.csv');alias=read('exact_input_alias_summary.csv');concentration=read('prediction_concentration.csv');cases=json.loads((HERE/'actual_examples.json').read_text());man=json.loads((HERE/'manifest.json').read_text())
 lookup={(r['service'],r['month']):r for r in s};prefix={(r['month'],r['representation'],int(r['packets'])):r for r in pref}
 oldtext=(ROOT/'reports/2026-11-01_flow_diagnosis/ppi_patterns.md').read_text()
 old={h:b.split('| 월')[0].strip() for h,b in re.findall(r'\n## (google-[^\n]+|firebase-crashlytics|youtube)\n(.*?)(?=\n## |\Z)',oldtext,re.S)}
 notes={
 'google-www':'학생은 같은 1월부터 낮다. 4월에는 교사가 맞히고 기존 학생이 틀리는 부분도 크지만 둘 다 틀리는 부분이 더 크다. 평균 크기 하나보다 공통 짧은 패턴 뒤의 상대 위치와 다양한 세부 유형을 함께 다뤄야 한다. 전체 통계 추가도 완전한 해결은 아니다.',
 'google-play':'1월과 4월의 정방향 큰 패킷 묶음 빈도가 달라졌다. 크기 임베딩을 넣었다고 모든 서비스가 개선되는 것은 아니며, 이 클래스에서는 기존 학생보다 재현율이 낮아지는 조건도 있다. 큰 전송 유형과 작은 교환 유형의 분포를 함께 보아야 한다.',
 'google-services':'공통 초기값을 공유하면서 한 라벨 내부의 패턴 폭이 넓다. 4월에도 교사와 학생이 함께 틀리는 비율이 절반 수준이다. 포괄적 서비스 라벨의 내부 유형 구성을 먼저 점검해야 하며, 단순 학생 확대가 의미적 라벨 겹침까지 해결한다고 볼 수 없다.',
 'google-gstatic':'짧은 흐름과 긴 흐름의 성능이 다르고 Autofill형 앞부분이 다른 서비스와 겹친다. 임베딩과 전체 통계 모두 개선되지만 교사와 차이가 남는다. 유효 길이 마스크와 초반 뒤 교환을 함께 보존할 근거가 있다.',
 'google-usercontent':'긴 역방향 묶음을 갖는 경우가 많고 Calendar·reCAPTCHA와 공통 형태가 있다. 전체 통계 개선은 있지만 임베딩만으로는 기존 학생보다 낮아지는 부분도 있다. 같은 400B 근처 값만 보는 식으로 특징을 단순화하면 손해일 수 있다.',
 'google-authentication':'공통 패턴 다음 약320B라는 상대 위치 단서는 월이 달라도 유지되는 편이다. 그런데 그 위치는 앞당겨졌다. 절대 패킷 번호를 고정하는 규칙보다 짧은 순서와 뒤의 값을 함께 읽는 표현이 적절한 검증 후보다.',
 'google-fonts':'짧은 흐름이 많다는 특징은 다른 Google 서비스와 공유된다. 월이 바뀌면서 유효 길이 중앙값도 커졌다. 교사만 성공하는 비율이 높으므로 첫30 안에 학생이 덜 활용하는 정보가 있지만, 단일 평균이나 길이 규칙만으로 구분된다고 말할 수 없다.',
 'google-drive':'Docs와 공통 입력 유형이 겹치고 세부 유형의 표본이 적다. 1월의 공유prefix 조건에서 뒤쪽25번째 차이가 보여도 4월 같은 조건은 한쪽5개·다른쪽9개 수준이라 일반화 증거가 약하다. 크기 임베딩 단독이 안정적으로 해결하지 못했다.',
 'google-docs':'Drive와 초기형태가 비슷하며 장시간·전체전송량 정보가 첫30 밖에 많이 남아 있다. 전체 통계 학생은 4월 이 클래스에서 교사 재현율보다 높지만 전체20분류 평균 우위나 통계적 유의성을 뜻하지는 않는다. 관측 범위 증가의 이득으로 분리해서 해석해야 한다.',
 'google-photos':'첫크기 분포 변화와 미관측 뒤쪽 정보가 모두 있다. 4월에는 전체 통계의 개선 폭이 크다. 다만 raw331개 중 중복·평가겹침을 제외한312개여서 다른 큰 서비스와 같은 확신을 줄 수 없으며, 단일 SIZE 바이트를 안정된 서비스 서명으로 삼기 어렵다.',
 'google-translate':'강하고 안정적인 단일 수치 서명을 찾지 못했다. 4월에는 교사와 학생이 동시에 틀리는 비율이 가장 높은 축이다. 학생이 작은 것뿐 아니라 첫30의 구분 정보, 서비스 라벨의 의미 범위, 표본 다양성까지 함께 점검할 대상이다.',
 'youtube':'큰 역방향 묶음, 중간 교환, API성 작은 흐름 등 여러 형태가 한 라벨에 섞여 있다. 임베딩과 전체 통계가 개선하지만 교사와 차이가 남는다. 특정187~189B 한 값을 영상 패킷으로 단정해서는 안 된다.',
 'google-hangouts':'1월과4월의 서비스 내부 도메인 구성 변화가 이전 진단에서 확인됐으며 현재4월평가는62개,5월60개다. 교사도 낮으므로 학생만의 문제로 설명할 수 없다. 작은 표본에서 한두 흐름이 바뀌는 영향과 실제 분포 변화를 분리해야 한다.',
 'google-ads':'초기값이 여러 Google 서비스와 겹치고 표본 내부 유형이 다양하다. 원래 학생이 Crashlytics 같은 클래스로 몰아보내는 흐름이 있고 임베딩은 도움이 된다. 교사도 높은 정답률을 보장하지 못하므로 광고라는 의미적 동작을 PPI만으로 단정할 수 없다.',
 'google-safebrowsing':'Autofill형 초기열은 공유하지만 교사 재현율은 상대적으로 높다. 초기열 그 자체 외의 뒷부분·시간·크기 조합이 유용할 수 있다는 근거다. 공통 앞부분을 무조건 제거하면 유효한 맥락도 사라지므로 제거 실험은 대조로 봐야 한다.',
 'google-recaptcha':'역방향 큰 전송 묶음은 Usercontent 등과 겹친다. 이 서비스에서는 교사 재현율 자체가 학생보다 낮은 달도 있다. 따라서 모든 서비스에서 교사답을 더 강하게 복사하는 것이 정답이라는 가정은 맞지 않는다. 전체 통계가 보완되는지 따로 확인할 이유가 있다.',
 'google-imasdk':'1월의1252B형이 줄고4월1200B형이 늘어난다. 정확히 같은 전체입력을 다른 서비스 라벨과 공유하는 짧은 흐름도 있다. 첫크기 의존과 짧은 정보 부족을 함께 보는 것이 필요하며, handshaking이라고 확인된 데이터는 아니다.',
 'google-calendar':'공통 패턴 뒤390B 근처의 값은 유지되지만 해당 위치가18번째에서16번째로 이동한다. 전체 통계 조건은 좋은 재현율을 보인다. 임베딩·상대적 문맥·전체흐름 정보가 각각 다른 역할을 할 수 있으며 하나의 절대 위치 규칙으로 합치면 안 된다.',
 'google-autofill':'Gstatic·Safe Browsing과 앞8패킷 형태가 겹쳐도 교사와 학생 모두 비교적 잘 맞힌다. 즉 공유prefix 자체가 무조건 실패를 뜻하지 않는다. 성능이 낮은 서비스와 대조하여 뒤쪽 표현의 차이를 볼 수 있는 비교군이다.',
 'firebase-crashlytics':'기존 학생도 높은 재현율을 보이지만4월에 다른 서비스까지 이 클래스로 많이 분류한다. 높은 재현율 하나만으로 표현이 좋다고 판단하면 안 된다. 임베딩의 이 클래스 재현율은 떨어져도 다른 클래스 오탐을 줄일 수 있으므로 precision과 전체Macro-F1을 함께 봐야 한다.'}
 lines=['# Google 내부20개 서비스: 실제 PPI를 다시 읽고 확인한 분류 실패 원인','',
 '핵심은 **“전부 똑같은 패킷이라서 구분 불가능하다”도, “시간이 지나서만 틀린다”도 아니다.** 앞부분의 수치열은 여러 서비스가 공유하지만 뒤쪽에는 차이가 남는다. 그 차이 중 일부는 월이 바뀌면 위치나 값이 달라지고, 일부는 유지된다. 같은 관측정보에서도 교사만 맞히는 흐름이 많으므로 학생의 학습·표현 한계도 함께 있다. 반대로 교사도 자주 틀리는 서비스와 짧고 완전히 같은 입력도 있어 모든 오류를 학생 크기로 설명할 수 없다.','',
 '이번 추가 분석은 **2025년1·4·5월 기존 비겹침 평가480,691플로우**를 집계했다. 이 중 서비스당 최대500개, 총27,295개를 고정 난수로 뽑아 prefix 분포를 비교했다. 180개 실제 정오답 사례와74개 조건부 사례의 수치열·원본ID를 저장했다. 180개 사례는 입력·예측을 원본과 다시 대조했다. 전체를 컴퓨터로 집계하고 선택 사례의 실제 숫자를 검토한 것이며,48만 흐름을 사람이 눈으로 하나씩 전수 열람했다는 의미는 아니다. 새 모델 학습은 이 분석에 포함하지 않았다.','',
 '**관측 한계:** 원본에 순서대로 저장된 것은 첫 최대30패킷의 IPT·DIR·SIZE다. 31번째 이후는 전체 패킷 수·바이트·시간·히스토그램으로만 관측한다. 암호화된 payload, 어떤 패킷이 실제 handshake인지, 사용자 행동이나 HTTP요청 의미를 이 숫자만으로 식별하지 않는다. 아래 `+1200`은 정방향1200B, `-1200`은 역방향1200B, IPT는ms다.','',
 '## 1. 먼저 “비슷하다”를 세 가지로 나눴다','',
 '모델과 같은 고정 변환(IPT 0~65,000ms·SIZE 1~1,500B, 패딩0)을 적용한 canonical PPI 기준이다. ① **정확PPI**: SIZE·DIR·IPT가 모두 같다. ② **정확DIR·SIZE**: 간격은 무시하고 크기·방향이 같다. ③ **거친 형태**: 방향과 크기를 ≤128B /129–999B /≥1000B 세 구간으로 묶은 순서가 같다. 셋은 서로 다른 질문이다. “큰/작은 패킷의 진행이 비슷하다”와 “모델에 들어간 모든 숫자가 동일하다”를 혼동하면 원인 분석이 달라진다.','',
 '아래 값은 같은 prefix를 다른 서비스에서도 관측한 흐름의 비율을20서비스에 같은 가중치로 평균한 것이다. 분류 정확도가 아니다. 서비스당 최대500개 표본이며 적은 서비스는 전부 포함했다.','',
 table(['관측 표현','앞 패킷 수','1월 공유율','4월 공유율','5월 공유율'],[[rep,k,*[pct(prefix[mo,key,k]['cross_service_collision_macro'])for mo in ['202501','202504','202505']]]for rep,key in [('SIZE·DIR·IPT 모두 동일','exact_PPI'),('DIR·SIZE 동일','exact_DIR_SIZE'),('방향×거친크기 형태 동일','coarse_DIR_SIZE')]for k in [4,8,16,30]]),'',
 '첫4개는 광범위하게 겹치지만16~30개까지 가면 구분되는 수치열이 많아진다. 따라서 첫값이나 공통 초반만 과하게 이용하는 모델은 불리할 수 있다. 다만 긴 수치열은 우연히 모두 고유해지기 쉬우므로 공유율이 낮다는 사실이 미관측 데이터에서 쉽게 일반화할 수 있음을 증명하지는 않는다. 표본수가 달라서 월별 공유율 변화만으로 시간 변화의 크기를 재면 안 된다.','',
 '![Google prefix 공유율](../../experiments/2026-11-02_student_followup/google_analysis/prefix_collision.png)','',
 '## 2. 전체입력이 완전히 같은데 정답이 다른 경우는 얼마나 되나?','',
 table(['월','평가행','전체입력 충돌 그룹','충돌에 속한 행','그중≤10패킷','이 표본의 균등클래스 오류 하한'],[[r['month'],f"{int(r['evaluation_rows']):,}",r['cross_label_identical30_groups'],r['cross_label_identical30_rows'],r['ambiguous_rows_le10_packets'],f"{100*float(r['empirical_unavoidable_equal_class_error_fraction']):.3f}%"]for r in alias]),'',
 '예를 들어1월에는 `+1250,-1250,-1250,-1250`, IPT `[0,1,14,0]`인4패킷 입력이 Photos2행·Hangouts4행에 함께 있었다. 같은 숫자만 받는 결정적 분류기는 이 여섯 행을 전부 맞힐 수 없다. 그러나4월에 이런 정확충돌로 강제되는 균등클래스 오분류율은약0.070%뿐이다. 이것만으로 현재의 큰 성능 부족을 설명할 수는 없다. 이것은 유한표본에서 계산한 오분류 하한이며, 정확히 같지 않아도 의미상 구별하기 어려운 흐름의 존재나 실제 모집단의 Bayes오류를 추정한 것은 아니다.','',
 '## 3. 같은 시작 이후에도 “유지되는 차이”와 “사라지는 차이”가 있다','',
 '기존4월 학생의 주요 혼동 쌍을 골라,1월에 두 서비스가 함께 가진 동일한 첫4개 DIR·SIZE 안에서5~30번째 중 차이가 가장 큰 위치를 찾았다. 그 위치·방향을 고정하여4·5월에도 계산했다. AUC0.5는 그 한 값으로 순위를 거의 구분하지 못함,1.0은 이 조건부 표본에서 완전한 순위 구분이다. **여러 위치를 살핀 사후 탐색이며 전체 다중클래스 모델 정확도가 아니다.**','']
 selected_pairs=[('firebase-crashlytics','google-ads'),('firebase-crashlytics','google-calendar'),('google-calendar','google-usercontent'),('google-calendar','google-photos'),('google-docs','google-drive')]
 rr=[r for r in cond if(r['service_a'],r['service_b'])in selected_pairs]
 lines.extend([table(['서비스 쌍','월','패킷 번호','표본수 A/B','signedSIZE 중앙값 A/B','고정방향 AUC'],[[r['service_a']+' / '+r['service_b'],r['month'],r['packet'],r['n_a']+'/'+r['n_b'],num(r['median_a'])+' / '+num(r['median_b']),f"{float(r['oriented_auc']):.3f}"]for r in rr]),'',
 'Crashlytics↔Ads의7번째 차이는1월AUC0.968→4월0.527로 약해진다. 반면 Calendar↔Photos는0.972→0.965로 유지된다. 같은 방식으로 찾아도 모든 단서가 같은 안정성을 갖지 않는다. Drive↔Docs의4월 조건부 표본은9/5개에 불과하므로 그 AUC는 결론을 내릴 근거로 쓰기 어렵다. 대부분의 위 쌍은 `[+1200,-1200,+1200,-1200]`을 공유하며 Drive↔Docs만 `[+1252,-1252,+40,-1252]`이다.','',
 '## 4. 패턴의 의미 있는 다음 값은 유지되는데, 절대 위치가 옮겨간다','',
 '공통 짧은 순서 `-613 → (-121 또는-137) → +31 → (+50 또는+54)`를 찾고 그 다음 정방향 패킷을 비교했다. 이전에 관측한 규칙을 그대로 사용했고 한 흐름에 여러 번 있으면 첫 번째를 골랐다.','',
 table(['서비스','월','조건부 n','다음 패킷 위치 중앙값','다음 SIZE 중앙값','IPT 아닌 SIZE 단위'],[[r['service'],r['month'],r['motif_n'],num(r['following_position_median']),num(r['following_size_median']),'B']for r in align if r['service']in ['google-authentication','google-calendar','google-www']]),'',
 'Calendar는390B→390B인데 위치18→16, Authentication은320B→321B인데15→14다. WWW도496B→498B인데18→16이다. 따라서 “18번째 크기가 무엇인가”와 “이 짧은 패턴 바로 다음 크기가 무엇인가”는 다른 특징이다. 더 넓은 문맥, 상대 위치, window이동 증강을 고려할 실측 근거다. 이 분석만으로 해당 변화가 모델오류를 유발했다고 인과적으로 확정하지는 않는다.','',
 '![조건부 패턴 다음 위치와 크기](../../experiments/2026-11-02_student_followup/google_analysis/motif_alignment.png)','',
 '## 5. 교사와 학생의 오류를 나누면 개선해야 할 부분이 보인다','',
 '각 수치는5seed 평균 서비스재현율이다. “교사만 정답”과 “둘 다 오답”은 같은 표본·같은seed의 M2와M3를 대응시켰다. 전체점수나 precision이 아니며, 한 클래스로 과하게 예측하면 재현율만 높아질 수 있다.','',
 table(['서비스','4월 n','M2교사','M3학생','크기임베딩KD','전체통계학생','교사만 정답','둘 다 오답'],[[r['service'],f"{int(r['n']):,}",*[pct(r[k])for k in ['M2_recall','M3_recall','embedding_KD_recall','full_stats_recall','teacher_only_fraction','both_wrong_fraction']]]for r in s if r['month']=='202504']),'',
 'WWW·Fonts·Calendar·YouTube에는 교사만 맞히는 흐름이약39~42%다. 동일첫30 입력에도 학생이 덜 활용하는 단서가 상당하다. 반면 Translate·Hangouts·IMASDK는 둘 다 틀리는 비율이60%를 넘는다. 이런 서비스는 학생 용량만 올리는 접근으로 충분하다고 볼 수 없다. reCAPTCHA는4월 교사재현율29.6%가 기존학생32.2%보다도 낮다. 증류를 모든 서비스에 동일하게 더 강하게 거는 것이 자동으로 좋은 해법은 아니다.','',
 '![20서비스4월재현율](../../experiments/2026-11-02_student_followup/google_analysis/service_recall.png)','',
 'Crashlytics는 M3재현율85.2%여도 모델이4월 균등클래스 입력의13.3%를 Crashlytics로 예측한다(정답비중은5%). 높은 재현율의 일부는 다른 서비스까지 넓게 이 라벨로 분류하는 성향과 같이 존재한다. 실제 원인이 class imbalance라는 뜻은 아니다. 학습은클래스당200개로 균등했고, 여기서 문제 삼는 것은 예측 경계와 혼동이다.','',
 '## 6. 전체 통계는 첫30 밖에 얼마나 더 보나?','',
 table(['서비스','4월첫PPI구간 중앙시간(ms)','전체플로우 중앙시간(s)','전체패킷수 중앙값','저장PPI 뒤 패킷이 있는 흐름'],[[r['service'],num(r['span_ms_median']),num(r['full_duration_s_median']),num(r['full_packets_median']),pct(r['more_than_observed_fraction'])]for r in s if r['month']=='202504' and r['service']in ['google-www','google-drive','google-docs','google-photos','google-calendar','google-recaptcha']]),'',
 'Docs는 첫PPI구간 중앙값192ms, 전체시간 중앙값약1.78초이고 전체패킷수 중앙값62개다. Photos는318ms 대약4.55초, 전체패킷수64.5개다. 두 중앙값을 나눈 것을 개별 흐름의 정확한 수집지연 배수로 해석하면 안 된다. FLOWSTATS가 유용한 추가정보를 쓰는 것은 맞지만 첫30만 보는 조기분류와 관측조건이 다르다. 공정한 전체입력 비교에는 전체PPI가 필요하나, 현재 파일은 그 순서열을 제공하지 않는다. 현재 가능한 비교는①첫30 PPI,②첫30에서만 계산한 통계,③전체FLOWSTATS 추가를 분리하는 것이다.','',
 '## 7. 서비스20개 각각의 관측·오류·실제 사례','',
 '이하의 기존 관측은 앞선 원본1·2·4·5월 전수분석에서 가져온 내용이고, 새 수치표는 이번 비겹침 평가집합 기준이다. 모집단이 달라 소수점이나 비율이 같지 않을 수 있다. 한 실제 사례의 숫자를 해당 서비스 전체의 규칙으로 일반화하지 않는다.'] )
 for name in man['services']:
  rows=[lookup[name,mo]for mo in ['202501','202504','202505']]
  lines.extend(['',f'### {name}','',notes[name],'',old.get(name,''),'',table(['월','n','유효길이 중앙값','첫SIZE최빈값(비율)','구간시간 중앙ms','M2','M3','임베딩KD','전체통계'],[[r['month'],r['n'],num(r['length_median']),f"{r['first_size_mode']}B ({pct(r['first_size_mode_fraction'])})",num(r['span_ms_median']),*[pct(r[k])for k in ['M2_recall','M3_recall','embedding_KD_recall','full_stats_recall']]]for r in rows]),''])
  top=[r for r in conf if r['service']==name and r['month']=='202504' and r['model']=='M3']
  lines.append('4월 기존학생 주요 오분류: '+', '.join(f"{r['target']} {pct(r['fraction'])}" for r in top)+'. 분모는 해당서비스 전체 평가흐름이며5seed 평균이다.')
  for mo,cat in [('202501','teacher_correct_student_wrong'),('202504','both_wrong')]:
   e=next((e for e in cases if(e['service'],e['month'],e['category'])==(name,mo,cat)),None)
   if e is None:continue
   label='교사는 정답·학생은 오답' if cat.startswith('teacher') else'교사·학생 모두 오답'
   signs=', '.join(f'{v:+d}' for v in e['raw_signed_sizes']);ipts=', '.join(map(str,e['raw_ipt_ms']))
   lines.extend(['',f"실제 {mo} ID **{e['source_id']}** · {label} · 유효{len(e['signed_sizes'])}패킷 · 해당조건 표본{e['category_support_seed201']}개 중 고정난수로 선택(seed201 예측).",'',
       f"M2 → `{e['M2']}`, M3 → `{e['M3']}`, 임베딩KD → `{e['embedding_KD']}`, 전체통계학생 → `{e['full_stats']}`.",'',
       '```text','DIR×SIZE(B): '+signs,'IPT(ms):     '+ipts,'```',
       (f"위 숫자는 저장 원본이며 모델 입력에서는{e['canonical_changed_scalar_count']}개 값이 고정 clipping으로 달라졌다(IPT 최대65,000ms·SIZE 최대1,500B)." if e['canonical_changed_scalar_count'] else '위 원본 숫자열은 모델에 들어간 canonical PPI와 동일하다.'),''])
 lines.extend(['## 8. 이번 분석을 개선 실험에 연결할 때의 판단','',
 '| 확인한 사실 | 직접 연결되는 실험 | 아직 말할 수 없는 것 |','| --- | --- | --- |',
 '| 앞4~8 공유가 많지만 뒤쪽에는 수치차이가 남음 | 큰학생, 넓은문맥, 중간특징증류, 1-NN표현평가 | 무조건30보다더많은패킷이필수라는 결론 |',
 '| 공통패턴의 다음값은 유지되지만 절대위치 이동 | 같은30 안 window/crop/shift 대조, 상대문맥 | 실제 handshake를 제거했다는 주장 |',
 '| 첫SIZE와 특정위치 값의 월별 변화 | 연속값+embedding, 학습중 작은SIZE변형, SIZE제거 대조 | SIZE를전부없애면좋다는 확정 |',
 '| 교사도틀리는서비스와교사만맞히는서비스공존 | 출력KD와특징KD 비교, 서비스별실패분리 | 강한교사일수록모든서비스에서항상좋다는 주장 |',
 '| 첫30 밖의정보가남고FULL통계가도움 | FULL관측조건별도표기, PPI통계와FULL통계분리 | 전체PPI를실제로사용했다고하는것 |',
 '| 짧은완전동일입력은소수존재 | 길이별평가, 충돌군별도표시 | 현재전체오류가정보론적으로불가피하다는 주장 |','',
 '이번 자료는 입력을 살펴보고 모델을 개선하는 **사후 탐색**이다.1·4·5월을 이미 여러 번 보았으므로 이후 더 좋아진 점수를 완전히 새로운독립 검증처럼 제시하지 않는다. 학교발표에서는 “관측한 문제 → 대조 실험 → 동일 평가집합에서의 개선 → 새 시점 검증 필요” 순서로 설명하는 것이 정확하다.','',
 '## 재현 근거와 파일','',
 '\n'.join(f'- [{name}]({rel(name)})'for name in ['manifest.json','service_summary.csv','prefix_summary.csv','service_prefix.csv','pair_overlap.csv','conditional_late_packet.csv','aligned_motif.csv','exact_input_alias_summary.csv','exact_input_alias_groups.csv','top_confusions.csv','prediction_concentration.csv','length_strata.csv','actual_examples.json','conditional_examples.json','prefix_sample_ids.json','example_verification.json','analyze_google.py','supplement.py']), '',
 '- [이전 원본 PPI 패턴보고서](../2026-11-01_flow_diagnosis/ppi_patterns.html)',
 '- [이전 학생 개선실험보고서](../2026-11-01_student_improvements/report.html)',''])
 text='\n'.join(lines)
 gaps=[r for r in read('shared_gap_pattern.csv')if r['present']=='True'and r['month']=='202504'and int(r['n'])>=60]
 extra='\n'.join(['## 추가 발견: 서로 다른 서비스의 오답에 간격이 약 두 배씩 늘어나는 형태가 반복됐다','',
 '실제 선택 사례의 숫자를 직접 읽으면서 다음 패턴이 눈에 띄었다. YouTube ID165723004의 IPT 일부는 `[71,144,287,573,1145,2290]`, Safe Browsing ID169754559는 `[91,181,361,722,1443,2888]`, reCAPTCHA ID166522369는 `[116,232,464,926,1853]`, Crashlytics ID168774007은 `[102,204,407,813,1624]`다. 모두 해당서비스에 대한 교사·학생의 오답 사례다.','',
 '이후 “5개 연속 유효IPT, 첫 간격≥40ms, 다음/이전 비율1.8~2.2”로 수치 규칙을 고정해 기존 평가 전체에서 다시 셌다.4월20개 서비스 모두에 있었고 총6,356개다. 다만 작은 서비스에는2~3개뿐이므로 아래는60개 이상인 서비스만 표시했다.','',
 table(['서비스','4월 조건부n','서비스 내비율','M2재현율','M3재현율','둘 다 오답'],[[r['service'],r['n'],*[pct(r[k])for k in ['fraction','M2_recall','M3_recall','both_wrong']]]for r in gaps]),'',
 'YouTube의 해당1,946개에서는 교사재현율12.9%, 학생0.5%다. 이 숫자열은 서비스 고유기능보다 여러 서비스에 공통인 전송 동작이 첫30 관측을 차지하는 오류군일 가능성을 보여준다. 지수적으로 증가하는 재전송 대기/backoff와 닮았지만 패킷 타입·헤더를 읽지 않았으므로 실제 원인은 확인하지 못했다. 이 패턴이 오분류를 일으켰다는 인과증명도 아니다. 전체의 약2.7%이므로 Google의 낮은 성능 전체를 이 유형 하나로 설명할 수도 없다.','',
 f"근거: [규칙]({rel('shared_gap_definition.json')}), [서비스별조건부집계]({rel('shared_gap_pattern.csv')}), [추가실제사례]({rel('shared_gap_examples.json')}).",'',''])
 text=text.replace('## 5. 교사와 학생의 오류를 나누면 개선해야 할 부분이 보인다',extra+'## 5. 교사와 학생의 오류를 나누면 개선해야 할 부분이 보인다')
 REPORT.write_text(text);print(REPORT,len(REPORT.read_bytes()))

if __name__=='__main__':main()

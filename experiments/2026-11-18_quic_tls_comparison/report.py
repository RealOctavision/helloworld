"""Build the standalone Korean comparison brief from the recorded predictions."""
import csv,json,html,os
from pathlib import Path
import numpy as np
from markdown_it import MarkdownIt
H=Path(__file__).resolve().parent
R=H.parents[1]/"reports/2026-11-18_quic_tls_comparison"
R.mkdir(exist_ok=True,parents=True)
P=("quic","tls")
def read_csv(f):
    with f.open() as file:return list(csv.DictReader(file))
def js(p):return json.loads(p.read_text())
S={p:{r["method"]:r for r in read_csv(H/p/"summary.csv")} for p in P}
pairs={p:{(r["team"],r["reference"]):r for r in js(H/p/"paired.json")} for p in P}
def v(p,k,m="f1"):return float(S[p][k][m])*100
def fmt(n):return f"{n:.2f}"
def get(p,k,m="f1"):
    return fmt(v(p,k,m)) if k in S[p] else "해당 없음"
def diff(p,a,b):return v(p,a)-v(p,b)
def ci(p,a,b):
    r=pairs[p][a,b]
    return f"{100*r['diff']:+.2f} ({100*r['lo']:+.2f} ~ {100*r['hi']:+.2f})"
def table(head,rows):
    return "\n"+"| "+" | ".join(head)+" |\n|"+"|".join(["---"]*len(head))+"|\n"+"".join("| "+" | ".join(map(str,row))+" |\n" for row in rows)+"\n"
def link(p,txt):return f"[{txt}]({os.path.relpath(p,R)})"
methods={
 "linear_probe":"공개 30pktTCNET 고정 + 선형 분류기","author_ft":"공개 30pktTCNET 전체 미세조정","pooled":"팀 기준 CNN · 패킷 전체를 한 번에 요약","position":"팀 초기 모델 · 패킷 순서 반영","position_notime":"팀 초기 모델 · 시간 제외","joint":"팀 전체 흐름 모델 · 시간 포함","joint_notime":"팀 전체 흐름 모델 · 시간 제외","v1":"공개 TLS mm-CESNET v1 · 분류층 교체","v1_warm":"공개 TLS mm-CESNET v1 · 공통 서비스 가중치 유지","v2":"공개 QUIC mm-CESNET v2 · 분류층 교체","v2_warm":"공개 QUIC mm-CESNET v2 · 공통 서비스 가중치 유지","lgb_stats":"LightGBM · 전체 흐름 통계","lgb_packet":"LightGBM · 첫 30패킷","lgb_all":"LightGBM · 패킷과 통계","lgb_stable_stats":"LightGBM · 전체 통계, 트리 가중치 변화 제한","lgb_stable_all":"LightGBM · 패킷과 통계, 트리 가중치 변화 제한","lgb_stable_packet":"LightGBM · 첫 30패킷, 트리 가중치 변화 제한"}
def title(k):
    if k.endswith("+alltree"):return title(k[:-8])+" + 패킷·통계 트리"
    if k.endswith("+tree"):return title(k[:-5])+" + 통계 트리"
    if k.endswith("-raw"):return title(k[:-4])+" · 빈도 보정 전"
    if k.endswith("_3072"):return title(k[:-5])+" · 3,072회"
    return methods.get(k,k)
def ref_native(p):
    return max((k for k in ("v1","v1_warm") if k in S[p]),key=lambda k:v(p,k)) if p=="tls" else max(("v2","v2_warm"),key=lambda k:v(p,k))
def compare_row(k):return [title(k),get("quic",k),get("tls",k)]
def build():
    transfer=js(H/"transfer.json");frozen=js(H/"frozen_bundle_results.json")
    sec=[];A=sec.append
    A("# QUIC와 TLS에서 우리 모델은 어디까지 통했나")
    A("교수·멘토 공유용 실험 결과 · 2026년 11월 18일")
    A("## 교수님께 전달할 결론")
    qref,tref=ref_native("quic"),ref_native("tls")
    A(f"같은 자료로 다시 학습한 세 번의 평균에서 팀의 전체 흐름 신경망은 QUIC **{get('quic','joint')}%**, TLS **{get('tls','joint')}%**였다. 각 프로토콜용 공개 mm-CESNET의 두 초기화 방식 중 시험 성적이 더 높은 쪽은 각각 **{get('quic',qref)}%**, **{get('tls',tref)}%**였다. 이 차이에는 사전학습 방식, 입력 처리와 분류층도 함께 들어 있다.")
    A(f"팀 설계의 효과는 입력을 맞춘 비교에서 더 잘 보인다. 같은 패킷 모델과 통계 트리를 썼을 때, 두 정보를 함께 학습한 쪽의 F1 차이는 QUIC **{diff('quic','joint+tree','position+tree'):+.2f}%p**, TLS **{diff('tls','joint+tree','position+tree'):+.2f}%p**였다. 반면 기존 QUIC 최종 모델을 재학습 없이 TLS에 적용했을 때 정확도는 **1.49%**였다. 같은 학습 방식을 다른 프로토콜에 적용하는 일과 한 모델로 두 프로토콜을 처리하는 일은 별개의 문제다.")
    A(f"가장 주의할 결과는 TLS다. 패킷과 전체 통계를 모두 받은 **LightGBM은 {get('tls','lgb_stable_all')}%**였다. 네 배 오래 학습한 팀 신경망은 {get('tls','joint_3072')}%였다. 공개 TLS 신경망을 앞선 결과만 인용하면 이 강한 비교 상대가 빠진다.")
    A("## 같은 자료로 다시 학습했을 때")
    A("이전 연구는 이미 패킷의 크기·방향·시간과 전체 통계로 서비스를 분류했다. 이번에 확인한 차이는 **공개 모델이 배운 패킷 특징을 우리 과제에 맞춰 바꾸고, 패킷 순서와 흐름 전체의 통계를 함께 학습했을 때 어느 조건에서 더 잘 맞히는가**다. 아래 수치는 서비스마다 같은 비중을 주는 Macro-F1(%)이다. 각 자료에서 앞선 달로 학습하고 이후 달에 시험했다. QUIC와 TLS는 서비스 목록과 학습 건수가 달라 각 열 안에서 모델끼리 비교해야 한다.")
    A(table(["비교 조건","QUIC 53종","TCP 위의 TLS 179종"],[compare_row(k) for k in ["author_ft","position","lgb_stable_packet","v2_warm","v1_warm","lgb_stable_all","joint","joint+tree"]]))
    A("신경망 점수는 같은 자료에서 초기값과 배치 순서를 세 번 바꿔 계산한 평균이다. LightGBM은 한 번 학습했다. 마지막 행은 전체 흐름 모델과 별도로 학습한 통계 트리의 점수를 합친 결과다. 이번 실험은 팀 신경망을 각 자료의 라벨에 맞춰 새로 학습했다. 비교용 트리는 같은 LightGBM을 썼고 검증 기간의 서비스 빈도로 점수를 보정했다. 기존 최종 모델 묶음의 XGBoost와 서비스·길이별 보정까지 그대로 적용한 결과는 뒤의 QUIC→TLS 시험에서 따로 제시한다. 공개 모델에도 같은 트리를 붙인 비교는 아래 표에 있다.")
    A("첫 30패킷에서는 같은 기능을 가진 공개 30pktTCNET이 가장 가까운 문헌 기준선이고, 전체 흐름에서는 각 프로토콜용 mm-CESNET과 패킷·통계를 모두 쓴 LightGBM이 기준선이다. 분류 과제, 표본 수와 비교 상대를 함께 밝혀야 이 수치를 인용할 수 있다.")
    A("## 팀이 더한 부분은 얼마나 도움이 됐나")
    A("① **첫 30패킷**. 공개 30pktTCNET의 가중치는 양쪽이 똑같이 썼다. 공개 기준선은 원래의 패킷 처리부에 새 선형 분류층을 붙여 전체를 학습했다. 팀 모델은 앞·가운데·뒤 구간의 특징을 남기고 여러 층으로 서비스를 분류했다. 이 비교에는 분류층 변경도 함께 들어간다.")
    A("② **흐름이 끝났을 때**. 한쪽은 패킷 모델과 통계 트리를 따로 학습해 마지막에 점수를 합쳤다. 다른 쪽은 패킷 특징과 통계를 함께 학습한 뒤 같은 트리를 붙였다. 이 비교에서는 양쪽 모두 첫 30패킷과 전체 통계를 볼 수 있다. 팀 모델에는 통계를 처리하는 신경망 분기만큼 파라미터가 더 들어간다.")
    A(table(["비교한 두 방법 · 앞 방법 − 뒤 방법","QUIC 차이와 95% 구간 (%p)","TLS 차이와 95% 구간 (%p)"],[[label,ci("quic",a,b),ci("tls",a,b)] for label,a,b in [("팀 초기 − 공개 30pktTCNET 미세조정","position","author_ft"),("팀 초기 − 같은 MLP로 한 번에 요약","position","pooled"),("함께 학습 + 트리 − 따로 학습 + 같은 트리","joint+tree","position+tree"),("팀 전체 흐름 · 시간 포함 − 시간 제외","joint","joint_notime")]]))
    tls_pair=pairs["tls"]["joint+tree","position+tree"]
    if tls_pair["lo"]<=0<=tls_pair["hi"]:
        A(f"TLS에서 같은 통계 트리를 붙인 두 팀 모델의 차이는 {100*tls_pair['diff']:+.2f}%p였고 구간에 0이 들어갔다. TLS의 단독 신경망 점수만으로 공동 학습이 개선의 원인이라고 단정하기 어렵다.")
    A("구간은 시험한 24일을 같은 날짜끼리 대응시켜 2,000번 다시 뽑아 계산했다. 같은 날짜의 모든 모델 예측을 함께 뽑고 세 번의 학습 결과를 평균했다. 구간에 0이 들어가면 이 시험에서는 차이의 방향까지 분명하게 말하기 어렵다. 여러 비교 가운데 나온 값이라 각 구간은 개별 비교에 한해 읽어야 한다.")
    counts={p:{k:js(H/p/f"{k}_811/metrics.json")["params"] for k in (["v2","joint","position","author_ft"] if p=="quic" else ["v1","v2","joint","position","author_ft"])} for p in P}
    q,t=counts["quic"],counts["tls"]
    A(f"별도 트리를 뺀 신경망의 파라미터 수는 QUIC에서 팀 모델 **{q['joint']:,}개**, 공개 v2 **{q['v2']:,}개**로 팀 모델이 **{100*(1-q['joint']/q['v2']):.1f}% 적었다**. TLS에서는 팀 모델 {t['joint']:,}개, 전용 v1 {t['v1']:,}개로 팀 모델이 **{100*(t['joint']/t['v1']-1):.1f}% 많았다**. 이는 모델 크기 비교이며 패킷을 모으는 대기 시간이나 실제 처리 속도는 별도 측정 대상이다.")
    A("## 공개 모델에도 통계 트리를 붙이면")
    A(table(["같은 트리를 사용할 수 있는 방법","QUIC Macro-F1 (%)","TLS Macro-F1 (%)"],[compare_row(k) for k in ["author_ft+tree","position+tree","v2+tree","v2_warm+tree","v1+tree","v1_warm+tree","joint+tree"]]))
    A("통계에 첫 30패킷까지 더 준 LightGBM은 TLS에서 특히 강했다. 이 결과를 본 뒤 이미 고정한 예측을 사용해 아래 조합도 비교했다. 트리 비중은 검증 자료에서 골랐고, 시험 자료는 앞 표와 같다. 후속 조합의 성적은 탐색 결과다.")
    A(table(["패킷과 통계를 모두 쓴 트리로 추가 비교","QUIC Macro-F1 (%)","TLS Macro-F1 (%)"],[compare_row(k) for k in ["lgb_stable_all","v2_warm+alltree","v1_warm+alltree","author_ft+alltree","position+alltree","joint+alltree"]]))
    A(f"같은 패킷·통계 트리를 붙인 TLS 비교에서는 공개 TLS 모델이 **{get('tls','v1_warm+alltree')}%**, 팀 모델이 **{get('tls','joint+alltree')}%**였다. 긴 학습 한 번에서도 각각 {get('tls','v1_warm_3072+alltree')}%와 {get('tls','joint_3072+alltree')}%였다. 첫 30패킷만 쓰는 TLS 비교에서도 LightGBM은 {get('tls','lgb_stable_packet')}%, 팀 초기 모델은 {get('tls','position')}%였다. TLS에서 팀 신경망이 앞선 상대는 공개 신경망이었다.")
    A(f"QUIC에서도 트리가 이미 첫 30패킷까지 본 경우, 팀 공동 학습 모델과 트리는 {get('quic','joint+alltree')}%, 따로 학습한 팀 초기 모델과 같은 트리는 {get('quic','position+alltree')}%였다. 공동 학습의 이득은 어떤 정보를 트리에도 주는지에 따라 달라졌다.")
    A("세 방법이 원래 받는 입력에는 차이가 있다. mm-CESNET v2는 흐름 종료 사유까지 쓰고, v1은 TCP 플래그를 쓴다. 팀 모델은 패킷 크기·방향·시간과 양방향 통계 37개를 쓴다. 흐름 전체를 본 가장 가까운 대조는 앞 표의 ‘함께 학습’과 ‘따로 학습’이다.")
    A("## 학습을 네 배 오래 하면")
    A("같은 학습 표본을 네 배 더 반복해 각 신경망을 3,072회 업데이트했다. 이 추가 비교는 시드 811 한 번이다. 768회와의 차이도 같은 시드끼리 볼 수 있게 표에 함께 실었다.")
    longrows=[]
    for p in P:
        for k in (["v2","v2_warm","author_ft","joint"] if p=="quic" else ["v1_warm","v2_warm","author_ft","joint"]):
            a=js(H/p/f"{k}_811/metrics.json");b=js(H/p/f"{k}_811_3072/metrics.json")
            longrows.append([p.upper(),title(k),fmt(100*a["F1"]),fmt(100*b["F1"])])
    A(table(["자료","방법","768회 F1 (%)","3,072회 F1 (%)"],longrows))
    qlong=diff("quic","joint_3072","v2_warm_3072");tlong=diff("tls","joint_3072","v1_warm_3072")
    A(f"긴 학습에서 팀 모델과 기존 서비스의 분류층을 살린 해당 프로토콜용 공개 모델의 차이는 QUIC **{qlong:+.2f}%p**, TLS **{tlong:+.2f}%p**였다. 두 경우 모두 같은 한 번의 학습 결과를 비교했다.")
    A("## 서비스 분류와 통신량 집계")
    A("서비스별로 실제 바이트 비율과 예측한 바이트 비율의 차이를 구해 절댓값을 더한 뒤 2로 나눴다. 이 오차는 작을수록 좋다. 큰 흐름 하나를 잘못 분류하면 흐름의 정답률은 거의 그대로여도 통신량 비율은 크게 어긋날 수 있다.")
    A(table(["방법","QUIC 바이트 비율 오차 (%p)","TLS 바이트 비율 오차 (%p)","QUIC 드문 서비스 F1 (%)","TLS 드문 서비스 F1 (%)"],[[title(k),get("quic",k,"byte_tv"),get("tls",k,"byte_tv"),get("quic",k,"rare_f1"),get("tls",k,"rare_f1")] for k in ("author_ft","position","position+tree","v2_warm","v1_warm","lgb_stable_all","joint","joint+tree")]))
    A("드문 서비스는 각 자료의 검증 기간에 흐름이 적었던 하위 4분의 1로 정했다. 모든 서비스에서 들어온 오탐을 포함해 각 서비스의 F1을 계산했다. 바이트 비율은 시험에 남은 표본 안의 비율이다. TLS-Year22는 원래 수집 때 서비스별 표본을 조정했으므로 이 수치를 원래 망의 전체 트래픽 비율로 환산할 수 없다.")
    A(f"예를 들어 QUIC에서 패킷과 통계를 모두 쓴 LightGBM의 바이트 비율 오차는 **{get('quic','lgb_stable_all','byte_tv')}%p**, 팀 모델과 통계 트리는 **{get('quic','joint+tree','byte_tv')}%p**였다. 두 모델의 서비스별 F1과 바이트 집계 오차의 순위가 달라질 수 있다.")
    A("## QUIC 모델을 TLS에 그대로 쓰면")
    A("공식 서비스 표에서 이름이 같은 서비스는 23종이었다. 서비스 이름이 같아도 수집 시기에 따라 정답을 붙인 도메인은 달라졌다. 8종은 두 자료의 도메인 패턴 목록까지 같았다. 아래 기본 점수에서는 정답이 이 23종인 흐름을 골랐고, 모델은 원래 학습한 모든 서비스 중에서 답을 골랐다. 23종 밖의 답도 오답에 포함했다.")
    cr=[]
    for source,target in [("quic","tls"),("tls","quic")]:
        g=transfer[source];r=g["models"]["joint"];base=g["models"]["v2"]
        cr.append([source.upper()+" → "+target.upper(),f"{g['known']:,}",fmt(100*r["common"]["unrestricted"]["f1"]),fmt(100*base["common"]["unrestricted"]["f1"]),fmt(100*r["target_trained"]["unrestricted"]["f1"]),fmt(100*r["strict"]["unrestricted"]["f1"])])
    A(table(["학습 → 시험","공통 서비스 흐름","팀 그대로 F1 (%)","공개 v2 미세조정 후 그대로 (%)","팀을 대상 자료로 다시 학습 (%)","도메인까지 같은 8종 · 팀 그대로 (%)"],cr))
    r=frozen["deployed_whole_flow_with_ipt"]
    A(f"기존 캡스톤 최종 QUIC 53종 모델도 가중치와 판정 규칙을 그대로 불러와 별도로 시험했다. TLS의 공통 서비스 {r['rows']:,}건 중 정답은 **{r['correct']:,}건(정확도 {100*r['accuracy']:.2f}%)**이었다. {r['predicted_background']:,}건을 세 배경 클래스 중 하나로 분류했다. 이번에 다시 학습한 작은 QUIC 모델과 기존 최종 모델은 학습 자료와 판정 규칙이 다르다.")
    A("이 실험에서는 프로토콜, 수집 시기, 서비스 비율과 일부 라벨 규칙이 함께 바뀌었다. 어느 요인이 몇 %p를 설명하는지 분리하는 데에는 같은 시기·서비스를 두 프로토콜로 수집한 자료가 필요하다.")
    A("### 처음 보는 서비스를 가려낼 수 있나")
    A("출발 자료의 공통 서비스 검증 흐름 95%를 받아들이도록 최대 예측 확률의 문턱을 정했다. 그 문턱을 그대로 옮겼을 때의 결과다. 여기서 ‘목록 밖’은 출발 자료에 같은 이름의 서비스가 없다는 뜻이다. 특히 QUIC 쪽 세 배경 클래스에는 여러 서비스가 섞여 있다.")
    A(table(["팀 전체 흐름 모델 · 시드 811","대상 자료의 공통 서비스 중 통과 (%)","대상 자료의 목록 밖 흐름 중 잘못 통과 (%)","목록 밖 흐름 수"],[[s.upper()+" → "+("TLS" if s=="quic" else "QUIC"),fmt(100*g["models"]["joint"]["known_accept"]),fmt(100*g["models"]["joint"]["unmapped_accept"]),f"{g['unmapped']:,}"] for s,g in transfer.items()]))
    A("## 다른 수집기관에서도 비교해 보니")
    u=js(H/"ucd/results.json")
    ur=[]
    for k in ["author_ft","position","lgb_packet"]:
        rr=[r for r in u if r["method"]==k];assert len(rr)==2
        ur.append([title(k),fmt(100*np.mean([r["source_validation_f1"] for r in rr])),fmt(100*np.mean([r["human_f1"] for r in rr]))," / ".join(fmt(100*r["human_f1"]) for r in rr)])
    A("UC Davis의 Google Docs·Drive·Music·Search와 YouTube 5종을 썼다. 자동으로 수집한 흐름 2,000건으로 학습하고 1,760건으로 모델을 골랐다. 사람이 직접 서비스를 사용한 83건에 최종 모델을 적용했다. 이 자료에서는 첫 30패킷만 썼으며 전체 흐름 통계는 시험하지 않았다.")
    A(table(["시간 포함 · 두 번 학습","자동 수집 검증 F1 (%)","사람이 사용한 시험 F1 (%)","시험 두 번의 F1 (%)"],ur))
    A("학습 표본과 검증·시험 분할은 앞선 캡스톤의 UC Davis 실험과 같다. 두 신경망은 원래 실험과 동일한 미니배치 순서로 2,000회 학습했다. UC Davis 논문의 표본 추출과 통계 예측 사전학습은 별도 과제다. 이 표는 공개 자료에 우리 모델과 공개 30pktTCNET 등을 다시 학습한 결과다. [UC Davis 저자 저장소](https://github.com/shrezaei/Semi-supervised-Learning-QUIC-)")
    human={k:100*np.mean([r["human_f1"] for r in u if r["method"]==k]) for k in ("position","author_ft","lgb_packet")}
    A(f"사람이 사용한 83건에서 팀 초기 모델은 **{human['position']:.2f}%**, 공개 30pktTCNET은 **{human['author_ft']:.2f}%**, LightGBM은 **{human['lgb_packet']:.2f}%**였다. CESNET 자료에서의 순위만으로 수집기관이나 사용 행동이 달라졌을 때의 순위를 예측하기는 어렵다.")
    A("## 선행연구와 겹치는 점, 논문에 쓸 만한 차이")
    A(table(["선행연구가 이미 보여준 것","이번 연구가 답한 질문"],[
      ["QUIC 논문은 패킷과 흐름 통계를 함께 쓴 모델, 트리, IP 기반 분류기를 비교했다.","주소를 쓰지 않는 같은 53종 과제에서 저자 가중치를 다시 학습하고, 우리 모델과 날짜·학습 예산을 맞춰 비교했다."],
      ["TLS 연구는 서비스 분류와 미등록 서비스 거절을 다뤘다.","TLS 전용 공개 모델을 같은 이후 달에 시험했다. 또 QUIC에서 정한 거절 기준을 TLS로 옮기면 어떤 일이 생기는지 직접 셌다."],
      ["30pktTCNET 연구는 공개 패킷 표현을 여러 과제에 미세조정할 수 있음을 보였다.","같은 공개 가중치에서 시작해 패킷 순서를 보존한 분류층과 전체 통계 공동 학습이 각각 주는 차이를 측정했다."],
      ["ET-BERT는 암호화된 데이터그램 바이트를 사용한다.","이번 XS 자료는 그 바이트를 제공하지 않는다. 논문에 나온 ET-BERT 성적과 이번 F1을 숫자로 비교할 근거는 없다."]]))
    A("원 논문의 대표값은 CESNET-QUIC22에서 최대 정확도 88%, CESNET-TLS22에서 정확도 97.04%였다. TLS 논문은 미등록 서비스 탐지도 별도로 다뤘다. 이번 결과는 다른 연도·서비스·분할에서 구한 Macro-F1이므로 이 두 발표값과의 차이를 개선량으로 계산하지 않았다. [QUIC 원문](https://dl.ifip.org/db/conf/tma/tma2023/tma2023-full-paper13.pdf) · [TLS 원문](https://arxiv.org/abs/2202.11984)")
    refs=[]
    for proto,kind in [("quic","v2"),("tls","v1"),("tls","v2")]:
        rr=js(H/proto/f"untouched_{kind}.json");refs.append([proto.upper(),kind,len(rr["classes"]),f"{rr['rows']:,}",fmt(100*rr["unrestricted_F1"]),fmt(100*rr["forced_common_F1"])])
    A("저자가 배포한 원래 분류층을 유지하고 새 자료에는 전혀 학습하지 않은 결과도 확인했다. 원래 모델과 시험 자료 양쪽에 이름이 있는 서비스만 정답에 포함했다. ‘원래 출력’은 모델이 전체 후보 중 고른 답, ‘공통 후보만 허용’은 점수를 비교할 후보를 미리 줄인 경우다.")
    A(table(["시험 자료","그대로 쓴 공개 모델","공통 서비스 수","흐름 수","원래 출력 F1 (%)","공통 후보만 허용 F1 (%)"],refs))
    A("기존 논문의 발표 점수를 넘어섰다는 주장에는 원 논문의 자료·분할·입력·지표로 양쪽을 시험한 결과가 필요하다. 여기서 뒷받침하는 주장은 위에 적은 자료와 학습 예산에서의 직접 비교다. 두 주요 자료 모두 CESNET에서 왔고, 기관이 다른 UC Davis 시험은 83건이다.")
    A("## 기존 보고서의 89.81%와 어떤 관계인가")
    A("이전 보고서의 **89.81%**는 여러 달에서 학습한 고정 모델이 같은 수집 환경의 새 패턴 2,371,448건을 분류한 성적이다. 당시 과거 자료만 학습했을 때는 70.20%, 여러 달을 섞되 자료 수와 학습량을 맞췄을 때는 84.60%였다. 이번 표는 두 프로토콜에서 공개 모델과 같은 예산으로 경쟁시키기 위해 학습 자료를 더 작게 제한하고 시점을 나눴다. 추가 증거는 ‘89.81%라는 절대 점수’보다 **같은 조건에서 무엇을 바꿨을 때 차이가 났는지**에 있다.")
    A("## 자료와 재현 조건")
    A(table(["자료","학습 · 36일","검증 · 12일","시험 · 24일","학습·시험 건수"],[[p.upper(),js(H/p/"split.json")["train"]["days"][0]+"~"+js(H/p/"split.json")["train"]["days"][-1],js(H/p/"split.json")["val"]["days"][0]+"~"+js(H/p/"split.json")["val"]["days"][-1],js(H/p/"split.json")["test"]["days"][0]+"~"+js(H/p/"split.json")["test"]["days"][-1],f"{js(H/p/'split.json')['train']['rows']:,} / {js(H/p/'split.json')['test']['rows']:,}"] for p in P]))
    A("각 달에서 날짜 6개를 고르게 골랐다. 학습은 날짜·서비스당 최대 150건, 최종 서비스당 최대 1,250건으로 제한했다. 검증·시험은 서비스별 수를 맞추지 않고 날짜당 최대 3,500건을 뽑았다. 검증에서는 학습에 나온 첫 30패킷의 크기·방향 배열을 제외했고, 시험에서는 학습·검증 양쪽에 나온 배열을 제외했다. TLS는 공개 서비스 180종 중 앞선 학습 표본이 20건 이상인 179종을 썼다. Redmine은 빠졌고 179종 중 시험 표본이 0건인 2종도 고정 분모에 남겼다. QUIC는 배경 3종을 포함한 53종이다. 이번 QUIC 원본은 팀이 앞선 개발에 사용한 자료다. 이번 비교의 학습과 시험에서 패턴을 분리했지만, 프로젝트가 처음 접한 독립 QUIC 자료로 볼 수는 없다.")
    A("신경망은 세 시드(811~813), 배치 128, 서비스 균등 추출, AdamW로 학습했다. 검증 F1으로 체크포인트와 빈도 보정 강도를 골랐다. 기본 학습은 256·768회, 긴 학습은 1,024·3,072회 중에서 골랐다. 기본 CNN 학습 자료와 배치 순서는 같은 프로토콜·시드 안에서 모델마다 같다. LightGBM은 같은 학습 표본 전체에 클래스별 가중치를 주고 25·60회 부스팅 가운데 검증으로 골랐다. 신경망과 트리의 업데이트 수나 연산량은 서로 다른 단위다. 트리 결합 비중과 보정은 각 후보에 동일한 검증 부분표본과 후보 값을 썼다. 파라미터 수와 실제 연산량은 모델마다 다르다. TLS v1은 TLS22의 2021년 가중치, v2와 30pktTCNET은 QUIC22의 2022년 10~11월 가중치로 시작했다. TLS-Year22는 2022년 자료이므로 공개 가중치의 수집 시점까지 모두 시험보다 앞선 것은 아니다.")
    dr={r["method"]:r for r in read_csv(H/"tls/months.csv") if int(r["month"])==202212}
    A(f"공개 가중치 수집이 끝난 뒤인 2022년 12월의 6일만 보면, TLS 팀 전체 흐름 모델의 고정 179종 F1은 **{100*float(dr['joint']['f1']):.2f}%**, TLS v1(공통 분류층 유지)은 **{100*float(dr['v1_warm']['f1']):.2f}%**였다. 월별 시험에는 그 달에 나오지 않은 서비스도 분모에 포함했다.")
    A("시간 제외 모델은 이번 미세조정과 추론에서 패킷 간격을 지웠고 전체 흐름의 지속시간·시간 히스토그램도 지웠다. 공개 모델은 원래 시간 정보로 사전학습했다. 모든 학습과 실험은 로컬에서 수행했다. 서비스 라벨을 만드는 데 사용된 이름, IP·포트와 원문 페이로드는 모델 입력에서 제외했다.")
    A("### 전체 수치와 출처")
    A("일반 LightGBM은 TLS 다중 분류에서 일부 점수가 크게 튀었다. 표에는 한 트리가 점수를 바꾸는 폭을 제한한 모델을 함께 올렸다. 안정화 전 설정과 그 성적도 파일에 남겼다.")
    A("전체 표에는 모델별 Macro-F1, 정확도, 바이트 비율 오차, 드문 서비스 F1, 시드별 성적을 넣었다. 서비스별 표에는 표본 수·정밀도·재현율도 있다.")
    for p in P:
        A("- "+p.upper()+" · "+" · ".join(link(H/p/k,lab) for k,lab in [("summary.csv","모델별 전체 성적"),("services.csv","서비스별 결과"),("months.csv","월별 결과"),("paired.json","개선량과 구간"),("fusion.csv","검증에서 선택한 트리 비중")]))
    A("- 원래 공개 분류층까지 그대로 썼을 때의 성적 · "+link(H/"quic/untouched_v2.json","QUIC v2")+" · "+link(H/"tls/untouched_v1.json","TLS v1")+" · "+link(H/"tls/untouched_v2.json","TLS에서 QUIC v2"))
    A("- "+link(H/"transfer.json","양방향 전이와 거절 결과")+" · "+link(H/"label_mapping.json","공통 서비스의 도메인 대조")+" · "+link(H/"ucd/results.json","UC Davis 결과")+" · "+link(H/"source_files.json","공개 파일 해시"))
    A("- "+link(H/"prepare.py","표본 분리 코드")+" · "+link(H/"benchmark.py","신경망 학습 코드")+" · "+link(H/"trees.py","트리 학습 코드")+" · "+link(H/"analysis.py","지표·날짜별 구간 계산")+" · "+link(H.parents[1]/"research/2026-09-22_plan_support/data/manifest.json","QUIC XS 원본 해시"))
    A("- [CESNET 공식 모델과 가중치](https://cesnet.github.io/cesnet-models/reference_models/) · [QUIC 분류 원 논문](https://dl.ifip.org/db/conf/tma/tma2023/tma2023-full-paper13.pdf) · [TLS 분류·미등록 거절 원 논문](https://doi.org/10.1016/j.comnet.2022.109467) · [공개 패킷 모델 전이학습 연구](https://arxiv.org/abs/2502.12930)")
    A("- [두 자료의 수집·표본 방식](https://cesnet.github.io/cesnet-datazoo/datasets_overview/) · [TLS-Year22 데이터 논문](https://www.nature.com/articles/s41597-024-03927-4) · [ET-BERT 원 논문](https://arxiv.org/abs/2202.06335)")
    return "\n\n".join(sec)
def render(md):
    css="""*{box-sizing:border-box}html{background:#f1f4f5;color:#182a35}body{max-width:1050px;margin:32px auto;padding:46px 56px;background:white;border-top:6px solid #126e67;font:16px/1.75 -apple-system,BlinkMacSystemFont,'Apple SD Gothic Neo',sans-serif;word-break:keep-all;overflow-wrap:anywhere}h1{font-size:2.1em;line-height:1.35}h2{font-size:1.45em;color:#124d50;border-bottom:1px solid #ccd9d9;padding-bottom:6px;margin-top:42px}h3{font-size:1.08em}p{max-width:90ch}a{color:#075d69}table{width:100%;border-collapse:collapse;font-size:.91em;font-variant-numeric:tabular-nums}td,th{padding:8px 10px;border-bottom:1px solid #dbe3e4;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#e9f3f2}tbody tr:nth-child(even){background:#f6f8f8}.tablebox{overflow:auto}strong{color:#143c43}@media(max-width:700px){body{margin:0;padding:16px;}table{min-width:530px}}@media print{body{margin:0;padding:8px;max-width:none;font-size:11px}h2,h3{break-after:avoid}tr{break-inside:avoid}}"""
    content=MarkdownIt("commonmark").enable("table").render(md).replace("<table>",'<div class="tablebox"><table>').replace("</table>","</table></div>")
    return '<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>QUIC·TLS 서비스 분류 비교</title><style>'+css+'</style><body>'+content+'</body></html>'
if __name__=="__main__":
    md=build();(R/"비교결과.md").write_text(md);(R/"비교결과.html").write_text(render(md))

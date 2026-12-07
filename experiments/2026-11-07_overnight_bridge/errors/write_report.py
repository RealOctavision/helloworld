"""Generate the Korean briefing from saved locked predictions and confusion matrices."""
from assets import HERE,TEST,MODELS
import csv,json
import numpy as np
B=HERE/"bounded"
def read(p):return list(csv.DictReader(p.open()))
def sub(rs,**kw):return [v for v in rs if all(v[k]==str(w) for k,w in kw.items())]
def av(rs,k):return np.mean([float(r[k]) for r in rs])
def pair(rs,k):return "/".join(f"{100*float(a[k]):.2f}" for a in sorted(rs,key=lambda t:t["seed"]))
def tab(head,rs):
    return "\n".join(["| "+" | ".join(head)+" |","| "+" | ".join(["---"]*len(head))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rs]])
def label(t):return {"202504":"4월 XS","202505":"5월 XS","may_S":"5월 S 가중"}[t]
def model(m):return "교사" if m=="teacher" else "3블록 학생"
def main():
    first=read(HERE/"seed_metrics.csv");second=read(B/"seed_metrics.csv");gaps=read(HERE/"paired_teacher_gaps.csv")
    src=read(HERE/"target_origins.csv");size=read(HERE/"serving_cost.csv");lat=read(HERE/"serving_latency.csv")
    auc=read(HERE/"retrospective_rank.csv")
    text=[]
    put=text.append
    put("# 혼합20에서 자연 빈도 성능과 희귀 서비스 오탐을 함께 검증한 결과")
    put("같은 흐름의 첫 30개 패킷에서 크기·방향·시간 간격을 읽어 20개 중 하나를 고르는 문제다. 기존 다월 교사와 3블록 학생의 가중치를 동결하고, 각각 자기 출력 20개를 후처리했다. 학생이 추론할 때 교사 점수를 받는 단계는 없다.")
    put("## 1. 어떤 점수가 실제로 올랐나")
    put("일반 Macro-F1은 실제 서비스 빈도의 혼동행렬에서 20개 서비스 F1을 평균한다. 균등 Macro-F1은 각 실제 서비스가 같은 수로 나타나도록 행을 먼저 정규화한 뒤 F1을 평균한다. 표의 두 값은 시드 301/302 순이다. 두 시드가 같은 행과 정답을 사용하므로 흐름 수를 두 배로 세지 않았다.")
    rows=[]
    for t in TEST:
        for m in MODELS:
            a=sub(first,scope="all",month=t,model=m,recipe="raw");v=sub(first,scope="all",month=t,model=m,recipe="macro")
            rows.append((label(t),model(m),pair(a,"f1"),pair(v,"f1"),pair(a,"balanced"),pair(v,"balanced")))
    put(tab(["확인","모델","원 일반 %","1차 일반 우선 %","원 균등 %","보정 후 균등 %"],rows))
    rows=[]
    for t in TEST:
        a=sub(gaps,scope="all",phase="primary",month=t,recipe="macro",metric="f1")
        rows.append((label(t),pair(a,"raw_gap"),pair(a,"gap"),pair(a,"closing"),
            " · ".join(f'[{100*float(w["lo_closing"]):.2f}, {100*float(w["hi_closing"]):.2f}]' for w in sorted(a,key=lambda v:v["seed"]))))
    put(tab(["확인","원 교사−학생 %p","보정 교사−학생 %p","격차 축소 %p","축소의 날짜 95% 구간, 시드별"],rows))
    put("## 2. 학습·채택 과정")
    put("1. 과거 실험에서 정밀도가 낮았던 두 서비스 Drive·IMASDK를 지정했다. 2024년 7·11월의 서비스별 최대 500건과 2025년 3월 25–26일로 보정기를 적합했다. 기존 원모델 두 시드 학습 ID·표준 3×30 패킷 배열과 같은 행과 개발자료 안의 반복 행 전부를 제외했다. 적합 52,061건, 3월 27–28일 임곗값 전용 24,650건, 29–31일 선택 30,252건이었다. 선택 구간에 실제 Drive는 34건, IMASDK는 49건이었다. 7·11·3월은 과거 부모 모델 설정 선택에서도 사용한 달이다.")
    put("2. 단순 비교로 과거 3월 적합 기간의 서비스 빈도를 클래스별 점수에 반영했다. 그다음 원 모델 로그확률 20개를 받는 20×20 잔차 선형층과 편향을 적합했다. 학습한 확률과 개발 혼동행렬에서 클래스별 Macro-F1을 높이는 쪽으로 판정 기준을 12번 갱신했다. 7·11월 서비스 균등 샘플은 3월 서비스별 비중으로 다시 가중했고 월별 총 가중치는 15/15/70%였다. 1차 일반 우선 정책은 두 모델 모두 이 방법을 택했다. 모델 점수 적합과 평가월 정답을 이용한 재조정은 다르며 여기서는 평가월 정답으로 다시 맞추지 않았다.")
    put("3. 실제 양성과 음성을 이용한 부스팅 트리도 대상당 110개(최대 잎 15개)씩 학습했다. 무작위 음성과, 원래 분류기의 대상 점수가 높은 음성을 절반 섞은 군을 비교했다. 각 실제 음성 서비스×월의 뽑힌 수, 전체 양성, 학습 횟수, 모델과 혼합 후보 수를 같게 했다. 134개 입력은 원 점수 20개와 패킷에서 만든 114개 값이다. 각 위치의 크기·간격, 구간별 방향·바이트 합, 처음 6개 방향 연속 구간 등을 썼다. 날짜·ID·정답은 추론 입력에 들어가지 않는다.")
    put("4. 두 시드 각각 일반 F1이 낮아지지 않고 한 시드 이상 오르면 일반 우선 후보로 두고, 일반 결과가 좋은 후보 중 두 서비스 모두 정밀도·재현율이 지켜지고 적어도 하나의 정밀도가 두 시드에서 오를 때만 보호 후보로 채택했다. 1차 보호 후보가 없어 원 모델을 유지했다. 원 표적 예측을 전부 유지하면 기존 오탐도 유지되므로, 정밀도 증가와 오탐 개수 감소를 별도로 검증했다.")
    put("5. 확인 결과를 열기 전, 1차의 3월 실패를 보고 두 번째 방식을 설계했다. XS의 2024년 9월과 12월 1–25일 각 서비스 최대 6천 건에서 95,557건과 92,399건을 더해 240,017건으로 확대했다. 원본 HDF의 ID·라벨·날짜 경계·패킷 표본을 대조했다. 12월 26–28일과 3월 27–28일에서 임곗값을 정하고, 12월과 3월 각각 29–31일에서 선택했다. 기존/확대 자료 × 점수만/패킷 특징 추가를 교차한 고정 1,800회 MLP를 학습했다. 96→96 은닉층, 배치 400건(서비스당 20개)이다. 기존 표적을 거부하고 놓쳤던 표적을 복구하는 방향에 각각 다른 최소 점수 차이를 뒀다.")
    put("6. 2차는 네 개 개발 셀(두 기간×두 시드) 각각에서 일반·균등 모두 비하락, 두 서비스 정밀도·재현율 비하락, 이 조건과 FP 수 감소의 교집합을 따로 잠갔다. 보호 교사는 확대 자료와 패킷을 사용한 MLP이고, FP 감소까지 요구한 엄격 교사는 기존 자료와 점수만 이용했다. 학생 보호·엄격은 원 출력을 유지했다. 4·5월은 이전 프로젝트의 탐색에 쓰인 반복 확인월이며 두 이번 규칙의 실제 점수는 각 선택을 잠근 뒤 열었다.")
    put("## 3. 잘못 부른 서비스와 보호 결과")
    rows=[]
    for m in MODELS:
        for t in ("google-drive","google-imasdk"):
            g=sub(src,phase="primary",month="202505",model=m,seed=301,recipe="raw",target=t)
            tr=next(v for v in g if v["source_service"]==t);wrong=[v for v in g if v["source_service"]!=t]
            fp=sum(float(v["weighted_to_target"]) for v in wrong);top=sorted(wrong,key=lambda v:-float(v["weighted_to_target"]))[:3]
            rows.append((model(m),t,tr["source_n"],tr["raw_to_target"],int(fp)," · ".join(f'{v["source_service"]} {100*float(v["weighted_to_target"])/fp:.1f}% ({100*float(v["rate_within_source"]):.2f}%)' for v in top)))
    put("5월 XS 시드 301. 출처별 전체 FP 중 구성비와, 그 출처의 모든 행 중 잘못 표적으로 분류된 비율(괄호)을 구분했다. 흔한 서비스에서 1%만 틀려도 드문 서비스의 진짜 양성을 압도할 수 있다. 패킷 모양의 겹침과 빈도는 관찰 가능하지만 이용자가 어떤 요청을 했는지는 이 표에서 식별할 수 없다.")
    put(tab(["모델","표적","실제 양성","TP","FP","실제 서비스와 FP 구성비 (출처 내부 오탐률)"],rows))
    rows=[]
    for m in MODELS:
        for title,arr,key in (("원 모델",first,"raw"),("1차 일반 우선",first,"macro"),("2차 보호",second,"protected"),("2차 엄격",second,"strict")):
            a=sub(arr,scope="all",month="202505",model=m,recipe=key)
            rows.append((model(m),title,*[f"{100*av(a,k):.2f}" for k in ("f1","balanced","p13","r13","p18","r18")]))
    put(tab(["5월 XS 두 시드 평균","정책","일반 F1","균등 F1","Drive P","Drive R","IMASDK P","IMASDK R"],rows))
    rows=[]
    for t in TEST:
        for m in MODELS:
            baseline=sorted(sub(second,scope="all",month=t,model=m,recipe="raw"),key=lambda r:r["seed"])
            for key in ("protected","strict"):
                vals=sorted(sub(second,scope="all",month=t,model=m,recipe=key),key=lambda r:r["seed"])
                def ds(ks):return [float(a[k])-float(b[k]) for k in ks for a,b in zip(vals,baseline)]
                rows.append((label(t),model(m),key,*[f"{100*min(ds(ks)):+.2f}" for ks in (["f1"],["balanced"],["p13","p18"],["r13","r18"])],f"{max(ds(['fp13','fp18'])):+.1f}"))
    put("두 서비스·두 시드 중 최악의 변화가 0보다 작으면 보호에 실패했다. FP 변화는 반대로 큰 쪽이 최악이다. S의 FP 변화는 표집 가중합이다.")
    put(tab(["표본","모델","2차 기준","일반 최소 Δ%p","균등 최소 Δ","P 최소 Δ","R 최소 Δ","FP 최대 Δ"],rows))
    put("## 4. 나쁜 예를 더 보여주거나 자료를 늘리면 이득인가")
    rows=[]
    for t in TEST:
        for m in MODELS:
            a=sub(first,scope="all",month=t,model=m,recipe="hard");b=sub(first,scope="all",month=t,model=m,recipe="hard_matched")
            rows.append((label(t),model(m),pair(b,"f1"),pair(a,"f1"),*[f"{100*(av(a,k)-av(b,k)):+.2f}" for k in ("p13","r13","p18","r18")]))
    put(tab(["표본","모델","동일 설정 무작위 일반 %","어려운 음성 일반 %","Drive P Δ","Drive R Δ","IMASDK P Δ","IMASDK R Δ"],rows))
    rows=[]
    for m in MODELS:
        for scope in ("old","expanded"):
            for f in ("q","packet"):
                a=sub(second,scope="all",month="202505",model=m,recipe=f"{scope}_{f}_fixed0.25")
                rows.append((model(m),"52,061" if scope=="old" else "240,017","점수" if f=="q" else "점수+패킷",pair(a,"f1"),pair(a,"balanced"),*[f"{100*av(a,k):.2f}" for k in ("p13","r13","p18","r18")]))
    put("다음은 후처리 강도 1, 사전빈도 강도 0.25로 4개 조건을 동일하게 고정한 5월 표다. 확대할 때 학습량과 과거 월 다양성이 함께 변했고, 패킷 특징을 더하면 첫 층 파라미터 수도 증가한다.")
    put(tab(["모델","적합 행 수","입력","일반 %","균등 %","Drive P","Drive R","IMASDK P","IMASDK R"],rows))
    rows=[]
    for m in MODELS:
        for t in ("google-drive","google-imasdk"):
            for name in ("raw_multiclass_margin","primary_macro_margin","hard_binary_specialist","random_binary_specialist"):
                a=sub(auc,model=m,month="202505",target=t,score=name)
                rows.append((model(m),t,name,*[f"{100*av(a,k):.2f}" for k in ("ap","auc","precision","recall")]))
    put("아래 5월 XS 이진 순위 분석에서 AP는 평균정밀도다. 오른쪽 2열에서는 5월 정답을 사후에 사용해 기준 모델이 실제로 맞힌 양성 수를 포함하는 가장 높은 점수 문턱을 계산했다. 이 두 열은 문턱과 순위 개선을 구분하는 설명용이다. 두 서비스 문턱을 동시에 적용한 배포 성능으로 사용할 수 없다.")
    put(tab(["모델","표적","점수 순위","AP %","ROC-AUC %","원 재현율에서 P %","실현 R %"],rows))
    put("## 5. 실제 크기·속도와 해석 범위")
    rows=[]
    for m in MODELS:
        for p,k in (("primary","raw"),("primary","macro"),("primary","hard"),("bounded","protected")):
            z=sub(size,model=m,phase=p,policy=k);x=sub(lat,model=m,phase=p,policy=k,batch=1);v=sub(lat,model=m,phase=p,policy=k,batch=64)
            rows.append((model(m),p+" "+k,f"{av(z,'total_active_numeric_bytes')/1e6:.4f}",f"{av(z,'add_numeric_bytes'):.0f}",f"{av(x,'median_batch_ms'):.3f}",f"{av(v,'median_us_flow'):.1f}"))
    put(tab(["모델","정책","활성 수치 MB","보정 추가 B","배치1 중앙 ms/건","배치64 중앙 μs/건"],rows))
    put("macOS arm64 CPU 1스레드, 같은 256개 3월 사례에서 정책 순서를 섞었다. 배치 1은 120회, 배치 64는 20회 측정했다. 표는 시드별 중앙값의 두 시드 평균이다. 다른 작업이 동시 실행 중이었다. 활성 숫자 배열의 크기는 모델 파라미터, 버퍼, 트리 노드 합계로 프레임워크 및 프로세스 메모리와 구분한다. 1차 일반 정책의 추가 500개 수치 중 420개는 선형층 가중치·편향이다. hard는 별도 220개 트리가 필요하다. 교사와 학생에서 같은 정책을 비교해야 한다.")
    ratios=[]
    for seed in (301,302):
        def get(rs,model,**kwargs):
            return sub(rs,seed=seed,model=model,phase="primary",policy="macro",**kwargs)[0]
        t,s=get(size,"teacher"),get(size,"prefix3")
        neural=(float(t["active_parameters"])+420)/(float(s["active_parameters"])+420)
        mem=float(t["total_active_numeric_bytes"])/float(s["total_active_numeric_bytes"])
        speed=[]
        for n in (1,64):
            t,s=get(lat,"teacher",batch=n),get(lat,"prefix3",batch=n)
            speed.append(float(t["median_batch_ms"])/float(s["median_batch_ms"]))
        ratios.append((seed,f"{neural:.2f}배",f"{mem:.2f}배",*[f"{v:.2f}배" for v in speed]))
    put(tab(["1차 일반 우선의 교사 대비 학생","학습 파라미터 비율","활성 수치 용량 비율","배치1 속도 비율","배치64 속도 비율"],ratios))
    put("두 시드 모두 3개 확인 표본에서 일반 Macro-F1의 절대 교사 격차가 2%p 이내였다. 5배는 학습 파라미터와 활성 수치 용량에서 두 시드 모두 넘겼다. 배치 1의 처리속도는 두 시드 모두 5배에 못 미쳤고 배치 64에서도 한 시드만 넘겼다. 원래 4천 건 중간발표 모델에 이 수치를 이전할 수 없다.")
    a=json.loads((HERE/"test_audit.json").read_text());b=json.loads((B/"test_audit.json").read_text())
    put(tab(["표본","원 행 수","1차 엄격","2차 엄격","2차·팀 공통 제외"],[(label(t),a[t]["n"],a[t]["kept"],b[t]["kept"],b[t]["strict_shared"]) for t in TEST]))
    put("엄격 결과는 개발·학습과 ID 또는 표준 패킷 내용이 겹치거나 평가 안에서 반복된 행을 제외했다. 2차는 추가 월 표집 후보까지 제외한다. 5월 S 65,270행은 서비스별 뽑힐 확률이 달라 가중치의 합 약 634,288로 모집단 구성을 복원했다. 두 XS와 S 사이의 직접 ID/패킷 중복도 확인했다. 같은 망·달의 새 표본과 새 기관 일반화는 구분한다. 날짜 2,000회 짝지은 부트스트랩은 해당 월 날짜의 변동을 다루며 시드 둘의 모집단이나 다른 망의 불확실성을 다루지 못한다. 4천 건 중간발표 설정과 후속 확장 설정의 데이터 예산도 다르다. 이 실험만으로 지식증류의 인과 효과나 전체 53종 최고 성능을 증명할 수 없다.")
    put("점수 선형 보정, 혼동행렬 기반 결정, 데이터 분포 전제에 대한 참고 문헌이다. 논문의 통계적 보장을 이 고정 반복 실험에 추가 적용하지 않았다. [다중클래스 보정](https://proceedings.neurips.cc/paper/2019/hash/8ca01ea920679a0fe3728441494041b9-Abstract.html) · [혼동행렬 기반 결정](https://proceedings.mlr.press/v37/narasimhanb15.html) · [라벨 분포 변화 전제](https://proceedings.mlr.press/v80/lipton18a.html)")
    put("각 단계 PROTOCOL.md, fit_design.json, selection.lock.json은 설정·시점을 기록한다. march_all_candidates.csv, bounded/march_dec_all.csv, negative_sampling.csv는 기각 후보와 사용 음성 수를 포함한다. 두 단계의 seed_metrics.csv 및 service_metrics.csv에 20종·각 시드·월·정책·실제 TP/FP/FN이 들어 있다. confirmed는 행 순서 예측 및 날짜 혼동행렬, paired_day_intervals.csv와 paired_teacher_gaps.csv는 불확실성, target_changes.csv와 target_origins.csv는 새로 복구/거부한 원래 서비스의 수, packet_signatures.csv는 흐름 특성 분위수다. retrospective_rank.csv는 사후 순위, serving_cost.csv와 serving_latency.csv는 실행 비용, verification.json은 재산출 검산 기록이다.")
    (HERE/"RESULTS.md").write_text("\n\n".join(text)+"\n")
if __name__=="__main__":main()

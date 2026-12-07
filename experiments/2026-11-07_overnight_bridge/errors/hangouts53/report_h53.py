"""Create the Hangouts briefing from locked output and review calculations."""
from hcore import *
def read(f):return list(csv.DictReader((HERE/f).open()))
def sub(rs,**kw):return [r for r in rs if all(r[k]==str(v) for k,v in kw.items())]
def mean(rs,k):return float(np.mean([float(a[k]) for a in rs]))
def pair(rs,k,dig=2,mult=100):return "/".join(f"{mult*float(a[k]):.{dig}f}" for a in sorted(rs,key=lambda r:r["seed"]))
def tb(h,rs):return "\n".join(["| "+" | ".join(h)+" |","| "+" | ".join(["---"]*len(h))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rs]])
def mn(m):return "결합 교사" if m==MODELS[0] else "대형 패턴 학생"
def pname(pop):return {"xs_202504":"4월 XS","xs_202505":"5월 XS","fresh_s_may":"5월 별도 S"}[pop]
def go():
    met=read("metrics.csv");src=read("origins.csv");changes=read("changes.csv");cond=read("constraint_counts.csv")
    shape=read("shape_overlap.csv");rank=read("routed_pair_rank.csv");cost=read("deployment_checks.csv")
    doc=[];put=doc.append
    put("# 강한 53종 교사·대형 학생에서 Hangouts 오탐을 줄일 수 있었나")
    put("두 모델 모두 기존 Hangouts 경보를 유지하기로 했다. 새 방법 두 개가 9·11월에서 재현율 보존과 정밀도 증가·오탐 감소를 동시에 통과하지 못했다. 아래에는 두 고정 대조의 4·5월 실적도 포함한다. 이 대조의 시험 결과로 채택 여부를 번복하지 않았다.")
    put("## 비교 기준과 학습")
    put("기존 교사는 3월까지 학습한 30패킷 교사와 CAPE를 85 대 15의 로그확률로 결합한 모델이다. 학생은 기존 student447에 패킷 패턴 헤드를 붙인 보관 모델이다. 각자 자신의 점수 53개와 같은 첫 30개 패킷만 쓴다. 양 시드 501/502에 동일한 베이스 계열과 선택 규칙을 적용했다. 기본 운영 판단은 앞서 동결한 frequency strict를 사용한다. 이 규칙은 원 argmax의 Hangouts 호출을 전부 그대로 보존하고 나머지 52종만 재정렬한다. 따라서 경보 자체는 원 argmax와 같고 전체 일반·균등 F1은 달라질 수 있다. 원 argmax를 그대로 썼을 때도 따로 저장했다.")
    put("학습은 2024년 6·7·8·10·12월과 2025년 1·2월 확장 자료로 제한했다. Hangouts·Google 웹·Google 배경·YouTube·그 외 5개 그룹에서 월별 최대 1,800건씩 뽑고 나머지 서비스에서 특정 서비스가 독점하지 않도록 배분했다. 시드별 총 61,944건 중 49,526/49,620건으로 전문가를 적합했고 ID 해시로 분리한 12,418/12,324건에서 문턱 환산을 정했다. 같은 시드의 두 방법은 같은 행·라벨을 사용한다. 부모 모델이 학습에 쓴 3월 19,597건(그중 실제 Hangouts 72건)은 검증으로 재사용하지 않았다.")
    put("방법 A(뒤쪽 증거)는 앞 10개만 보는 5그룹 트리와, 뒤 20개 및 앞·뒤 상대 통계를 보는 5그룹 트리를 별도로 학습했다. 후보 Hangouts와 원 모델 최고 비-H 경쟁 그룹에 대한 로그확률 차이에서, 뒤쪽이 얼마나 추가로 H를 지지하는지 계산한다. 방법 B(최근접)는 5개씩 나눈 크기·방향·시간과 위치별 방향이 붙은 크기로 78차원 패킷 특징을 만든다. 각 그룹의 대표 2,400건에서 가까운 다섯 사례의 평균거리를 비교한다. 다음 패킷, 전체 흐름의 지속시간, 주소, 실제 서비스 라벨은 추론 입력에 사용하지 않는다.")
    put("두 방법 모두 H 근처인 흐름에서만 전문가를 실행한다. 기존 H는 전문가 점수가 충분히 낮을 때만 거부하고, H가 아니었던 행은 원래 H와 경쟁자 점수가 충분히 가까우면서 전문가 점수가 높을 때만 복구한다. 이미 H 점수 차이가 큰 행은 보존한다. 각 방법 312개 설정에서 한쪽 변경만 하는 대조도 포함했다. 9·11월 원 검증 22,189/22,257건과, 기존 표본에 없던 같은 원천의 H 및 세 경쟁자 36,107/35,888건으로 검증했다. 도전 자료는 4종만 뽑았으므로 이 자료의 수치를 53종 모집단 성능으로 해석하지 않는다.")
    rows=[]
    for m in MODELS:
        for kind in ("suffix","retrieval"):
            a=sub(cond,model=m,kind=kind)
            get=lambda s:next(r["remaining"] for r in a if r["stage"]==s)
            rows.append((mn(m),kind,*[get(s) for s in ("enumerated","official_recall","also_official_P_FP","also_both_seed_gain","also_global_budget","also_new_challenge_recall","also_new_three_source_FP")]))
    put(tb(["모델","방법","시도","원검증 R 지킴","또 P·FP 지킴","두 시드 실제 이득","전체 F1 제약","도전 R","도전 3출처 FP"],rows))
    put("표는 왼쪽부터 누적 제약이다. 일반·서비스 균등 F1 하락 허용폭은 0.05%p였고, 별도 강화 기준은 하락 0 및 세 출처 각각 FP 비증가를 요구했다. 잠근 보호 후보가 없어 보조 전문가의 실제 배포 추가 크기와 지연은 0이다. 고정 메커니즘을 일부러 켜는 경우에는 뒤쪽 증거 약 1.20MB 또는 최근접 약 2.25MB의 추론 파일이 각각 추가된다.")
    put("대형 학생의 뒤쪽 증거 설정 하나는 원 9·11월에서 각 시드·월의 실제 H TP 수를 유지하며 오탐을 1~4행 줄였다. 표본을 확장하자 네 셀에서 실제 FP는 32~41행 줄었지만, 9월 시드 502에서 H 2행, 11월 시드 501에서 H 1행을 더 놓쳤다. 같은 개발월 안에서도 증거가 뒤집혀 채택할 수 없었다. 해당 설정을 사후에 시험월 후보로 추가하지 않았다. 세부 변화는 development_near_miss.csv에 있다.")
    put("## 보호 결정을 확인한 표본")
    rows=[]
    for pop in POPS:
        for m in MODELS:
            a=sub(met,population=pop,model=m,context="frequency_strict",policy="raw")
            rows.append((pname(pop),mn(m),a[0]["n"],a[0]["raw_true"],pair(a,"raw_tp",0,1),pair(a,"raw_fp",0,1),
                         pair(a,"p"),pair(a,"r"),pair(a,"f1"),pair(a,"uniform")))
    put(tb(["표본","기본 모델","표본행","실제 H 행","실제 TP","실제 FP","가중 P %","가중 R %","일반 F1 %","균등 F1 %"],rows))
    put("시드별 값은 501/502다. 표의 TP·FP는 실제 뽑은 흐름 수, P·R·전체 점수는 역표집확률을 이용한 모집단 추정치다. 행 수에서 정밀도를 직접 계산하면 서비스별 표집 비율 차이 때문에 다른 값이 나온다. 두 시드는 같은 평가 흐름을 보았다.")
    rows=[]
    for pop in POPS:
        for m in MODELS:
            for name in ("suffix_fixed","retrieval_fixed"):
                a=sub(met,population=pop,model=m,context="frequency_strict",policy=name)
                z=sub(met,population=pop,model=m,context="frequency_strict",policy="raw")
                rows.append((pname(pop),mn(m),name,pair(a,"raw_tp",0,1),pair(a,"raw_fp",0,1),pair(a,"p"),pair(a,"r"),
                            f"{100*(mean(a,'f1')-mean(z,'f1')):+.3f}",f"{100*(mean(a,'uniform')-mean(z,'uniform')):+.3f}"))
    put(tb(["표본","모델","기각한 고정 대조","실제 TP","실제 FP","가중 P %","가중 R %","일반 Δ%p 평균","균등 Δ%p 평균"],rows))
    put("## Google 웹·배경·YouTube가 차지하는 몫")
    rows=[]
    for pop in POPS:
        for m in MODELS:
            vals=sub(src,population=pop,context="frequency_strict",model=m,policy="raw")
            fps=[v for v in vals if v["source"]!="google-hangouts"];tot=sum(float(v["to_H_mass"]) for v in fps)
            fields=[]
            for t in RIVALS:
                part=sub(fps,source=p.core.CLASSES[t])
                c=sum(float(v["to_H_mass"]) for v in part)
                nt=sum(float(v["source_weight"]) for v in part)
                fields.append((100*c/max(tot,1e-15),100000*c/max(nt,1e-15)))
            rows.append((pname(pop),mn(m),f"{sum(v[0] for v in fields):.1f}%",*[f"{w:.1f}% ({r:.1f})" for w,r in fields]))
    put(tb(["표본","모델","3출처 FP 구성비","웹 구성비 (출처10만당)","배경 구성비 (출처10만당)","YouTube 구성비 (출처10만당)"],rows))
    put("두 시드의 가중 오탐 질량을 더해 구성비와 출처 내 10만 건당 오탐률을 따로 냈다. 과거의 약 75%라는 수치는 특정 모델과 평가 모집단에서 세 출처가 차지했던 비율이다. 모델·월이 바뀌면 표처럼 달라진다.")
    rows=[]
    for m in MODELS:
        for g in ("H_true_alarm","FP_google-www","FP_google-background","FP_youtube"):
            a=sub(shape,tag="xs_202505",model=m,group=g)
            if not a:continue
            rows.append((mn(m),g,"/".join(v["n"] for v in sorted(a,key=lambda t:t["seed"])),
                         *[pair(a,k,1,1) for k in ("length_med","suffix_n_med","suffix_big_med","prefix_small_med","base_H_log_margin_med")]))
    put(tb(["5월 XS 기본모델","실제 그룹","관측 행","패킷수 중앙","11~30번째 유효수","뒤 큰 패킷수","앞 작은 패킷수","원 H 로그점수 차 중앙"],rows))
    put("큰 패킷은 1,200바이트 이상, 작은 패킷은 160바이트 이하다. 통계가 비슷하거나 구간이 겹치는지 판단할 수 있도록 shape_overlap.csv에 25/50/75 분위수를 저장했다. 작은 FP 표본 셀에서 중앙값 하나로 프로토콜이나 사용자 행동을 특정할 수 없다. 특정 서비스에서 발생한 진짜 암호화 요청 내용은 이 입력으로 확인되지 않는다.")
    put("WHY_HANGOUTS.md에 같은 4·5월 행에서 확인한 첫 방향·첫 바이트·관찰 길이·도착 간격, 실제 서비스 빈도와 조건부 오탐률을 분리한 추가 표가 있다.")
    put("## 재현성과 한계")
    put("학습 전 training_lock.json, 개발 채점 전 selection_design.json, 확인 전 selection.lock.json로 단계를 나눴다. 이후 4월·5월 XS strict, 기존 5월 S에서 확인했다. 이 시기들은 프로젝트에서 앞서 본 표본이다. 9·11월 역시 베이스가 과거 선택에 쓴 월이다. 비공개 4월 S 사용 여부와 새 기관 검증은 전체 연구의 별도 보관 절차에서 다룬다. 평가 단위는 날짜를 함께 뽑은 1,500회 짝지은 부트스트랩이고, 모델 시드 둘이나 다른 기관의 변동 전체를 나타내지 않는다. 이 결론은 주어진 제약과 후보군에서 보호를 재현하지 못했다는 뜻이며, 모든 모델에서 불가능하다는 보장이 아니다.")
    put("metrics.csv에 가중·실제 TP/FP와 전체 F1, origins.csv에 53종별 H로 향한 수, changes.csv에 지킨·거부한·복구한 양성/오탐, intervals.csv에 날짜 구간, services.csv에 각 클래스 P/R/F1이 있다. constraint_counts.csv는 어떤 제약에서 남는 후보 수가 얼마나 줄었는지 보여준다. routed_pair_rank.csv는 베이스 H 점수가 가까운 행에 한정한 표적 대 경쟁자의 순위 분석이다. serve_h53.FrozenHangoutsRule.from_scores(q, X)로 같은 규칙을 쓸 수 있다. deployment_checks.csv에서 실제로 바뀔 수 있는 모든 흐름과 일반 행의 무작위가 아닌 고정 간격 표본에 대한 배포 API 출력, sklearn 가중 F1을 확인했다.")
    (HERE/"RESULTS.md").write_text("\n\n".join(doc)+"\n")
if __name__=="__main__":go()

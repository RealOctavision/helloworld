"""Predeclared primary, every seed and each matched contrast from frozen archives."""
import csv,json
from datetime import datetime,timezone
from compress import HERE,SEEDS,ARMS,PAIR,KEY,q,m,torch,np,TEACHER_COMPONENTS,build
from assess_compact import POPS
def read(p):return list(csv.DictReader(p.open()))
def sub(rs,**kw):return [r for r in rs if all(r[k]==str(v) for k,v in kw.items())]
def pc(row,k):return 100*float(row[k])
def fm(a):return f"{a:.2f}"
def arr(rows,k,scale=100):return "/".join(f"{scale*float(r[k]):.2f}" for r in sorted(rows,key=lambda a:int(a["seed"])))
def tbl(header,rows):return "\n".join(["| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |",*["| "+" | ".join(map(str,r))+" |" for r in rows]])
def popn(pop):return {"202504":"4월 XS","202505":"5월 XS","S_May":"5월 S 별도","S_April":"새 4월 S"}[pop]
def main():
    present=[p for p in POPS if (HERE/f"{p}_verification.json").exists()]
    assert present
    metrics=[r for p in present for r in read(HERE/f"{p}_metrics.csv")]
    ci=[r for p in present for r in read(HERE/f"{p}_intervals.csv")]
    doc=[]
    put=doc.append
    put("# Q1 16,000건에서 독립 교사 5개와 5배 압축 학생의 맞대결")
    put("혼합20에서 각 시드의 훈련 흐름 16,000건(서비스당 800건)으로 각각 적합한 교사와, 그 교사에 대응하는 학생을 같은 흐름에서 평가했다. 시드는 301–305다. 다섯 최적화·표집 실험이지만 같은 공개 사전학습과 원천망을 공유하며, 303–305의 표집 후보 은행은 301과 같다. 다섯 외부기관 재현이라는 해석과 구별한다.")
    put("## 질문과 판정 기준")
    put("학습 파라미터를 교사 대비 5분의 1 이하로 줄이면서 서비스별 F1을 평균한 일반 Macro-F1이 교사와 2%p 이내인지를 본다. 원래 3블록 학생이 이미 적응 가중치를 받았을 때, 증류의 추가 효과와 구조 압축의 영향도 분리한다. 운용 빈도를 보정한 서비스 균등 Macro-F1은 같은 모델에서 따로 확인한다. 먼저 각 시드의 점 차이와 목표 통과 수를 적고, 2,000회 같은 날짜를 함께 재표집한 구간으로 판단의 흔들림을 보인다.")
    put("교사는 적응 신경망 695,593개, 별도 공용 인코더 686,613개, 중간 특징 분류층 582,804개를 실제 사용해 합계 1,965,010개다. 자주 빠지는 공용 인코더나 분류층을 빼지 않았다. 기존 3블록 443,528개는 4.43배다. 2블록 227,592개는 8.63배다. 사전에 주 모델로 지정한 rank72 3블록 391,304개는 5.02배다. 비선형 함수를 사이에 넣지 않고 마지막 잔차 1×1 사영의 384×256 행렬을 256→72→384 두 인수로 나타냈다.")
    put("## 주 결과")
    rows=[]
    for pop in present:
        t=sub(metrics,population=pop,subset="all",arm="teacher");s=sub(metrics,population=pop,subset="all",arm="rank72_KD")
        rows.append((popn(pop),s[0]["n"],arr(t,"natural"),arr(s,"natural"),arr(s,"gap_natural"),
                     f'{sum(int(r["gap_abs_and_param_natural"]) for r in s)}/5',f'{sum(int(r["gap_abs_and_param_uniform"]) for r in s)}/5'))
    put(tbl(["표본","실제 행","교사 일반 %, 301→305","rank72 KD 일반 %","교사−학생 %p","일반 2%p·5배","균등 2%p·5배"],rows))
    rows=[]
    for pop in present:
        for arm in ("full_CE","full_KD","prefix2_CE","prefix2_KD","rank72_CE","rank72_KD","rank72_direct"):
            s=sub(metrics,population=pop,subset="all",arm=arm)
            rows.append((popn(pop),arm,f'{np.mean([pc(r,"natural") for r in s]):.2f}',f'{np.mean([pc(r,"uniform") for r in s]):.2f}',
                         arr(s,"gap_natural"),f'{sum(int(r["gap_abs_and_param_natural"]) for r in s)}/5'))
    put(tbl(["표본","학생","일반 평균 %","균등 평균 %","교사−학생 일반 %p, 301→305","절대 2%p 및 5배"],rows))
    put("서비스별 최종 F1은 개별 CSV에 전부 기록했다. 5월 S와 새 4월 S는 서비스별 표집률이 다르므로 모집단 빈도로 환산한 가중치를 사용한다. XS의 팀 공통 제외 마스크와 각 서비스의 실제 양성·TP·FP·FN도 함께 보관했다.")
    rows=[]
    for pop in present:
        for child,ref in (("rank72_KD","teacher"),("rank72_KD","rank72_CE"),("prefix2_KD","prefix2_CE"),("rank72_direct","full_KD"),("rank72_KD","rank72_direct")):
            cells=sub(ci,population=pop,subset="all",candidate=child,reference=ref,metric="natural")
            a=next(r for r in cells if r["seed"]=="mean_of_five_shared_days");others=[r for r in cells if r is not a]
            rows.append((popn(pop),child+" − "+ref,arr(others,"delta"),fm(pc(a,"delta")),f'[{fm(pc(a,"ci_low"))}, {fm(pc(a,"ci_high"))}]'))
    put(tbl(["표본","자연 F1 대조","차이 %p, 301→305","5시드 평균","동일 날짜 95% 구간"],rows))
    put("## 어떤 가중치를 언제 바꿨나")
    put("두 구조는 자기 시드에 대응하는 적응 교사의 인코더 가중치에서 시작한다. 구조 안에서 CE와 KD의 읽기층·입력 순서·증강 난수·원래 교사 목표확률·optimizer·encoder BN 평가 모드·읽기층 dropout을 일치시켰다. 증류는 같은 정답 CE 60%와 온도 1에서 자기 이중 교사 출력에 맞추는 KL 40%다. CE만 쓰는 군도 같은 112개 배치/1,700회 학습이었다. 단일 교사 soft target도 정합성 검사를 위해 해시를 계산했지만 여기의 증류 학습은 dual target만 쓴다.")
    put("direct는 이미 적합된 원 3블록 KD 학생에서 마지막 사영만 rank72로 한 번 분해하고 추가 최적화한 적이 없는 대조다. 같은 시드의 full_KD와 direct 차이는 그 완성 가중치의 해당 층 사후 압축 효과다. rank72_CE 대비 rank72_KD 차이는 동일한 압축 구조를 적응 교사에서 다시 학습할 때의 증류 효과다. rank72_KD와 direct 사이에는 출발 가중치와 학습 과정이 모두 달라진다. 시험 점수로 모델이나 랭크를 선택하지 않았다.")
    s=[]
    for seed in SEEDS:
        f=HERE/f"s{seed}";a=q.read(f/"rank72_KD.json");b=q.read(f/"rank72_direct.json")
        s.append((seed,f'{100*a["svd"]["retained_frobenius_energy"]:.2f}%',f'{100*b["svd"]["retained_frobenius_energy"]:.2f}%'))
    put(tbl(["시드","적응 교사 사영에서 보존한 에너지","완성 KD 학생 사영에서 보존한 에너지"],s))
    put("에너지는 특잇값 제곱합 보존율이다. 마지막 점수나 정확도 보존율이 아니므로 실제 확인 결과와 따로 읽어야 한다.")
    if (HERE/"latency.csv").exists():
        rows=[];lat=read(HERE/"latency.csv");state=read(HERE/"active_state.csv")
        for arm in ("teacher","full_KD","rank72_KD","prefix2_KD"):
            ss=sub(state,arm=arm);one=sub(lat,arm=arm,batch=1);many=sub(lat,arm=arm,batch=64)
            rows.append((arm,ss[0]["params"],f'{np.mean([float(v["active_bytes"]) for v in ss])/1e6:.2f}',arr(one,"teacher_over_student",1),arr(many,"teacher_over_student",1)))
        put(tbl(["모델","파라미터","활성 수치 MB","배치1 교사 대비 속도, 5시드","배치64 속도"],rows))
        put("속도는 canonical 입력부터 실제 점수와 라벨까지, CPU 1스레드에서 동일 사례를 섞은 순서로 재고 디스크 로딩을 제외했다. 다른 프로세스 부하가 있던 한 기기 결과다. 파라미터 5배 축소와 단일 흐름 속도 5배는 다른 결과다.")
    put("## 검증 기록")
    put("design_lock.json은 초기 목적·구조·훈련 스크립트와 상위 데이터/모델 출처, weights_lock.json은 다섯 시드의 20개 학습·5개 직접 압축 산출물 해시를 연결한다. 각 sNNN의 팔별 JSON에 배치/증강·교사목표·원 데이터·초기 읽기층 해시가 있다. 각 월_metrics.csv, _services.csv, _intervals.csv 및 predictions/의 ID 순서 원 예측을 확인할 수 있다. 새 4월 S는 review/final_family_lock.json에서 전체 후보군이 봉인된 뒤만 접근하도록 검사한다. 월 내 부트스트랩 구간은 이 다섯 시드와 관찰한 날짜에서의 변동이며 새로운 기관·기기를 대표하는 신뢰구간은 아니다.")
    target=HERE/("RESULTS.md" if "S_April" in present else "INTERIM.md")
    target.write_text("\n\n".join(doc)+"\n")
if __name__=="__main__":main()

"""Explain the two fixed arms in Korean, separately from the earlier main result."""
import csv
import fit_recovery as fit
from fit_recovery import HERE,COMPACT,c,np,q
from report_compact import sub,tbl,arr,popn
from assess_compact import POPS
def rd(p):return list(csv.DictReader(p.open()))
def main():
    pops=[p for p in POPS if (HERE/f"{p}_verification.json").exists()]
    assert pops
    st=[v for p in pops for v in rd(HERE/f"{p}_metrics.csv")]
    ci=[v for p in pops for v in rd(HERE/f"{p}_intervals.csv")]
    d=[];put=d.append
    put("# 같은 5배 압축 구조에 800회 회복 학습을 추가하면 어떤 차이가 생기는가")
    put("혼합20에서 처음부터 rank72로 학습한 학생은 기존 5월 S에서 교사와 절대 2%p 이내인 시드가 4/5였고, 큰 학생을 마지막에 같은 크기로 압축하면 0/5였다. 여기서 생긴 사후 가설은 완성 학생을 압축한 뒤 가중치를 다시 학습하면 손실을 회복하는가이다. 전체 연구의 주대표는 기존 rank72_KD(1,700회)다. 이 후속 분석의 주 가설만 direct_recovery로 정했다. 평가 성적으로 두 팔을 선택하지 않았다.")
    put("## 두 경로와 비교군")
    put("direct_recovery는 원 3블록 443,528개로 1,700회 KD → 마지막 잔차 사영을 rank72로 SVD → 압축 상태에서 800회 KD다. trained_recovery는 처음부터 rank72 391,304개로 1,700회 KD → 같은 구조에서 동일한 800회 KD다. 각 시드의 서로 다른 이중 교사(활성 파라미터 1,965,010개)에 대응한다. 최종 두 학생 모두 교사 대비 5.02배 압축이다. 추가 800회의 표집·증강·dropout 난수와 교사 확률·BN 상태 정책은 쌍으로 맞췄고 AdamW 상태를 두 팔 모두 초기화했다. 같은 16,000개 라벨을 재사용해 112개씩 1,700+800회, 표본 제시 280,000회다. 원 1,700회 중 큰 구조를 사용한 direct의 총 학습 연산은 더 크다.")
    names={"teacher":"대응 교사","full_KD":"원 3블록 KD","rank72_direct":"직접 압축","rank72_KD":"원 주대표 rank72 KD","direct_recovery":"직접 압축+800회","trained_recovery":"rank72 KD+800회"}
    rows=[]
    for p in pops:
        for arm,label in names.items():
            s=sub(st,population=p,subset="all",arm=arm)
            vals=[float(r["natural"])*100 for r in s];uv=np.mean([float(r["uniform"])*100 for r in s])
            rows.append((popn(p),label,f"{np.mean(vals):.2f}",arr(s,"natural"),f"{uv:.2f}",arr(s,"gap_natural"),
                         f'{sum(int(r["natural_abs"]) for r in s)}/5',f'{sum(int(r["uniform_abs"]) for r in s)}/5'))
    put(tbl(["평가","모델","일반 평균 %","일반 301→305 %","서비스 균등 평균 %","교사−학생 일반 %p","일반 2%p·5배","균등 2%p·5배"],rows))
    cn={"direct_gain":"직접 압축의 회복 전후","trained_gain":"원 rank72 KD의 회복 전후","equal_compute":"직접 압축+회복 − 원 rank72 KD+회복","direct_vs_main":"직접 압축+회복 − 원 주대표","gain_interaction":"두 경로의 회복량 차이","direct_vs_teacher":"직접 압축+회복 − 교사","trained_vs_teacher":"원 rank72 KD+회복 − 교사"}
    rows=[]
    for p in pops:
        for k,n in cn.items():
            s=sub(ci,population=p,subset="all",contrast=k,metric="natural")
            mean=next(r for r in s if r["seed"]=="mean_of_five_shared_days")
            rows.append((popn(p),n,arr([r for r in s if r is not mean],"delta"),f'{100*float(mean["delta"]):.2f}',
                         f'[{100*float(mean["ci_low"]):.2f}, {100*float(mean["ci_high"]):.2f}]'))
    put(tbl(["평가","동일 흐름 대조","시드별 차이 %p","평균 %p","날짜 짝지은 95% 구간"],rows))
    put("서비스별 원건수와 가중 정밀도·재현율·F1은 월별 services.csv, 팀과 공통 중복제거 및 전체 평가와 가중 성적은 metrics.csv, 날짜별 2,000회 재표집 대조는 intervals.csv에 있다. 자연 Macro-F1은 실제 서비스 빈도를 유지한 후 서비스별 F1을 평균하고, 서비스 균등 지표는 참 서비스 빈도까지 동일하게 환산한 뒤 평균한다. S 데이터는 서비스별 표집률을 먼저 되돌린다. 2%p 통과는 각 대응 교사에 대한 양측 절대 점차와 파라미터 수로 판정했다.")
    put("5월 S는 가설을 제기할 때 본 표본이다. 과거 XS 4·5월 또한 앞선 실험에서 사용했다. 신규 4월 S는 이 10개 가중치와 전체 후보 해시를 봉인하고 예측한 동일 출처의 보류 표본이며 외부기관 신규 월을 대신하지 않는다. 날짜 재표집 구간은 이 다섯 피험 시드와 관측 날짜에 대한 불확실성이다. 분해 순서의 차이에는 첫 단계 모델 크기와 그 단계에서 찾은 가중치가 함께 포함된다.")
    for p in pops:
        a=sub(st,population=p,subset="all",arm="direct_recovery");b=sub(st,population=p,subset="all",arm="trained_recovery")
        up=sub(ci,population=p,subset="all",seed="mean_of_five_shared_days",contrast="direct_gain",metric="natural")[0]
        equiv=sub(ci,population=p,subset="all",seed="mean_of_five_shared_days",contrast="equal_compute",metric="natural")[0]
        put(f'{popn(p)}에서 직접 압축의 회복은 추가 적합 전 대비 평균 {100*float(up["delta"]):+.2f}%p, 두 경로 모두 같은 추가 800회 후의 차이는 직접 압축 경로 기준 평균 {100*float(equiv["delta"]):+.2f}%p였다. 교사와 2%p·5배를 동시 충족한 시드는 각각 {sum(int(r["natural_abs"]) for r in a)}/5와 {sum(int(r["natural_abs"]) for r in b)}/5였다.')
    dest=HERE/("RESULTS.md" if "S_April" in pops else "INTERIM.md")
    dest.write_text("\n\n".join(d)+"\n")
if __name__=="__main__":main()

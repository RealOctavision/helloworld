"""Create the Korean result record from the locked prediction and benchmark tables."""
import csv
import json
from pathlib import Path
from statistics import mean

HERE=Path(__file__).resolve().parent


def read(name):
    with (HERE/name).open(newline="") as f: return list(csv.DictReader(f))


def run():
    groups=read("summary.csv")
    kpis=read("school_kpi.csv")
    effects=read("paired.csv")
    costs=read("cost.csv")
    sel=read("selected_checkpoints.csv")
    repro=json.loads((HERE/"reproducibility.json").read_text())
    checks=json.loads((HERE/"verification.json").read_text())
    replay=read("replay.csv")
    lines=["# 교사 심층 구조를 보존한 4,000건 학생 압축 결과",
           "",
           "원 A/B/C 실험이 학교 목표를 놓친 사실을 확인한 뒤 추가한 탐색이다. 새 압축 학생 15개의 랭크·학습법·후보는 4·5월 예측 전에 고정했고, 모든 2월 선택 체크포인트를 잠근 뒤 새 모델의 4·5월 예측을 계산했다. A/B/C의 본 실험과 이 실험이 같은 평가월을 사용했다. 재학습에 필요한 추가 라벨은 없지만, 학생은 공개 사전학습을 거친 동일 시드의 4천 건 M2 교사 가중치와 내부 출력을 물려받는다.",
           "", "## 5개 시드 평가", "",
           "학교 원분포의 일반 Macro-F1, % 단위. 동시 목표는 동일 시드의 M2보다 2%p 이내이면서 배포 학생의 학습 파라미터 수를 5배 이상 줄이는 것이다. 4월이 원래 지정된 월이며 5월은 추가 시간 확인이다.",
           "", "| 모델 | 4월 | 5월 | 4월 교사와 격차 | 5월 교사와 격차 | 4월 동시 통과 | 5월 동시 통과 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    def grp(arm, month, split="school_full"):
        return next(r for r in groups if (r["arm"],r["month"],r["split"])==(arm,month,split))
    def val(arm,m,split="school_full"): return float(grp(arm,m,split)["natural_f1_mean_pct"])
    def kp(arm,m,split="school_full"):
        return [r for r in kpis if (r["arm"],r["month"],r["split"])==(arm,m,split)]
    months=("202504","202505")
    for arm,name in (("M2","원 M2 교사"),("D0","교사 근사 후 보정만 (D0)"),("D_CE","동일 초기값 + 정답 학습 (D_CE)"),("D_KD","동일 초기값 + 정답·증류 (D_KD, 지정 후보)")):
        vals=[val(arm,m) for m in months]
        gap=[val("M2",m)-v for m,v in zip(months,vals)]
        num=[sum(r["joint_pass"]=="True" for r in kp(arm,m)) for m in months]
        row=[name, *(f"{x:.2f}" for x in vals), *(f"{x:.2f}%p" for x in gap), *(f"{x}/5" if arm!="M2" else "—" for x in num)]
        lines.append("| "+" | ".join(row)+" |")
    lines += ["", "4월·5월 격차는 교사 F1에서 학생 F1을 뺀 값이다. 아래는 지정 후보 D_KD의 시드별 결과다.", "",
              "|시드|파라미터 수|축소 배수|4월 학생 F1|4월 격차|5월 학생 F1|5월 격차|두 달 모두 통과|",
              "|---:|---:|---:|---:|---:|---:|---:|:---:|"]
    for a,b in zip(sorted(kp("D_KD",months[0]),key=lambda r:r["seed"]),sorted(kp("D_KD",months[1]),key=lambda r:r["seed"])):
        assert a["seed"]==b["seed"]
        both=all(r["joint_pass"]=="True" for r in (a,b))
        lines.append(f'|{a["seed"]}|{int(a["params"]):,}|{float(a["size_ratio"]):.5f}|{float(a["student_natural_f1_pct"]):.2f}|{float(a["gap_pp"]):.2f}|{float(b["student_natural_f1_pct"]):.2f}|{float(b["gap_pp"]):.2f}|{"통과" if both else "미달"}|')
    lines += ["","같은 초기값·배치 순서·20 epoch에서 정답 학습 대비 같은 M2의 부드러운 정답을 추가한 차이이며, 날짜와 시드를 짝지은 재표집 95% 범위를 괄호에 기록했다. 두 평가월 밖으로 일반화하는 범위는 이 실험으로 측정하지 않았다.", ""]
    for m in months:
        r=next(r for r in effects if (r["split"],r["month"],r["term"],r["metric"])==("school_full",m,"D_KD minus D_CE","natural_f1"))
        lines.append(f'- {m[-2:]}월 평균 {float(r["mean_pp"]):+.2f}%p ({float(r["crossed_ci95_low_pp"]):+.2f} ~ {float(r["crossed_ci95_high_pp"]):+.2f}), {r["seeds_positive"]}/5 시드에서 증가.')
    lines += ["","두 달 모두 구간 안에 0이 있다. 위 표의 −0.00은 음수인 하한을 소수 둘째 자리로 반올림한 값이다."]
    lines += ["","원래 숫자 목표의 5시드 평균 판정과 각 시드 전부에 대한 판정은 구별한다. 실제 한 달의 집계치를 기준으로 판정하되, 같은 학교 행의 날짜군과 동일 시드 차이를 함께 재표집했을 때의 불확실성도 기록한다.",""]
    for m in months:
        r=next(r for r in effects if (r["split"],r["month"],r["term"],r["metric"])==("school_full",m,"M2 minus D_KD","natural_f1"))
        lower=float(r["crossed_ci95_low_pp"]);upper=float(r["crossed_ci95_high_pp"]);gap=float(r["mean_pp"])
        lines.append(f'- {m[-2:]}월 M2−D_KD {gap:+.2f}%p (짝지은 95% 구간 {lower:+.2f} ~ {upper:+.2f}). 평균 관측치 기준 {"통과" if gap<=2 else "미달"}. 95% 구간 상한이 2%p를 {"밑돈다" if upper<2 else "넘는다"}.')
    lines += ["","후향 설계·같은 두 평가월·표본 시드 5개라는 범위가 있으므로, 임의의 미래 월이나 독립망에 대한 2%p 비열등성을 이 표로 확정할 수 없다."]
    srows=read("services.csv")
    from collections import defaultdict
    import numpy as np
    srv=[]
    for m in months:
        servs=defaultdict(dict)
        for row in srows:
            if row["split"]!="school_full" or row["month"]!=m:continue
            servs[row["service"]][row["arm"],row["seed"]]=float(row["f1_pct"])
        for name,observed in servs.items():
            ts=np.array([observed["M2",str(i)] for i in range(201,206)])
            ss=np.array([observed["D_KD",str(i)] for i in range(201,206)])
            srv.append(dict(month=m,service=name,teacher_mean=ts.mean(),student_kd_mean=ss.mean(),
                student_minus_teacher_pp=(ss-ts).mean(),seeds_student_higher=int(np.count_nonzero(ss>ts))))
    with (HERE/"service_comparison.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(srv[0]));w.writeheader();w.writerows(srv)
    lines+=["","### 어느 서비스에서 차이가 남았나","",
        "서비스별로 기존 교사에 비해 가장 큰 격차를 남긴 세 곳과 가장 많이 앞선 한 곳이다. 전체 20개 서비스의 교사·학생 점수와 시드 방향은 `service_comparison.csv`에 있다."]
    for m in months:
        pool=sorted((r for r in srv if r["month"]==m),key=lambda r:r["student_minus_teacher_pp"])
        fmt=lambda r:f'{r["service"]} {r["student_minus_teacher_pp"]:+.2f}%p'
        lines.append(f'- {m[-2:]}월 학생−교사. 하위 세 곳 {", ".join(map(fmt,pool[:3]))}. 상위 {fmt(pool[-1])}.')
    lines += ["", "## 민감도 · 배포 비용", "",
           "이전 연구 공통행(4월 376,282개·5월 362,336개)과 서비스별 균등 가중 평가도 같은 예측에서 계산했다.", "",
           "|모델|4월 공통행 일반 F1|5월 공통행 일반 F1|4월 학교 전체행 균등 F1|5월 학교 전체행 균등 F1|",
           "|---|---:|---:|---:|---:|"]
    for arm in ("M2","D0","D_CE","D_KD"):
        row=[arm,*(f"{val(arm,m,'historical_common'):.2f}" for m in months),
            *(f'{float(grp(arm,m)["uniform_f1_mean_pct"]):.2f}' for m in months)]
        lines.append("| "+" | ".join(row)+" |")
    lines += ["", "동일한 CPU 단일 스레드·FP32에서 이미 메모리에 있는 패킷 텐서 1건의 전방향 계산(워밍업 128회, 1,000회 측정)이다. 5개 시드별 중앙값/p95의 평균을 냈다. 입력 트래픽 수집 및 소프트웨어 로딩은 제외했다.",
            "", "|모델|학습 파라미터 범위|가중치 파일 바이트 범위|p50 ms|p95 ms|","|---|---:|---:|---:|---:|"]
    for arm in ("M2","D0","D_CE","D_KD"):
        rows=[r for r in costs if r["arm"]==arm]
        pars=[int(r["params"]) for r in rows]; sizes=[int(r["deployment_checkpoint_bytes"]) for r in rows]
        lines.append(f'|{arm}|{min(pars):,}–{max(pars):,}|{min(sizes):,}–{max(sizes):,}|{mean(float(r["cpu_b1_p50_ms"]) for r in rows):.4f}|{mean(float(r["cpu_b1_p95_ms"]) for r in rows):.4f}|')
    kcost=[r for r in costs if r["arm"]=="D_KD"];tcost=[r for r in costs if r["arm"]=="M2"]
    def ratio(col):return mean(float(r[col]) for r in tcost)/mean(float(r[col]) for r in kcost)
    lines += ["", f'가중치 직렬화 파일은 평균 {ratio("deployment_checkpoint_bytes"):.3f}배 작고, p50 기준 속도는 {ratio("cpu_b1_p50_ms"):.2f}배다. 원래 5배 목표의 분모는 파라미터 수다. 파일에는 버퍼·인자 구조·직렬화 부대정보도 들어 있으므로 실제 파일 배수와 다르다.',
        "", "## 재현 · 해석 범위", "",
        f'- 15개 상태를 교사 없는 독립 코드로 복원해 2월 4,000개의 지표를 재현했다. 시드 201은 1월부터 다시 학습해 D0/CE/KD 55개씩의 모든 상태 텐서와 선택 epoch가 정확히 일치했다. 재직렬화한 파일의 SHA는 원 파일과 달랐다. 두 달에서 서비스당 8건씩 배치 크기를 바꿔 저장 예측 {sum(int(r["rows"]) for r in replay):,}개를 대조했고 불일치는 {sum(int(r["mismatch"]) for r in replay)}개였다.',
        f'- scikit-learn과 두 코호트 × 두 달 × 원 교사 포함 4조건 × 5개 시드의 일반 F1·균등 F1·정확도 {checks["metrics_checked"]}개를 재검산했다. 최대 절대오차는 {checks["sklearn_max_error_pp"]:.2g}%p다.',
        '- D0, D_CE, D_KD는 크기·모델 구조와 교사로부터 물려받은 초기점이 같아서 D_KD−D_CE는 이 조건에서의 증류 기여를 말할 수 있다. 원 A/B와는 구조·크기·학습법·초기점까지 달라 두 표 간 격차를 KD 단독 효과로 해석할 수 없다.',
        '- 각 시드의 활성은 그 시드 교사의 1월 입력 640개에서만 추출했다. 추론에는 교사·공개 체크포인트·참조 벡터 은행·정답이나 보정 데이터가 필요하지 않다. 교사를 만드는 사전학습과 4,000행 학습, 보정 및 추가 학습 비용이 별도로 있었으므로 훈련 비용 5배 절감은 이 측정의 결론에 포함되지 않는다.',
        '- 배포용 입력은 float32 [N,3,30]의 시간 간격·방향·패킷 크기이며, 클래스 번호는 원 혼합20의 정렬을 따른다. 다른 기관·미공개 미래 월에 대한 재학습 없는 시험은 별도 후속 과제다.',
        "", "## 재실행 및 파일", "",
        '이 체크아웃에서 `python reproduce.py`는 임시 폴더에서 201 시드 전체를 다시 훈련하고 15개 원 체크포인트의 2월 지표를 확인한다. 전체 재실행은 시드별로 `python fit.py 201`–`205`를 수행한다. `assess.py --seeds 201 202 203 204 205`, `assess.py --summary`, `cost_and_replay.py measure`, `cost_and_replay.py replay`, `replication.py --seeds 201 202 203 204 205 --summary`, `standalone_check.py`, `bn_audit.py`, `reproduce.py`, `report.py` 순으로 재현한다. 소스와 프로토콜만 복사한 동급의 빈 형제 폴더에서 전체를 다시 돌릴 수 있다. 기존 잠금 파일이 있는 핏은 덮어쓰기를 거부한다. PyTorch 모델 단독 로딩은 `from factor_model import load_compact` 및 `model = load_compact("runs/s201/D_KD.pt")`이다.',
        "", "파일 | 내용", "---|---",
        "`PROTOCOL.md`, `design_lock.json` | 설계·선택 시점 및 코드 해시",
        "`runs/s*/calibration.json`, `*_val.json`, `done.json` | 계층별 랭크·활성 분산·1월 및 원 M2 해시·2월 학습 이력·최종 체크포인트",
        "`predictions/`, `school_kpi.csv`, `per_seed.csv`, `summary.csv`, `services.csv`, `paired.csv` | 전수 예측·부트스트랩·기준별/서비스별 성능",
        "`cost.csv`, `cost_protocol.json`, `replay.csv`, `reproducibility.json`, `verification.json` | 비용·재로드·독립 계산의 원본 증거"]
    calibrations=[json.loads((HERE/"runs"/f"s{seed}"/"calibration.json").read_text()) for seed in range(201,206)]
    profiles=[]
    for name in calibrations[0]["ranks"]:
        ranks=[c["ranks"][name] for c in calibrations]
        retained=[c["calibration_output_energy_retained"][name]*100 for c in calibrations]
        profiles.append(dict(layer=name,rank_min=min(ranks),rank_max=max(ranks),rank_mean=mean(ranks),
            mean_centered_output_variance_retained_pct=mean(retained)))
    with (HERE/"calibration_profile.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(profiles[0]));w.writeheader();w.writerows(profiles)
    lines += ["", "## 직접 작은 가중치를 만든 단계", "",
        "같은 시드의 교사를 고정한 채 1월의 서비스당 32개 흐름을 통과시켜, 각 블록의 스킵·첫 1×1·공간 합성곱·마지막 1×1에서 배치정규화 후 활성값을 기록했다. 활성 공분산을 고유분해하고, 저장하는 가중치 한 개당 추가로 설명하는 변동이 큰 층 순서로 랭크를 배정했다. 각 층의 평균은 편향에 넣고, 이미 근사된 앞층 입력으로 원 출력을 재구성하도록 두 인자를 회귀했다. 심층 학생은 별도 BN 통계를 배포하지 않는다. 이 낮은 차원의 변환은 원 BN 포함 층을 근사한다.",
        "", "| 블록 | 스킵 랭크 | 공간 합성곱 랭크 | 스킵에서 보존한 보정 활성 분산 | 공간 합성곱에서 보존한 분산 |",
        "|---:|---:|---:|---:|---:|"]
    for i in range(4):
        skip=next(r for r in profiles if r["layer"]==f"b{i}_skip")
        wide=next(r for r in profiles if r["layer"]==f"b{i}_wide")
        lines.append(f'|{i+1}|{skip["rank_min"]}–{skip["rank_max"]}|{wide["rank_min"]}–{wide["rank_max"]}|{skip["mean_centered_output_variance_retained_pct"]:.1f}%|{wide["mean_centered_output_variance_retained_pct"]:.1f}%|')
    agree=mean(c["calibration_teacher_agreement"] for c in calibrations)
    f0=mean(float(r["val_f1"]) for r in sel if r["arm"]=="D0");fk=mean(float(r["val_f1"]) for r in sel if r["arm"]=="D_KD")
    lines += ["",f'교사 흉내만 낸 D0는 보정 흐름에서 교사의 최종 정답 후보와 {agree*100:.1f}% 일치했다. 2월 평균 F1은 D0 {f0*100:.2f}%, D_KD {fk*100:.2f}%였다. 층에서 보존한 분산이 높아도 모든 층을 차례로 근사한 뒤의 최종 정답 보존을 보장하지 않기 때문에, D0와 미세조정 두 조건을 모두 실측했다.']
    aux=read("replication/summary.csv")
    lines+=["","## 고정 학생의 별도 자료 재평가","",
        "5월 S는 학교 시험 행과 정확한 입력·ID가 겹치지 않는 같은 망의 별도 추출이다. W47은 같은 망의 2022년 자료이고, 원 인코더의 공개 사전학습은 직전 W46을 사용했다. 두 경우 모두 원래 닫힌 20출력을 유지했다. 아래 S는 표집 확률의 역수를 적용한 원분포 F1, W47은 두 표집층의 빈도 왜곡을 피한 서비스 균등 F1이다. 날짜 범위·표집·분모가 달라 두 열의 점수를 직접 빼지 않는다.","",
        "|모델|5월 S 일반 F1 (65,270)|5월 S 균등 F1|W47 균등 F1 (100,630)|2018 외부 9서비스 (92건) 정답 범위|2026 외부 3호스트 (24건) 정답 범위|",
        "|---|---:|---:|---:|---:|---:|"]
    for arm in ("M2","D_CE","D_KD"):
        vals={r["population"]:r for r in aux if r["arm"]==arm}
        tong=vals["Tong2018"];sockets=vals["socket2026"]
        lines.append(f'|{arm}|{float(vals["S_May"]["natural_f1_pct"]):.2f}|{float(vals["S_May"]["uniform_f1_pct"]):.2f}|{float(vals["W47_clean"]["uniform_f1_pct"]):.2f}|{tong["correct_min"]}–{tong["correct_max"]}/92|{sockets["correct_min"]}–{sockets["correct_max"]}/24|')
    lines+=["", "W47 원표본 100,631개에서 확대 교사 선택자료와 동일 입력인 한 건을 제외해 100,630개로 맞췄다. 2018 자료는 10개 캡처, 2026년은 세 호스트에 8회씩 접속한 자료다. 이 소표본에서는 20개 전체 Macro-F1이나 독립망의 일반화율을 산출하지 않았다. 수치·예측은 `replication/`의 `summary.csv`, `per_seed.csv`, `paired_differences.csv`, `paired_seed_day.csv`, `external_service_counts.csv`에 있다.",
        "", "교수 질문에 답할 때는 원 49,308개 학생, 사전학습 1블록 학생, 교사 4개 블록 심층 압축 학생을 각각 이름으로 구분한다. 이 문서의 D_CE는 위치 마스크를 다룬 별도 대조의 D_CE와 폴더 및 구현이 다르다."]
    bna=json.loads((HERE/"bn_state_audit.json").read_text())
    normalizations=[v["january_affine_replay_max_abs_error"] for s in bna["teacher_states"].values() for v in s["bn_layers"].values()]
    isolate=json.loads((HERE/"standalone_deployment.json").read_text())
    assert len(normalizations)==80 and len(isolate["rows"])==15
    lines+=["", f'교사의 16개 배치정규화 층 × 5개 시드를 각각 조회해 가중치·편향·평균·분산·배치 카운터의 SHA를 기록했다. 1월의 고정 40개 행에서 평가 모드의 정규화를 명시적 기울기와 절편으로 계산한 값의 최대 절대오차는 {max(normalizations):.2g}였다. 학생에는 BN 모듈이 0개다. 원 결과는 `bn_state_audit.json`에 있다. 별도로 코드를 복사한 임시 폴더에서 고립된 새 인터프리터를 띄워 15개 압축 체크포인트만으로 모델당 80행 예측이 원 예측과 모두 일치하는지 확인했다. 클래스 순서와 결과는 `standalone_deployment.json`에 있다.']
    first=lines.index("## 재실행 및 파일")
    last=lines.index("## 직접 작은 가중치를 만든 단계")
    operating=lines[first:last]
    lines=lines[:first]+lines[last:]+[""]+operating
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": run()

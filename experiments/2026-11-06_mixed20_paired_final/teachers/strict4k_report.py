"""Independent sklearn readback of strict teacher outputs, matched against the archived M2."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE / "strict"
BASE = ROOT / "experiments/2026-10-30_midterm_restart"
COMMON = ROOT / "experiments/2026-11-01_student_improvements/evaluation_inputs"


def measure(y, prediction):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(prediction, dtype=np.int64)
    n = np.bincount(y,minlength=20)
    return np.array([f1_score(y,p,labels=np.arange(20),average="macro"),
                     f1_score(y,p,labels=np.arange(20),average="macro",sample_weight=1/n[y]),
                     accuracy_score(y,p)])


def main():
    stored = json.loads((OUT / "metrics.json").read_text())
    bench = json.loads((OUT / "benchmark.json").read_text())
    fit = json.loads((OUT / "fit.json").read_text())
    assert len(bench["seeds"]) == len(fit["seeds"]) == 5
    assert fit["script_sha256"] == hashlib.sha256((HERE / "strict4k.py").read_bytes()).hexdigest()
    rows = []
    for month in ("202504","202505"):
        with np.load(COMMON / f"google_included20_{month}.npz") as z:
            cid,cy = z["id"],z["y"]
        for seed in range(201,206):
            old_files=list((BASE / "main_recovered").glob(f"evaluation_*/extracted/main_evaluation/{month}/M2_s{seed}_n200/predictions.npz"))
            assert len(old_files)==1
            with np.load(old_files[0]) as z: oid,oy,op = z["id"],z["y"],z["predicted_label"]
            filename = OUT / "predictions" / f"{month}_s{seed}.npz"
            with np.load(filename) as z: ids,y,pred=z["id"],z["y"],z["pred"]
            assert np.array_equal(oid,ids) and np.array_equal(oy,y)
            pairs = stored["months"][month]["seeds"][str(seed)]
            assert hashlib.sha256(filename.read_bytes()).hexdigest() == pairs["prediction_sha256"]
            order = np.argsort(ids)
            idx = order[np.searchsorted(ids[order],cid)]
            assert np.array_equal(cid,ids[idx]) and np.array_equal(cy,y[idx])
            for population,index in (("full",slice(None)),("common",idx)):
                truth,old,new=y[index],op[index],pred[index]
                m2 = measure(truth,old)
                strict = measure(truth,new)
                assert np.allclose(strict,[pairs[population][k] for k in ("macro_f1","uniform_macro_f1","accuracy")],atol=1e-9,rtol=0)
                correct_old,correct_new = old==truth,new==truth
                rows.append(dict(month=month,seed=seed,population=population,n=len(truth),
                                 m2_natural=m2[0],strict_natural=strict[0],delta_pp=(strict[0]-m2[0])*100,
                                 m2_uniform=m2[1],strict_uniform=strict[1],m2_accuracy=m2[2],strict_accuracy=strict[2],
                                 old_wrong_new_correct=int((~correct_old & correct_new).sum()),
                                 old_correct_new_wrong=int((correct_old & ~correct_new).sum())))
    with (OUT/"paired_scores.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
    measured = []
    for month in ("202504","202505"):
        for group,key in [("학교 전체","full"),("공통 비중복","common")]:
            r = [v for v in rows if v["month"]==month and v["population"]==key]
            mean = lambda k: np.mean([z[k] for z in r])
            measured.append(f"|{month[-2:]}월 {group}|{r[0]['n']:,}|{mean('m2_natural')*100:.3f}|{mean('strict_natural')*100:.3f}|{mean('delta_pp'):+.3f}|{mean('strict_uniform')*100:.3f}|{mean('strict_accuracy')*100:.3f}|{sum(z['delta_pp']>0 for z in r)}/5|")
    cost = {}
    for name in ("strict","m2"):
        a = [v[name]["latency"] for v in bench["seeds"].values()]
        cost[name] = [np.mean([v[k] for v in a]) for k in ("median_ms","p95_ms")]
    sizes = [v["strict"]["source_artifacts_total_bytes"] for v in bench["seeds"].values()]
    text = """# 교사 학습 라벨까지 같은 4,000개로 맞춘 추가 대조

2025년 1월 원래 혼합20 시드(201~205)별 정제된 200개 × 20범주 학습 흐름을 사용했다. 저장된 4,000개 입력·정답·원본 ID를 원래 배포의 같은 시드, 순위 200위 미만 행과 원소별 대조했다. 2월 4,000개 검증행도 원래 검증 입력과 일치한다. 모든 시드에 동일한 알고리즘을 적용했으며 2월·4월·5월 점수로 초매개변수를 고르지 않았다. 공개 CESNET QUIC22 사전학습 가중치는 원래 M2와 같은 체크섬이다.

## 교사와 학생 표적

공개 TCNET의 첫 30패킷용 448차원 정규화 특징을 고정했다. 시드별 4,000개 라벨에 맞춘 코사인 유사도 상위 8개 이웃 점수(온도 0.025)로 서비스 확률을 만들고, 이를 같은 특징에 적합한 L2 다항 로지스틱 분류기(C=50) 확률과 75:25로 평균했다. 학생에게 줄 1월 학습행의 확률에서는 이웃표의 자기 자신을 제외했다. 선형 분류도 층화 5분할에서 해당 행을 보지 않은 모델의 출력을 썼다. 추론에서는 4,000개 전체 이웃표와 전체 적합 분류기를 사용한다. 이러한 표적 생성 방식까지 포함해 기존 M2의 실제 학습행 로짓과 구별되는 교사 학습 절차다.

KD 파일의 id·y 순서는 시드별 역사적 학습 입력과 같다. prob/probs는 float32 합 1의 20개 확률이고 log_prob는 자연로그이다. 파일이 별도 "학습 행을 위한 out-of-sample 표적"이라는 점이 중요하다. 배포 교사가 자기 메모리 행을 그대로 질의하면 학생 학습용 수치와 달라진다. 공식 목표인 2%p와 5배는 원래 학교 M2 대비 학생으로 따로 판정한다.

## 4·5월 결과

표는 같은 평가행에서 각 시드별 일반 Macro-F1, 서비스 균등 Macro-F1, 정확도를 구한 뒤 산술 평균한 값(%)이다. Δ 단위는 %p다. ‘양수’는 원래 M2 대비 새 엄격 교사의 일반 F1 차이가 양수인 시드 수다.

|집단|흐름 수|M2 일반 F1|엄격 교사 일반 F1|Δ|엄격 교사 균등 F1|엄격 교사 정확도|양수 시드|
|---|---:|---:|---:|---:|---:|---:|---:|
"""+"\n".join(measured)+f"""

모든 월·시드·평가집단에서 독립적인 sklearn 계산과 생성기의 혼동행렬 점수 차이가 1e−9 미만이었다. 다섯 번의 학습이 같은 달의 흐름을 공유한다. 공통 비중복 행을 원래 ID 기준으로 정확히 정렬한 결과와 각 시드에서 기존 교사의 오답→정답 및 정답→오답 건수는 `paired_scores.csv`, 전체 20개 범주별 값은 `metrics.json`에 있다.

## 크기와 CPU 계산

공개 고정 인코더 686,613개와 시드별 선형층 8,980개의 수치 가중치에 더해, FP32 이웃 특징 1,792,000개(7,168,000B)와 라벨 4,000개를 저장한다. 실제 로더가 참조하는 공개 원본 체크포인트와 시드별 압축 이웃표·선형층 파일은 합 {min(sizes):,}–{max(sizes):,}B다. 공개 체크포인트에는 실제로 통과하지 않는 원래의 출력층 등도 포함되어 있다. 파일은 시드당 로딩 기준이며 프로세스 메모리와 구분한다.

CPU 1스레드, batch 1, FP32, 동일한 2월 128개 입력, 100회 워밍업·1,000회 단건으로 재측정했다. 원래 M2의 5시드 평균 중앙값/p95는 {cost['m2'][0]:.4f}/{cost['m2'][1]:.4f}ms, 엄격 교사는 {cost['strict'][0]:.4f}/{cost['strict'][1]:.4f}ms였다. 모델을 메모리에 올린 뒤 패킷 배열→확률/점수까지의 시간이므로 캡처 대기·디스크 읽기·프로세스 시작은 포함되지 않는다. 학습과 다른 시스템 작업이 같은 호스트에서 진행 중일 수 있어 절대 지연은 해당 측정 실행에 한정한다.

## 재현 근거

1. `protocol.json` — 검증·시험 수치 이전 확정 설정.
2. `../strict4k.py fit` — 원래 학습행 및 공개 체크포인트 검증, 시드별 weights 및 KD 표적 확인. `fit.json`에 모든 출처 체크섬 기록.
3. `../strict4k.py test` — 모든 KD 파일과 해시를 먼저 확인한 뒤 4·5월 전체/공통 평가행에 원 가중치로 적용.
4. `../strict4k_benchmark.py` — 표본 ID 해시를 원래 학교 벤치마크와 대조한 CPU 비용.
5. `../strict4k_report.py` — 신규와 원래 M2의 전체 보관 예측을 ID·라벨로 짝짓고 sklearn으로 지표 재검산.

다섯 시드의 훈련용 4,000개만 사용했지만 공개 2022년 사전학습의 정보와 비용은 비교 양측이 공유한다. 이미 연구한 4·5월에 대한 후향 비교이며 외부 독립 검증이나 모든 환경에서의 우위를 입증하지 않는다. 공개 특징이라는 선택 또한 기존 Google20에서 얻은 아이디어를 혼합20으로 이전해 검증한 것이다.
"""
    (OUT/"README.md").write_text(text)
    print("\n".join(measured), cost, flush=True)


if __name__ == "__main__":
    main()

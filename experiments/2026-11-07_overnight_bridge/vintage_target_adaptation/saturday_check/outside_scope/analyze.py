"""Post-hoc accounting of frozen integer predictions; no models or policies."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import sys
sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
SAT = HERE.parent
ORIG = SAT / "independent_score"
SEEDS = (301, 302)
ARMS = ("raw_teacher", "marginal_teacher", "residual_teacher", "raw_student",
        "marginal_student", "residual_student", "head_ce", "block_ce", "block_kd", "midpoint", "replay")
LABELS = ("원 교사", "교사 · 빈도 보정", "교사 · 출력 잔차 보정", "원 학생",
          "학생 · 빈도 보정", "학생 · 출력 잔차 보정", "A · 출력층 CE",
          "B · 마지막 CNN·출력층 CE", "C · 같은 층 KD", "가중치 중간값", "부모 출력 보존")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def table(name, rows):
    with (HERE / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run():
    inputs = [HERE / "PLAN.md", Path(__file__), SAT / "all_predictions.npz", SAT / "target_labels.npz",
              SAT / "all_predictions_lock.json", SAT / "target_label_receipt.json",
              ORIG / "scored.json", ORIG / "scores.csv"]
    before = {str(p): sha(p) for p in inputs}
    dump("inputs_before.json", {"recorded_utc": datetime.now(timezone.utc).isoformat(),
         "post_hoc": True, "digests": before})
    scored = read(ORIG / "scored.json")
    receipt = read(SAT / "target_label_receipt.json")
    lock = read(SAT / "all_predictions_lock.json")
    assert sha(SAT / "all_predictions.npz") == lock["file_sha"]
    assert sha(SAT / "target_labels.npz") == receipt["label_sha"] == scored["label_sha256"]
    assert sha(SAT / "all_predictions_lock.json") == receipt["predictions_lock_sha"]
    assert sha(ORIG / "scores.csv") == scored["outputs"]["scores.csv"]
    with (ORIG / "scores.csv").open() as f:
        original = {(int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    assert set(original) == {(s, a) for s in SEEDS for a in ARMS}
    classes = list(scored["support"])
    assert len(classes) == 20
    with np.load(SAT / "target_labels.npz", allow_pickle=False) as z:
        ids = z["id"]; y = z["y"].astype("i8"); names = z["app"].astype(str)
    assert y.shape == ids.shape == (100000,) and len(np.unique(ids)) == 100000
    assert np.all((y >= -1) & (y < 20))
    lut = {name: j for j, name in enumerate(classes)}
    assert np.array_equal(y, np.array([lut.get(name, -1) for name in names]))
    inside = y >= 0; outside = ~inside
    n_in = int(inside.sum()); n_out = int(outside.sum()); n = len(y)
    support = np.bincount(y[inside], minlength=20)
    assert n_in == 65436 == scored["closed_set_rows"] == receipt["mapped"]
    assert n_out == 34564 == scored["out_of_scope_rows"]
    assert np.array_equal(support, list(scored["support"].values()))
    assert np.array_equal(support, receipt["support"])
    oos_names, oos_index, oos_support = np.unique(names[outside], return_inverse=True, return_counts=True)
    assert len(oos_names) == 85 == scored["out_of_scope_truth_names"]
    scores = []; services = []; confusions = {}; crosschecks = []; oos_pairs = []
    with np.load(SAT / "all_predictions.npz", allow_pickle=False) as predictions:
        assert set(predictions.files) == {"id"} | {f"{a}_s{s}" for s in SEEDS for a in ARMS}
        assert np.array_equal(ids, predictions["id"])
        assert hashlib.sha256(ids.tobytes()).hexdigest() == lock["ids_sha"]
        for arm in ARMS:
            for seed in SEEDS:
                key = f"{arm}_s{seed}"; pred = predictions[key]
                assert pred.dtype == np.uint8 and pred.shape == (n,) and np.all(pred < 20)
                assert hashlib.sha256(pred.tobytes()).hexdigest() == lock["columns"][key]
                cm = np.bincount(20*y[inside]+pred[inside], minlength=400).reshape(20, 20)
                alarms_closed = cm.sum(0); tp = np.diag(cm); correct = int(tp.sum())
                false_out = np.bincount(pred[outside], minlength=20)
                alarms_all = np.bincount(pred, minlength=20)
                assert np.array_equal(alarms_all, alarms_closed + false_out)
                assert int(false_out.sum()) == n_out and int(cm.sum()) == n_in
                closed_f1 = 2*tp/(support+alarms_closed)
                unit = cm/support[:, None]
                closed_uniform = float((2*np.diag(unit)/(1+unit.sum(0))).mean()*100)
                closed_acc = correct/n_in*100
                check = original[seed, arm]
                errors = {"correct": correct-int(check["correct"]),
                          "sample_macro_f1": float(closed_f1.mean()*100)-float(check["sample_macro_f1"]),
                          "uniform_macro_f1": closed_uniform-float(check["uniform_macro_f1"]),
                          "sample_accuracy": closed_acc-float(check["sample_accuracy"])}
                assert int(check["rows"]) == n_in and int(check["observed_classes"]) == 20
                assert all(abs(v) < 1e-10 for v in errors.values())
                crosschecks.append(dict(seed=seed, arm=arm, **errors))
                precision = np.divide(tp, alarms_all, out=np.zeros(20), where=alarms_all>0)
                closed_precision = np.divide(tp, alarms_closed, out=np.zeros(20), where=alarms_closed>0)
                recall = tp/support
                f1 = 2*tp/(support+alarms_all)
                # Independent per-label binary count equations, including OOS negatives.
                for j, name in enumerate(classes):
                    is_actual = y == j; is_pred = pred == j
                    a = int(np.count_nonzero(is_actual & is_pred))
                    b = int(np.count_nonzero(~is_actual & is_pred))
                    c = int(np.count_nonzero(is_actual & ~is_pred))
                    assert (a, b, c) == (int(tp[j]), int(alarms_all[j]-tp[j]), int(support[j]-tp[j]))
                    assert abs(f1[j] - 2*a/(2*a+b+c)) < 1e-15
                    services.append(dict(seed=seed, arm=arm, service=name, actual=int(support[j]),
                        tp=a, fn=c, closed_fp=int(alarms_closed[j]-tp[j]), oos_fp=int(false_out[j]),
                        total_fp=b, closed_alarms=int(alarms_closed[j]), all_alarms=int(alarms_all[j]),
                        closed_precision_pct=float(closed_precision[j]*100), precision_pct=float(precision[j]*100),
                        recall_pct=float(recall[j]*100), closed_f1_pct=float(closed_f1[j]*100), f1_pct=float(f1[j]*100),
                        f1_change_pp=float((f1[j]-closed_f1[j])*100),
                        oos_share_of_oos_pct=float(false_out[j]/n_out*100),
                        oos_share_of_service_alarms_pct=float(false_out[j]/alarms_all[j]*100) if alarms_all[j] else 0.))
                assert np.all(f1 <= closed_f1+1e-15) and np.all(precision <= closed_precision+1e-15)
                all_share = correct/n*100
                assert abs(all_share-closed_acc*n_in/n) < 1e-12
                scores.append(dict(seed=seed, arm=arm, all_rows=n, inside_rows=n_in, outside_rows=n_out,
                    correct=correct, closed_accuracy_pct=closed_acc, all_correct_service_name_pct=all_share,
                    closed_sample_macro_f1_pct=float(closed_f1.mean()*100),
                    target20_macro_f1_with_oos_fp_pct=float(f1.mean()*100),
                    macro_f1_change_pp=float((f1-closed_f1).mean()*100),
                    closed_macro_precision_pct=float(closed_precision.mean()*100),
                    target20_macro_precision_with_oos_fp_pct=float(precision.mean()*100),
                    target20_macro_recall_pct=float(recall.mean()*100),
                    oos_detected=0, oos_detection_denominator=n_out, oos_detection_rate_pct=0.))
                oos_cm = np.bincount(oos_index*20+pred[outside], minlength=len(oos_names)*20).reshape(-1,20)
                assert np.array_equal(oos_cm.sum(0), false_out) and np.array_equal(oos_cm.sum(1), oos_support)
                for i, name in enumerate(oos_names):
                    for j in np.flatnonzero(oos_cm[i]):
                        oos_pairs.append(dict(seed=seed, arm=arm, true_outside_service=str(name),
                            predicted_scope_service=classes[j], count=int(oos_cm[i,j]),
                            outside_truth_support=int(oos_support[i])))
                # Rectangular true20+OOS x predicted20; not a21-class Macro-F1.
                confusions[key] = np.vstack((cm, false_out)).tolist()
    means = []
    numeric = [k for k in scores[0] if k not in ("seed", "arm")]
    for arm in ARMS:
        rows = [r for r in scores if r["arm"] == arm]
        means.append(dict(arm=arm, seeds="301,302", **{k: sum(r[k] for r in rows)/2 for k in numeric}))
    service_means = []
    for arm in ARMS:
        for name in classes:
            rows = [r for r in services if r["arm"] == arm and r["service"] == name]
            service_means.append(dict(arm=arm, service=name, seeds="301,302",
                **{k:sum(r[k] for r in rows)/2 for k in rows[0] if k not in ("seed","arm","service")}))
    table("scores.csv", scores); table("scores_two_seeds.csv", means)
    table("services.csv", services); table("services_two_seeds.csv", service_means)
    table("closed_set_crosscheck.csv", crosschecks)
    table("oos_truth_names.csv", [dict(service=str(name), count=int(count), share_of_34564_pct=float(count/n_out*100))
          for name, count in zip(oos_names, oos_support)])
    table("oos_prediction_pairs.csv", oos_pairs)
    dump("confusions.json", dict(true_rows=classes+["OUTSIDE_SCOPE_AGGREGATED_FOR_ACCOUNTING_ONLY"],
         predicted_columns=classes, counts=confusions, macro_denominator=20))
    report(means, service_means, scores, n_in, n_out, n)
    assert before == {str(p): sha(p) for p in inputs}
    outputs = ["scores.csv", "scores_two_seeds.csv", "services.csv", "services_two_seeds.csv",
               "closed_set_crosscheck.csv", "oos_truth_names.csv", "oos_prediction_pairs.csv", "confusions.json", "RESULTS.md"]
    dump("verification.json", dict(completed_utc=datetime.now(timezone.utc).isoformat(),
         inputs_unchanged=True, input_digests=before, predictions=22, rows=n, inside=n_in, outside=n_out,
         outside_truth_names=len(oos_names), all_prediction_columns_locked=True, ids_exact=True,
         closed_set_max_error=max(abs(v) for r in crosschecks for k,v in r.items() if k not in ("seed","arm")),
         independent_binary_service_count_checks=440, oos_count_conservation=True,
         service_precision_f1_nonincrease=True, full_name_correct_identity_verified=True,
         prediction_runs=0, training_runs=0, policy_changes=0, model_selection=False,
         new_data_extraction=False, downloads=False, macro_denominator=20,
         oos_as_class_macro_computed=False, outputs={p:sha(HERE/p) for p in outputs}))
    print(json.dumps(means, ensure_ascii=False, indent=2), flush=True)


def report(means, services, per_seed, n_in, n_out, n):
    lines = ["# 토요일100,000흐름에서 혼합20 강제 응답: 사후 범위 밖 분석", "",
        "**범위 밖34,564건도 모두20종 중 하나로 답하면 이34,564건은 전부 잘못된 서비스 이름 응답이 된다.** "
        "기존65,436건의 정답 수는 그대로지만 전체 올바른 이름 응답 비중은 그 정답 수/100,000이다. "
        "대상20종의 정밀도와 F1에는 범위 밖 흐름의 잘못된 출력을 FP로 추가했다.", "",
        "공개된2022-11-12 토요일의 고정100,000행 중 대상20종65,436건(65.436%), "
        "대상 밖85종34,564건(34.564%)이다. 어휘가20종으로 고정되어 전체 정답 비중의 상한은65.436%이다. "
        "미지/OOS 검출 출력이 없으므로 검출률은 **0/34,564=0%**이며 대상 밖 강제오응답은100%이다. "
        "아래 수치는 실제 표본 빈도를 그대로 사용하며 서비스 균등 재가중을 하지 않는다.", "",
        "계획을 남긴 뒤 기존11개 방법×2개 시드의22개 정수 판정만 읽었다. "
        "추가 예측·학습·다운로드·보정·문턱·정책 변경은 없다. 행 순서는 기존 순서이며 "
        "이 결과로 모델을 새로 선택하지 않는다. 두 시드의 지표를 각각 구한 뒤 산술 평균했다.", "",
        "| 고정 방법 | 기존 정확도:65,436건 | 전체 올바른 이름:100,000건 | 기존 표본 Macro-F1 | 대상20 Macro-F1:OOS FP 포함 | 대상20 평균 정밀도:OOS FP 포함 |", 
        "|---|---:|---:|---:|---:|---:|"]
    for label, row in zip(LABELS, means):
        lines.append(f"| {label} | {row['closed_accuracy_pct']:.2f} | {row['all_correct_service_name_pct']:.2f} | "
                     f"{row['closed_sample_macro_f1_pct']:.2f} | {row['target20_macro_f1_with_oos_fp_pct']:.2f} | "
                     f"{row['target20_macro_precision_with_oos_fp_pct']:.2f} |")
    lines += ["", "모든 수치는%이다. '대상20 Macro-F1'은 20개 대상 서비스 각각에 대해 "
        "F1=2TP/(실제 대상 수+전체100k에서 그 이름을 출력한 수)를 계산한 평균이다. "
        "OOS를21번째 정답 클래스로 넣은 Macro-F1이 아니다. 범위 밖 흐름은 각 대상 서비스의 "
        "FP에만 추가되므로 대상20의 TP·FN·재현율은 그대로다. 전체 올바른 이름 비중은 "
        "기존 정확도×0.65436과 정확히 일치한다.", "",
        "## 범위 밖 출력이 몰리는 서비스", "",
        "각 행의 상위3개는 결과를 본 뒤 뽑은 목적지 빈도의 기술 통계다. 모델 선택에는 쓰지 않았다. "
        "건수는 두 시드 평균이므로0.5건 단위가 가능하며 분모는 매 시드 동일한34,564건이다. "
        "괄호는 그 서비스로 향한 OOS 수/34,564다.", "",
        "| 고정 방법 | OOS 목적지1 | 목적지2 | 목적지3 | 상위3 합계/34,564 |", "|---|---|---|---|---:|"]
    for arm, label in zip(ARMS, LABELS):
        rows = sorted((r for r in services if r["arm"] == arm), key=lambda r: -r["oos_fp"])
        cells = [f"{r['service']} {r['oos_fp']:,.1f}건({r['oos_share_of_oos_pct']:.2f}%)" for r in rows[:3]]
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {sum(r['oos_fp'] for r in rows[:3])/n_out*100:.2f}% |")
    lines += ["", "## 미리 고정한 네 방법의 수치 예시", ""]
    for arm in ("raw_teacher", "raw_student", "block_ce", "replay"):
        label = LABELS[ARMS.index(arm)]
        rows = [r for r in per_seed if r["arm"] == arm]
        top = max((r for r in services if r["arm"] == arm), key=lambda r:r["oos_fp"])
        lines.append(f"- {label}: 정답 수는 시드301 {rows[0]['correct']:,}건, 시드302 {rows[1]['correct']:,}건. "
          f"전체100,000건 기준 {rows[0]['all_correct_service_name_pct']:.3f}% / {rows[1]['all_correct_service_name_pct']:.3f}%. "
          f"OOS가 가장 많이 향한 {top['service']}는 실제 {top['actual']:,.0f}건, 평균 TP {top['tp']:,.1f}건, "
          f"총 해당 이름 출력 {top['all_alarms']:,.1f}건 중 OOS FP {top['oos_fp']:,.1f}건이다. "
          f"시드별 비율 평균으로 정밀도 {top['closed_precision_pct']:.2f}%→{top['precision_pct']:.2f}%, "
          f"F1 {top['closed_f1_pct']:.2f}%→{top['f1_pct']:.2f}%. "
          f"해당 출력 중 OOS 비중의 시드 평균은 {top['oos_share_of_service_alarms_pct']:.2f}%다.")
    lines += ["", "## 검산과 해석 범위", "",
        "기존65,436행으로22개 판정의 정답 수·표본 정확도·표본 Macro-F1·서비스 균등 Macro-F1을 "
        "다시 계산했다. 원 scores.csv와 차이는1e-10%p 미만이며, 440개 서비스×시드×방법의 "
        "TP/FP/FN을 행별 이진식으로 별도 검산했다. OOS FP 합계는 매 판정34,564건이고 "
        "총 이름 출력은100,000건이다. 모든 입력 파일의 해시는 계산 전후 동일하다.", "",
        "이 사후 결과는 이 토요일100,000행 표본에서의 강제20 응답 부담만 설명한다. "
        "야간 실험의 실제 W45 자연망 점수나 전체 배포망의 정밀도를 추정하는 결과가 아니다. "
        "원 표집·노출 한계는 유지되며, 날짜·기관이 바뀔 때의 성능이나 당시 현장 미래예측을 "
        "입증하지 않는다. 명시적 미지 검출기를 평가한 것도 아니다.", "",
        "[22개 원시 결과](scores.csv) · [시드 평균](scores_two_seeds.csv) · "
        "[서비스별 P/R/F1·정수 분모](services.csv) · [서비스별 시드 평균](services_two_seeds.csv) · "
        "[85종 OOS 실제 분포](oos_truth_names.csv) · [OOS 실제 이름→출력 이름](oos_prediction_pairs.csv) · "
        "[원 점수 교차검산](closed_set_crosscheck.csv) · [검증 영수증](verification.json)"]
    (HERE / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()

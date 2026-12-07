"""Replay the frozen school student on an original monthly row, with its recorded prediction as a check."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
SCHOOL = CAMPAIGN.parent / "2026-10-30_midterm_restart"
DATA = SCHOOL / "prepared/google_included20"
RUN = CAMPAIGN / "training/runs/B_oldKD_s201"
REFERENCE = CAMPAIGN / "evaluation/predictions"
sys.path.insert(0, str(CAMPAIGN / "training"))
from model import load_run


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_reference(month, ids, labels):
    stem = REFERENCE / f"B_oldKD_s201_{month}"
    record = json.loads(stem.with_suffix(".json").read_text())
    path = stem.with_suffix(".npy")
    require(record["model"] == "B_oldKD" and record["seed"] == 201 and record["month"] == month,
            "보관된 예측의 출처가 지정 모델과 다릅니다.")
    require(file_digest(path) == record["prediction_npy_sha256"], "저장된 월별 예측의 SHA-256이 다릅니다.")
    for column, expected in [(ids, record["full_ordered_ids_sha256"]), (labels, record["official_y_sha256"])]:
        require(hashlib.sha256(np.ascontiguousarray(column)).hexdigest() == expected,
                "원본 데이터의 순서 또는 라벨이 보관된 예측과 다릅니다.")
    require(file_digest(RUN / "best.pt") == record["checkpt_sha256"], "학생 가중치 SHA-256이 다릅니다.")
    return np.load(path, allow_pickle=False), record


def run(month, flow_id):
    labels = json.loads((DATA / "manifest.json").read_text())["classes"]
    source = DATA / f"evaluation_{month}.npz"
    known_sources = json.loads((DATA.parent / "manifest.json").read_text())["artifacts"]
    expected_sha = known_sources[f"google_included20/{source.name}"]
    require(file_digest(source) == expected_sha, "월별 학교 평가 아카이브 SHA-256이 다릅니다.")
    with np.load(source) as school:
        ids, y, day = school["id"], school["y"], school["day"]
        recorded, provenance = load_reference(month, ids, y)
        if flow_id is None:
            google = y == labels.index("google-www")
            rows = []
            for outcome in [recorded == y, recorded != y]:
                candidates = np.flatnonzero(google & outcome)
                require(len(candidates) > 0, "Google WWW 정답 또는 오답 예시가 없습니다.")
                rows.append(candidates[np.argmin(ids[candidates])])
            selection = "참 서비스가 google-www인 흐름에서 정답·오답 각각 원본 ID 최솟값, 이 순서"
        else:
            rows = np.flatnonzero(ids == flow_id)
            require(len(rows) == 1, f"{month} 학교 평가에 ID {flow_id}가 없습니다.")
            selection = "사용자가 지정한 원본 ID"
        inputs = school["X"][rows]
        lengths = school["length"][rows]
    torch.set_num_threads(1)
    model = load_run(RUN)
    with torch.inference_mode():
        # Each row goes through the exact same one-flow entry point used by a deployed student.
        probabilities = [model(torch.from_numpy(x[None]).float()).softmax(1)[0].numpy() for x in inputs]
    cases = []
    for row, x, length, prob in zip(rows, inputs, lengths, probabilities):
        order = np.argsort(-prob, kind="stable")
        require(order[0] == recorded[row], f"ID {int(ids[row])}의 실제 추론이 보관된 예측과 다릅니다.")
        require(x.shape == (3, 30) and np.count_nonzero(x[1]) == length, "입력 크기 또는 패킷 수 불일치.")
        true_mask = y == y[row]
        support = int(true_mask.sum())
        hits = int(np.sum(recorded[true_mask] == y[row]))
        cases.append({
            "flow_id": int(ids[row]), "day_value_from_school_archive": str(day[row]), "row_index": int(row),
            "shape": list(x.shape), "valid_packets": int(length),
            "ppi": {"IPT_ms": x[0].tolist(), "DIR": x[1].tolist(), "SIZE_bytes": x[2].tolist()},
            "true": labels[y[row]], "predicted": labels[order[0]], "correct": bool(order[0] == y[row]),
            "top3": [{"service": labels[i], "model_probability": float(prob[i])} for i in order[:3]],
            "matched_saved_prediction": True,
            "whole_month_this_true_service": {"correct": hits, "n": support, "recall": hits / support}
        })
    return {
        "student": "B_oldKD", "seed": 201, "month": month, "parameters": 49308, "selection_rule": selection,
        "official_cohort_n": len(ids), "checkpoint_sha256": provenance["checkpt_sha256"],
        "source_npz_sha256": expected_sha, "recorded_argmax_npy_sha256": provenance["prediction_npy_sha256"],
        "cases": cases
    }


def main():
    parser = argparse.ArgumentParser(description="기존 4천개 KD 학생으로 학교의 실제 패킷 흐름 재현")
    parser.add_argument("--month", default="202504", choices=("202504", "202505"))
    parser.add_argument("--flow-id", type=int, help="해당 월 학교 아카이브에 속하는 원본 ID")
    parser.add_argument("--json", action="store_true", help="3×30 입력 전체와 검증 정보를 JSON으로 출력")
    args = parser.parse_args()
    try:
        result = run(args.month, args.flow_id)
    except ValueError as err:
        parser.error(str(err))
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return
    print(f"{result['month']} 학교 혼합20 / 학생 B_oldKD 시드 201 / {result['parameters']:,} 파라미터")
    print(result["selection_rule"])
    for c in result["cases"]:
        print(f"\nID {c['flow_id']} | 입력 3×30, 유효 패킷 {c['valid_packets']}개")
        initial = list(zip(*c["ppi"].values()))[:min(5, c["valid_packets"])]
        print(f"첫 {len(initial)}패킷 (간격 ms, 방향, 크기 bytes) {initial}")
        print(f"실제 {c['true']} / 예측 {c['predicted']} / {'정답' if c['correct'] else '오답'}")
        print("상위 3개 " + ", ".join(f"{a['service']} {100 * a['model_probability']:.2f}%" for a in c["top3"]))
        print("보관된 월별 예측과 일치")
        counts = c["whole_month_this_true_service"]
        print(f"이 시드·월의 실제 {c['true']} 중 정답 {counts['correct']:,}/{counts['n']:,} "
              f"(재현율 {100 * counts['recall']:.2f}%)")


if __name__ == "__main__":
    main()

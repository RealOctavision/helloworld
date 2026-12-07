"""Produce both seed groups' service-level evidence from verified full-month predictions."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE.parent
ROOT = CAMPAIGN.parents[1]
sys.path.insert(0, str(CAMPAIGN/"evaluation"))
from readout import CLASSES, MONTHS, arr_sha, file_sha, full_meta

FACTOR = CAMPAIGN/"factorized_control"
INIT = FACTOR/"init_control"
NEW = FACTOR/"new_seed_replication"
ORIGINAL_DIRS = {
    "M2":CAMPAIGN/"evaluation", "B_oldKD":CAMPAIGN/"evaluation", "D_KD":FACTOR,
    "I_KD_50":INIT, "M2_KD_50":INIT/"full_teacher_continuation"
}
NEW_DIRS = {
    "M2":NEW/"readout", "B_oldKD":CAMPAIGN/"factorial_replication", "D_KD":NEW/"readout",
    "I_KD_50":NEW/"long_control/readout", "M2_KD_50":NEW/"full_teacher_continuation/readout"
}


def service_stats(path, y, hash_id, hash_y):
    manifest=json.loads(path.with_suffix(".json").read_text())
    if any(v not in manifest.values() for v in (hash_id,hash_y,file_sha(path))):
        raise ValueError(f"Source or ordered labels differ for {path.name}")
    pred=np.load(path,allow_pickle=False)
    k=len(CLASSES)
    if len(y)!=len(pred) or not np.all((pred>=0)&(pred<k)):
        raise ValueError("Prediction order or bounds differ.")
    cm=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    hits=np.diag(cm)
    support,called=cm.sum(1),cm.sum(0)
    return dict(support=support,predicted=called,matched=hits,
                precision_pct=np.divide(100*hits,called,out=np.zeros(k),where=called!=0),
                recall_pct=100*hits/support, f1_pct=200*hits/(called+support))


def display(lines, scores, support, month, seeds):
    delta=scores["I_KD_50"]-scores["M2"]
    matched=scores["I_KD_50"]-scores["M2_KD_50"]
    group=f"{seeds[0]}–{seeds[-1]}"
    lines.extend([f"## {group} 시드 · {month[-1]}월 · {sum(support):,}건", "",
                  "| 참 서비스 | 흐름 수 | 원 교사 | 구간 학생 | 짧은 압축 KD | 장기 압축 KD | 추가 학습 교사 | 장기 학생−원 교사 | 장기 학생−추가 학습 교사 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for i,name in enumerate(CLASSES):
        row=" | ".join(f"{v[i]:.2f}" for v in scores.values())
        lines.append(f"| {name} | {support[i]:,} | {row} | {delta[i]:+.2f} | {matched[i]:+.2f} |")
    av=" | ".join(f"{v.mean():.2f}" for v in scores.values())
    lines.extend([f"| **전체 평균 F1** | **{sum(support):,}** | {av} | **{delta.mean():+.2f}** | **{matched.mean():+.2f}** |","",
                  f"장기 학생이 원 교사를 앞선 서비스는 {int((delta>0).sum())}/20종, 추가 학습 교사를 앞선 서비스는 {int((matched>0).sum())}/20종이었다. 원 교사와의 차이가 가장 큰 향상은 {CLASSES[np.argmax(delta)]}({delta.max():+.2f}%p), 가장 큰 하락은 {CLASSES[np.argmin(delta)]}({delta.min():+.2f}%p)였다.",""])


def main():
    lines=["# 혼합20 전체 서비스에서 교사와 학생이 얼마나 맞혔나","",
           "학교 원래 분포의 서비스별 F1(%), 마지막 두 열은 차이(%p)다. 같은 시드·같은 달의 전체 흐름을 채점한 뒤 다섯 시드의 F1을 평균했다. 원 시드 201–205와 재현 시드 206–210을 분리했다. 강한 비교 기준인 추가 학습 교사는 압축 학생과 같은 4,000개·같은 50 epoch 일정을 받았다. **굵은 마지막 줄은 서비스 20개의 단순 평균**이다. Hangouts는 이 과제의 20종에 속하지 않는다.",""]
    rows=[]
    swap_changes={}
    inheritance_changes={}
    for seeds,folders in ((range(201,206),ORIGINAL_DIRS),(range(206,211),NEW_DIRS)):
        for month in MONTHS:
            meta=full_meta(month)
            y=meta["y"].astype(np.int64)
            hash_id,hash_y=arr_sha(meta["id"]),arr_sha(meta["y"])
            support=np.bincount(y,minlength=len(CLASSES))
            scores={}
            all_folders={**folders, "I_contTeacher_KD_50":FACTOR/"continued_teacher_swap/readout",
                         "I_strongWeights_KD_50":FACTOR/"strengthened_weight_inheritance/readout"}
            for arm,folder in all_folders.items():
                group=[]
                for seed in seeds:
                    path=folder/"predictions"/f"{arm}_s{seed}_{month}.npy"
                    stats=service_stats(path,y,hash_id,hash_y)
                    group.append(stats["f1_pct"])
                    for i,name in enumerate(CLASSES):
                        rows.append(dict(month=month,seed=seed,service=name,arm=arm,
                                         **{key:v[i] for key,v in stats.items()}))
                scores[arm]=np.mean(group,axis=0)
            swapped=scores.pop("I_contTeacher_KD_50")
            inherited=scores.pop("I_strongWeights_KD_50")
            swap_changes[seeds[0],month]=swapped-scores["I_KD_50"]
            inheritance_changes[seeds[0],month]=inherited-swapped
            display(lines,scores,support,month,seeds)
    for heading,detail,changes in [
        ("가르치는 교사의 확률만 바꾼 경우","원 M2 대신 추가 학습한 M2의 확률을 가르쳤다. 학생의 초기 가중치·구조·순서가 같다.",swap_changes),
        ("가르치는 확률을 맞추고 내부 가중치의 출처를 바꾼 경우","양쪽 모두 강화 M2의 확률을 배웠다. 같은 층별 랭크와 640개 보정 행으로, 원 M2 대신 강화 M2의 내부 가중치·반응을 사용했다.",inheritance_changes)]:
        lines.extend(["## "+heading, "",detail+" 원 목표를 평가한 뒤 추가한 비교이며, 단위는 서비스별 F1 차이(%p)다.", "",
                      "| 서비스 | 원 시드 4월 | 원 시드 5월 | 새 시드 4월 | 새 시드 5월 |",
                      "|---|---:|---:|---:|---:|"])
        for i,name in enumerate(CLASSES):
            lines.append(f"| {name} | "+" | ".join(f"{values[i]:+.2f}" for values in changes.values())+" |")
        lines.extend(["| **20종 평균 차이** | "+" | ".join(f"{values.mean():+.2f}" for values in changes.values())+" |",""])
    lines.append("[모든 시드·모델·서비스별 정밀도, 재현율, F1과 분모](../../experiments/2026-11-06_mixed20_paired_final/analysis/service_deployment.csv)")
    out=ROOT/"reports/2026-11-06_혼합20_최종실험/서비스별_교사와_학생.md"
    out.write_text("\n".join(lines)+"\n")
    with (HERE/"service_deployment.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()

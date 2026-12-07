"""Apply the previously locked one-second packet budget to the long fixed student."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
sys.path.insert(0,str(PARENT))
from replay import prefix, locked, predict_all, SEEDS, MONTHS, EXP, PREP, full_meta, arr_sha, file_sha, write_json, write_csv, load_compact

INIT = EXP/"factorized_control/init_control"


def design():
    path = HERE/"lock.json"
    if path.exists():
        raise FileExistsError(path)
    base = locked()
    checkpoints = {str(s):file_sha(INIT/"runs"/f"s{s}/I_KD_50.pt") for s in SEEDS}
    write_json(path,dict(frozen_utc=datetime.now(timezone.utc).isoformat(),code_sha=file_sha(Path(__file__)),
               full_input_sha=base["source_sha256"],checkpoints=checkpoints,
               question="Post hoc extension to the fixed I_KD_50 selected on February. Same first 30 packets/1000 ms previously applied to M2. No retraining or cutoff choice. Compare each official month's full rows and all five paired seeds."))


def score():
    protocol=json.loads((HERE/"lock.json").read_text())
    assert protocol["code_sha"]==file_sha(Path(__file__))
    teacher_rows = __import__("csv").DictReader((PARENT/"operational_kpi.csv").read_text().splitlines())
    teacher = {(r["month"],int(r["seed"])): float(r["M2_timeout_f1"]) for r in teacher_rows if r["arm"]=="D_KD"}
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.enabled=False
    all_rows=[]
    for month in MONTHS:
        meta=full_meta(month)
        input_path=PREP/f"evaluation_{month}.npz"
        assert file_sha(input_path)==protocol["full_input_sha"][month]
        with np.load(input_path) as f:
            x=f["X"]
        limited,changed,_=prefix(x)
        mask=np.flatnonzero(changed)
        rng=np.random.default_rng(20261107+int(month))
        check=np.r_[rng.choice(mask,128,replace=False),rng.choice(np.flatnonzero(~changed),128,replace=False)]
        for seed in SEEDS:
            path=INIT/"runs"/f"s{seed}/I_KD_50.pt"
            ref_path=INIT/"predictions"/f"I_KD_50_s{seed}_{month}.npy"
            ref=json.loads(ref_path.with_suffix(".json").read_text())
            assert ref["sha256"]==file_sha(path)==protocol["checkpoints"][str(seed)]
            assert ref["prediction_sha256"]==file_sha(ref_path)
            assert ref["ordered_ids_sha256"]==arr_sha(meta["id"]) and ref["ordered_labels_sha256"]==arr_sha(meta["y"])
            old=np.load(ref_path)
            model=load_compact(path)
            assert np.array_equal(old[check],predict_all(model,x[check]))
            pred=old.copy()
            pred[mask]=predict_all(model,limited[mask])
            k=len(np.unique(meta["y"]))
            cm=np.bincount(k*meta["y"].astype(np.int64)+pred,minlength=k*k).reshape(k,k)
            value=100*np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1)))
            gap=teacher[month,seed]-value
            params=sum(p.numel() for p in model.parameters())
            all_rows.append(dict(month=month,seed=seed,n=len(x),clipped=int(changed.sum()),
                       prediction_changed=int((pred!=old).sum()),m2_f1=teacher[month,seed],
                       student_f1=value,gap_pp=gap,params=params,meets_both=(gap<=2 and params*5<=695593)))
            np.savez_compressed(HERE/f"s{seed}_{month}.npz",changed_rows=mask,student_prediction=pred[mask],confusion=cm)
        write_csv(HERE/"per_seed.csv",all_rows)
    output=['# 50 epoch 학생도 실제 첫 1초만 보면 목표를 유지하는가','',
            '짧은 학생에 적용한 날짜·패킷 규약을 그대로 썼다. 4월과 5월을 분석한 후의 운용 보조 검사이며 새로운 모델이나 임계값을 선택하지 않았다. 원 교사도 정확하게 같은 1초까지만 보았다.','',
            '| 학교 원 전체행 | 1초 M2 F1 | 1초 장기 학생 F1 | 교사−학생 | 2%p·5배 동시 통과 |','|---|---:|---:|---:|---:|']
    for m in MONTHS:
        g=[r for r in all_rows if m==r['month']]
        vals=[np.mean([r[k] for r in g]) for k in ['m2_f1','student_f1','gap_pp']]
        output.append(f'| {m[-1]}월 | {vals[0]:.2f}% | {vals[1]:.2f}% | {vals[2]:+.2f}%p | {sum(r["meets_both"] for r in g)}/5 |')
    output+=['','각 시드와 월의 원 가중치·ID·라벨·보관 예측 SHA를 확인했다. 입력이 바뀐 흐름만 동결 가중치를 다시 적용하고 입력이 같은 행의 동결된 원 예측을 결합했다. 변경·미변경 집단에서 뽑은 원 입력 256건씩의 1위 예측이 보관값과 일치했다. 관찰 1초에 실제 모델 추론과 장치 지연은 별도로 더해진다. [원표](per_seed.csv)']
    (HERE/"RESULTS.md").write_text('\n'.join(output)+'\n')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step",choices=("freeze","score"))
    args=parser.parse_args()
    design() if args.step=="freeze" else score()

"""Independently inspect actual checkpoints, row order and February selection for the final report."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continued_teacher_swap"))
import train_swap as prior
from factor_model import load_compact

sha, read = prior.sha, prior.read
ARM="I_strongWeights_KD_50"


def main():
    lock=read(HERE/"training_lock.json")
    initial=read(HERE/"initial_lock.json")
    design=read(HERE/"design_lock.json")
    match_path=HERE.parent/"continued_teacher_swap/training_lock.json"
    matched=read(match_path)["outputs"]
    assert lock["design_sha256"]==sha(HERE/"design_lock.json") and lock["initial_lock_sha256"]==sha(HERE/"initial_lock.json")
    assert lock["same_target_control_lock_sha256"]==sha(match_path)
    assert set(lock["outputs"])==set(matched)=={str(n) for n in range(201,211)}
    val=prior.original.read_split("google_included20","validation")
    vx,vy=torch.from_numpy(val["X"]).float(),torch.from_numpy(val["y"]).long()
    result=[]
    for s in range(201,211):
        key=str(s)
        model=lock["outputs"][key]
        ref=matched[key]
        p=prior.filenames(s)
        d=HERE/f"runs/s{s}"
        start=read(d/"initial.json")
        trained=load_compact(HERE/model["checkpoint"])
        ctrl=load_compact(match_path.parent/ref["checkpoint"])
        history=read(d/f"{ARM}_val.json")
        assert len(history)==51 and len(val["y"])==4000 and np.all(np.bincount(val["y"])==200)
        assert max(history,key=lambda row:(row["f1"],-row["ce"],-row["epoch"]))==model["selected_val"]
        assert prior.original.val(trained,vx,vy)=={k:v for k,v in model["selected_val"].items() if k!="epoch"}
        assert trained.ranks==ctrl.ranks==design["seeds"][key]["ranks"]==initial["outputs"][key]["ranks"]
        assert list(trained.state_dict())==list(ctrl.state_dict())
        assert all(trained.state_dict()[k].shape==v.shape and trained.state_dict()[k].dtype==v.dtype for k,v in ctrl.state_dict().items())
        assert sha(HERE/model["checkpoint"])==model["sha256"] and sha(match_path.parent/ref["checkpoint"])==ref["sha256"]
        assert model["steps"]==ref["steps"]==1600 and sha(p["strong"])==model["initial_teacher_sha256"]==ref["soft_teacher_sha256"]
        assert model["target_file_sha256"]==ref["target_file_sha256"] and model["target_logits_sha256"]==ref["target_logits_sha256"]
        actual_hash=hashlib.sha256()
        for epoch in range(50):
            order=torch.randperm(4000,generator=torch.Generator().manual_seed(s*100000+epoch))
            actual_hash.update(order.numpy().tobytes())
        assert model["batch_indices_sha256"]==ref["batch_indices_sha256"]==actual_hash.hexdigest()
        with np.load(p["train"]) as tr, np.load(match_path.parent/f"targets/s{s}.npz") as target:
            assert np.array_equal(tr["id"],target["id"]) and np.array_equal(tr["y"],target["y"])
            assert prior.original.arrsha(target["logits"])==ref["target_logits_sha256"]
            rng=np.random.default_rng(20261106+s)
            ids=np.concatenate([rng.choice(np.flatnonzero(tr["y"]==c),32,replace=False) for c in range(20)])
            assert prior.original.arrsha(ids)==start["calibration_index_sha256"]==read(p["calibration"])["calibration_index_sha256"]
            assert prior.original.arrsha(tr["id"][ids])==start["calibration_id_sequence_sha256"]
        oldcal=read(p["calibration"])
        changed=sum(v["old_sha256"]!=v["new_sha256"] for v in start["changes"].values())
        result.append(dict(seed=s,cohort="201–205" if s<206 else "206–210",params=model["params"],compression=695593/model["params"],
            changed_learned_tensors=changed,learned_tensors=len(start["changes"]),
            old_calibration_agreement=oldcal["calibration_teacher_agreement"],strong_calibration_agreement=start["calibration_teacher_agreement"],
            old_calibration_logit_rmse=oldcal["calibration_logit_rmse"],strong_calibration_logit_rmse=start["calibration_logit_rmse"],
            original_weights_Feb_initial_F1=ref["initial_val"]["f1"],strong_weights_Feb_initial_F1=model["initial_val"]["f1"],
            original_weights_Feb_selected_F1=ref["selected_val"]["f1"],strong_weights_Feb_selected_F1=model["selected_val"]["f1"],
            original_weights_selected_epoch=ref["epoch"],strong_weights_selected_epoch=model["epoch"],
            initialization_seconds=start["seconds"],training_seconds=model["seconds"]))
    with (HERE/"weight_source_by_seed.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
    def mean(entries,field):
        return sum(e[field] for e in entries)/len(entries)
    lines=["# 강화 교사의 중간 가중치까지 물려받는 보조 실험",
      "", "설계 문서의 2월 전체 행수 표기에 오기가 있어 ERRATUM.md에 바로잡았다. 실제로는 양쪽 모두 서비스당 200개, 총 4,000개를 사용했다. 각 시드에서 이미 받은 강화 교사의 1월 4천행 소프트 정답을 그대로 보존하고, 학생의 출발점만 강화 교사의 임베딩·중간 반응·분류기로 다시 만들었다. 두 군의 기존 시험 결과를 본 뒤 세운 사후 대조다. 이 문서의 2월은 학습 중 가중치를 고른 검증월이다. 4월·5월 성능은 별도 readout/에서 집계한다.",
      "", "| 학습 시드 | 압축 원천 | 640행 보정 교사 일치율 | 2월 시작 F1 | 2월 선택 F1 |",
      "|---|---|---:|---:|---:|"]
    for cohort in ["201–205","206–210"]:
        r=[x for x in result if x["cohort"]==cohort]
        for label,pre,cal in [("원 M2","original_weights","old_calibration_agreement"),("강화 M2","strong_weights","strong_calibration_agreement")]:
            lines.append(f"| {cohort} | {label} | {100*mean(r,cal):.2f}% | {100*mean(r,pre+'_Feb_initial_F1'):.2f}% | {100*mean(r,pre+'_Feb_selected_F1'):.2f}% |")
    parity=initial["original_source_201_parity"]["max_abs"]
    lines+=["","각 압축 모델에서 4개 블록의 16개 랭크와 순서, 학습 텐서 54개와 고정 시간경계 버퍼 하나의 이름·모양·자료형, 파라미터 수가 상대 모델과 같다. 실제 640개 보정행과 순서, 4천개 학습 ID·라벨·강화 표적, 50개 epoch 전체 배치 순서를 다시 계산해 대조했다. T=2, CE/KD 반반, AdamW, 1,600회 갱신, 2월 선택 규칙도 같다. 최종 선택 파일을 다시 불러 계산한 2월 F1·CE·정확도가 기록과 정확히 일치했다.",
      "",f"강화 교사로 출발점을 바꿨을 때 시드별 학습 가능 텐서 {min(v['changed_learned_tensors'] for v in result)}–{max(v['changed_learned_tensors'] for v in result)}개가 달라졌다. 고정된 시간경계 값은 전부 일치했다. 모델 크기는 {min(v['params'] for v in result):,}–{max(v['params'] for v in result):,}개다. 원 교사로 원 201번 초기화를 재구성한 대조의 전체 계수 최대 절대차는 {parity:.3g}였다(사전 허용 1e-5). 각 계수군 차이와 SHA는 runs/s*/initial.json에서 확인할 수 있다. 같은 부분공간도 기저 방향의 부호가 달라질 수 있으므로 개별 계수 차이의 크기는 층의 중요도로 해석할 수 없다.",
      "",f"10개 초기화 실행시간 합은 {sum(r['initialization_seconds'] for r in result):.1f}초, 개별 학생 학습시간 합은 {sum(r['training_seconds'] for r in result):.1f}초다. 단일 CPU 스레드 작업을 최대 3개 동시에 실행해 합산 시간은 실제 경과시간과 다르다. 강화 교사를 만드는 추가 학습비용은 여기에 포함하지 않았다. 강화 교사를 만들 때도 같은 4천행을 사용했다.",
      "", "보정 일치율은 각 시작 가중치를 생성한 교사에 대한 수치라 서로 다른 교사를 대상으로 한다. 데이터 전처리·배치 순서를 통제했더라도 이 비교가 개별 층의 기여까지 분리하지는 않는다. 2월 수치는 선택 자료이고 같은 4월·5월 관측치에 해당하는 사후 결과는 독립 환경 재현으로 해석할 수 없다.",
      "", f"통합 체크포인트 목록 SHA-256 `{sha(HERE/'training_lock.json')}`. 원표는 weight_source_by_seed.csv에 있다."]
    (HERE/"TRAINING.md").write_text("\n".join(lines)+"\n")
    proof=dict(training_lock_sha256=sha(HERE/"training_lock.json"),seeds_checked=len(result),validation_rows=len(val["y"]),
               paired_tensor_schemas=True,same_640_row_sequences=True,recomputed_batches=True,same_soft_logit_hash=True,
               independent_feb_selection_replay=True,table_sha256=sha(HERE/"weight_source_by_seed.csv"))
    prior.original.write(HERE/"training_verified.json",proof)
    print(json.dumps(proof,indent=2))

if __name__=="__main__":
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.backends.nnpack.set_flags(False)
    main()

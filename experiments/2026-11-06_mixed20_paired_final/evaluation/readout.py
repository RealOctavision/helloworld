"""Evaluate locked checkpoints on the exact school rows. All selection occurs upstream."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
ROOT = EXPERIMENT.parents[1]
SCHOOL = ROOT / "experiments/2026-10-30_midterm_restart"
COHORT = "google_included20"
PREP = SCHOOL / "prepared" / COHORT
COMMON = ROOT / "experiments/2026-11-01_student_improvements/evaluation_inputs"
ARCHIVE, = (SCHOOL / "main_recovered").glob("evaluation_*/extracted/main_evaluation")
TEACHER_FITS, = (SCHOOL / "main_recovered").glob("training_*/extracted/main_training/fits")
PRED = HERE / "predictions"
MONTHS = ("202504", "202505")
SEEDS = tuple(range(201, 206))
ARMS = ("A_CE", "A_oldKD", "B_CE", "B_oldKD", "B_strictKD", "B_newKD", "C_lenCE")
HIST = ("M2", "M3", "M5")
CLASSES = json.loads((SCHOOL / "config.json").read_text())["cohorts"][COHORT]["classes"]
C = len(CLASSES)


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def arr_sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def write_json(path, values):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def full_meta(month):
    path = PREP / f"evaluation_{month}.npz"
    manifests = json.loads((PREP.parent / "manifest.json").read_text())
    assert file_sha(path) == manifests["artifacts"][f"{COHORT}/{path.name}"]
    with np.load(path) as d:
        ids, y, day = d["id"], d["y"], d["day"]
    with np.load(COMMON / f"{COHORT}_{month}.npz") as d:
        common_ids, common_y = d["id"], d["y"]
    mask = np.isin(ids, common_ids)
    assert np.array_equal(ids[mask], common_ids) and np.array_equal(y[mask], common_y)
    assert len(np.unique(ids)) == len(ids) and np.all(np.bincount(y, minlength=C) > 0)
    return {"id": ids, "y": y, "day": day, "common": mask}


def store_prediction(arm, seed, month, preds, meta, **provenance):
    preds = np.asarray(preds)
    if preds.shape != meta["y"].shape or preds.dtype.kind not in "iu" or not np.all((preds >= 0) & (preds < C)):
        raise ValueError("Bad model output")
    PRED.mkdir(exist_ok=True)
    name = f"{arm}_s{seed}_{month}"
    path = PRED / f"{name}.npy"
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.save(file, preds.astype("u1"), allow_pickle=False)
    temp.replace(path)
    record = dict(model=arm, seed=seed, month=month, n=len(preds), n_common=int(meta["common"].sum()),
                  full_ordered_ids_sha256=arr_sha(meta["id"]), official_y_sha256=arr_sha(meta["y"]),
                  prediction_npy_sha256=file_sha(path), **provenance)
    write_json(PRED / f"{name}.json", record)


def get_prediction(arm, seed, month, meta):
    name = f"{arm}_s{seed}_{month}"
    record = json.loads((PRED / f"{name}.json").read_text())
    path = PRED / f"{name}.npy"
    assert record["prediction_npy_sha256"] == file_sha(path)
    assert record["full_ordered_ids_sha256"] == arr_sha(meta["id"])
    assert record["official_y_sha256"] == arr_sha(meta["y"])
    return np.load(path, allow_pickle=False), record


def write_historical(month, meta):
    for arm in HIST:
        for seed in SEEDS:
            folder = ARCHIVE / month / f"{arm}_s{seed}_n200"
            original = json.loads((folder / "metrics.json").read_text())
            with np.load(folder / "predictions.npz") as d:
                assert np.array_equal(d["id"], meta["id"]) and np.array_equal(d["y"], meta["y"])
                pred = d["predicted_label"]
            cm = np.bincount(meta["y"] * C + pred, minlength=C*C).reshape(C, C)
            f1 = (2 * np.diag(cm) / (cm.sum(0) + cm.sum(1))).mean()
            assert abs(f1 - original["groups"]["all"]["macro_f1"]) < 1e-10
            cp = TEACHER_FITS / f"{arm}_s{seed}_n200" / "best.pt"
            assert file_sha(cp) == original["checkpoint_sha256"]
            store_prediction(arm, seed, month, pred, meta,
                             parameters=695593 if arm == "M2" else 20180,
                             checkpt_sha256=original["checkpoint_sha256"],
                             source=str((folder / "predictions.npz").relative_to(ROOT)))


def student_batch(args):
    import torch
    sys.path.insert(0, str(EXPERIMENT / "training"))
    from model import PositionStudent
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.enabled = False
    with torch.inference_mode():
        for arm, seed in args.runs:
            folder = EXPERIMENT / "training/runs" / f"{arm}_s{seed}"
            record = json.loads((folder / "metrics.json").read_text())
            cp = folder / "best.pt"
            assert file_sha(cp) == record["best_sha256"]
            state = torch.load(cp, weights_only=True, map_location="cpu")
            assert state["arm"] == arm and state["seed"] == seed
            model = PositionStudent(arm.split("_")[0]).eval()
            model.load_state_dict(state["model"], strict=True)
            params = sum(p.numel() for p in model.parameters())
            for month in MONTHS:
                if (PRED / f"{arm}_s{seed}_{month}.json").is_file():
                    _, previous = get_prediction(arm, seed, month, args.meta[month])
                    assert previous["checkpt_sha256"] == record["best_sha256"]
                    continue
                x = args.x[month]
                labels = np.empty(len(x), dtype="uint8")
                start = time.monotonic()
                for i in range(0, len(x), args.batch):
                    logits = model(torch.from_numpy(x[i:i + args.batch]).float())
                    if not torch.isfinite(logits).all().item():
                        raise ValueError("Non-finite evaluation score")
                    labels[i:i + len(logits)] = logits.argmax(1).numpy().astype("uint8")
                store_prediction(arm, seed, month, labels, args.meta[month],
                                 parameters=params, checkpt_sha256=record["best_sha256"],
                                 source=str(cp.relative_to(ROOT)), selected_epoch=state["epoch"],
                                 inference_seconds=round(time.monotonic()-start, 3),
                                 batch=args.batch, cpu_threads=args.threads, device="cpu", precision="FP32")
                print(f"{arm} {seed} {month} prediction files written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--runs", nargs="*", default=[], help="Locked student dirs such as A_CE_s201")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()
    args.meta = {m: full_meta(m) for m in MONTHS}
    if args.historical:
        for m in MONTHS:
            write_historical(m, args.meta[m])
            print(m, len(args.meta[m]["id"]), args.meta[m]["common"].sum(), flush=True)
    if args.runs:
        args.runs = [(s.rsplit("_s", 1)[0], int(s.rsplit("_s", 1)[1])) for s in args.runs]
        if any(arm not in ARMS or seed not in SEEDS for arm, seed in args.runs):
            parser.error("Unexpected training arm or seed")
        args.x = {}
        for m in MONTHS:
            with np.load(PREP / f"evaluation_{m}.npz") as d:
                args.x[m] = d["X"]
        student_batch(args)

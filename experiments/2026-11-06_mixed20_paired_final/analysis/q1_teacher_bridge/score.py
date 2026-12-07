"""Score the saved Q1 single TCNET beside the two archived ensembles on common rows."""

import csv
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CAMPAIGN = ROOT / "side_experiments/2026-11-05_mixed_nongoogle_transfer"
sys.path.insert(0, str(CAMPAIGN))
import common as q1

DATA = CAMPAIGN / "mixed20"


def load_checkpoint(seed, lock, validation_sample):
    path = DATA / f"neural_{seed}.pt"
    assert q1.sha(path) == lock["artifacts"][path.name]
    model = q1.lib.Teacher(20)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    probabilities = q1.softmax(q1.infer(model, validation_sample))
    with np.load(DATA / f"teacher_candidates_{seed}.npz") as saved:
        np.testing.assert_allclose(probabilities, saved["val_neural"][:len(probabilities)],
                                   rtol=2e-5, atol=2e-6)
    return model


def main():
    q1.setup()
    lock_path = DATA / "lock.json"
    lock = q1.read(lock_path)
    lock_sha = q1.sha(lock_path)
    with np.load(DATA / "validation.npz") as z:
        sample = z["X"][:384]
    models = {seed: load_checkpoint(seed, lock, sample) for seed in (301, 302)}
    rows = []
    for month in (202504, 202505):
        source_path = ROOT / f"experiments/2026-11-01_student_improvements/evaluation_inputs/google_included20_{month}.npz"
        source_sha = q1.sha(source_path)
        with np.load(source_path) as z:
            x, y, ids = z["X"], z["y"], z["id"]
        for seed, model in models.items():
            path = DATA / "readout" / f"{month}_{seed}.npz"
            metadata = q1.read(path.with_suffix(".json"))
            assert metadata["lock_sha256"] == lock_sha
            assert metadata["source"] == source_path.relative_to(ROOT).as_posix()
            assert metadata["source_sha256"] == source_sha
            assert metadata["predictions_sha256"] == q1.sha(path)
            with np.load(path) as archived:
                np.testing.assert_array_equal(archived["id"], ids)
                np.testing.assert_array_equal(archived["y"], y)
                outputs = {k: archived[k] for k in ("old_teacher", "teacher_base", "teacher")}
            outputs["q1_single_tcnet"] = q1.infer(model, x).argmax(axis=1)
            old = {r["model"]: r for r in metadata["records"]}
            for name, predictions in outputs.items():
                metrics = q1.metrics(y, predictions, 20)
                cols = ("macro_f1", "uniform_macro_f1", "accuracy")
                if name in old:
                    np.testing.assert_allclose([metrics[k] for k in cols],
                                               [old[name][k] for k in cols], atol=1e-12, rtol=0)
                # Archived old_teacher row 301 uses school seed 201, 302 uses 202.
                rows.append(dict(month=month, readout_seed=seed,
                                 training_seed=seed-100 if name == "old_teacher" else seed,
                                 model=name, flows=len(y), **{k: metrics[k] for k in cols}))
            print(month, seed, "complete", flush=True)
    output = HERE / "scores.csv"
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)


if __name__ == "__main__":
    main()

"""Replay all 15 frozen students on the reviewer's hash-locked auxiliary samples."""
import argparse
import json
import sys

import numpy as np
import torch

from public_prefix import ARMS, HERE, file_sha, load_prefix_run
from evaluate_prefix import validate_lock
from readout import CLASSES, SEEDS, write_json
from summarize import NAMES, scores, write_csv

REVIEW = HERE.parent / "review"
INPUT = REVIEW / "replication"
OUTPUT = HERE / "replication"
SOURCES = ("S_May", "Tong2018", "socket2026")


def load_inputs():
    manifest = json.loads((INPUT / "manifest.json").read_text())
    assert manifest["classes"] == CLASSES
    assert manifest["frozen_protocol"] == file_sha(REVIEW / "REPLICATION_PROTOCOL.md")
    data = {}
    for tag in SOURCES:
        path = INPUT / f"{tag}.npz"
        assert file_sha(path) == manifest["data_hashes"][tag]
        with np.load(path) as f:
            data[tag] = {key: f[key] for key in f.files if key != "group"}
        assert len(data[tag]["y"]) == manifest[tag]["n"]
    return manifest, data


def predictions(arm, seed, manifest):
    path = INPUT if arm == "M2" else OUTPUT
    name = f"{arm}_s{seed}"
    metadata = json.loads((path / f"{name}.json").read_text())
    assert metadata["inputs"] == manifest["data_hashes"]
    if arm != "M2":
        assert metadata["source_sha256"] == file_sha(HERE / "runs" / name / "best.pt")
    pred = path / f"{name}_pred.npz"
    assert metadata["predictions_sha256"] == file_sha(pred)
    with np.load(pred) as f:
        return {key: f[key] for key in SOURCES}


@torch.inference_mode()
def predict(seed, manifest, data):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    validate_lock()
    for arm in ARMS:
        name = f"{arm}_s{seed}"
        job = HERE / "runs" / name
        model = load_prefix_run(job)
        result = {}
        for tag, z in data.items():
            x = z["X"]
            pred = np.empty(len(x), dtype=np.uint8)
            for start in range(0, len(x), 128):
                logits = model(torch.from_numpy(x[start:start+128]).float())
                assert logits.isfinite().all() and logits.shape[1] == 20
                pred[start:start + len(logits)] = logits.argmax(1).numpy()
            result[tag] = pred
        path = OUTPUT / f"{name}_pred.npz"
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f, **result)
        tmp.replace(path)
        write_json(OUTPUT / f"{name}.json", {"source_sha256": file_sha(job / "best.pt"),
                   "inputs": manifest["data_hashes"], "predictions_sha256": file_sha(path)})
        print(name, flush=True)


def summarize(manifest, data):
    s = data["S_May"]
    days, di = np.unique(s["day"], return_inverse=True)
    w = s["weight"]
    y = s["y"].astype(int)
    assert len(days) == 31 and np.isclose(w.sum(), manifest["S_May"]["weighted_total"])
    picks = np.random.default_rng(20261106).integers(0, len(days), (2000, len(days)))
    multipliers = np.stack([np.bincount(row, minlength=len(days)) for row in picks])
    models, boot, seed_rows, ext_rows, service_rows, contrast_rows = {}, {}, [], [], [], []
    for arm in ("M2", *ARMS):
        values, resampled = [], []
        for seed in SEEDS:
            pred = predictions(arm, seed, manifest)
            for tag in SOURCES:
                assert pred[tag].shape == data[tag]["y"].shape and pred[tag].max() < 20
            cm = np.bincount(di*400 + y*20 + pred["S_May"], weights=w,
                             minlength=len(days)*400).reshape(len(days),20,20)
            value = scores(cm.sum(0)) * 100
            values.append(value)
            resampled.append(scores((multipliers @ cm.reshape(len(days),400)).reshape(-1,20,20))*100)
            seed_rows.append(dict(arm=arm, seed=seed, n=len(y), **dict(zip(NAMES,value))))
            for tag in SOURCES[1:]:
                yy, pp = data[tag]["y"], pred[tag]
                ext_rows.append(dict(arm=arm, seed=seed, source=tag, n=len(yy), correct=int((yy==pp).sum())))
                for idx in np.unique(yy):
                    mask = yy == idx
                    service_rows.append(dict(arm=arm, seed=seed, source=tag, service=CLASSES[idx],
                        n=int(mask.sum()), correct=int((pp[mask] == idx).sum())))
        models[arm] = np.stack(values)
        boot[arm] = np.mean(resampled, axis=0)
    for new, old in [(ARMS[1], ARMS[0]), (ARMS[2], ARMS[1]), ("M2", ARMS[1]), ("M2", ARMS[2])]:
        d = models[new] - models[old]
        ci = np.percentile(boot[new] - boot[old], [2.5,97.5], axis=0)
        for j,metric in enumerate(NAMES):
            contrast_rows.append(dict(new=new,old=old,metric=metric,mean_pp=d[:,j].mean(),
                positive_seeds=int((d[:,j]>0).sum()),seed_min_pp=d[:,j].min(),seed_max_pp=d[:,j].max(),
                conditional_day_low_pp=ci[0,j],conditional_day_high_pp=ci[1,j]))
    for name, rows in [("s_may_per_seed", seed_rows), ("s_may_contrasts", contrast_rows),
                       ("external_counts", ext_rows), ("external_services", service_rows)]:
        write_csv(OUTPUT / (name+".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    inputs, data = load_inputs()
    if args.seed:
        predict(args.seed, inputs, data)
    elif args.summarize:
        summarize(inputs, data)
    else:
        parser.error("Choose --seed or --summarize")

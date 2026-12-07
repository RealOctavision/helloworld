"""Frozen-model probabilities and independent ID / canonical packet audits for the bridge."""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TEMPORAL = ROOT / "side_experiments/2026-11-05_temporal_robustness"
DATA = TEMPORAL / "mixed20"
FIRST = ROOT / "side_experiments/2026-11-05_mixed_nongoogle_transfer/mixed20"
REVIEW = ROOT / "experiments/2026-11-06_mixed20_paired_final/review"
CACHE = HERE / "signals"
MODELS = ("teacher", "prefix3")
SEEDS = (301, 302)
TARGETS = (13, 18)
DEV = ("202407", "202411", "202503")
TEST = ("202504", "202505", "may_S")
sys.path.insert(0, str(TEMPORAL))
import replay_core as replay

CLASSES = replay.read(TEMPORAL / "protocol.json")["cohorts"]["mixed20"]["classes"]
assert [CLASSES[i] for i in TARGETS] == ["google-drive", "google-imasdk"]


def setup():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.nnpack.set_flags(False)
    CACHE.mkdir(exist_ok=True)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, content):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def table(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def archive(path, **arrays):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def floats(x):
    return np.asarray(x, dtype="f4")


def input_path(tag):
    if tag in DEV:
        return DATA / f"val_{tag}.npz"
    if tag == "may_S":
        return REVIEW / "replication/S_May.npz"
    assert tag in TEST
    return ROOT / f"experiments/2026-11-01_student_improvements/evaluation_inputs/google_included20_{tag}.npz"


def base_fit_paths():
    return [*sorted(FIRST.glob("fit_*.npz")), *sorted(FIRST.glob("old_fit_*.npz")),
            *sorted(DATA.glob("history_*.npz")), *sorted(DATA.glob("recent_*.npz"))]


def fingerprints(x):
    """16B fixed-length BLAKE2b fingerprints of canonical little-endian int32 PPI rows."""
    out = np.empty(len(x), dtype="V16")
    for start in range(0, len(x), 2048):
        a = np.array(x[start:start + 2048], dtype="<i4", copy=True, order="C")
        active = a[:, 1] != 0
        a[:, 0] = np.clip(a[:, 0], 0, 65000)
        a[:, 2] = np.clip(a[:, 2], 1, 1500)
        a *= active[:, None]
        out[start:start + len(a)] = np.array(
            [hashlib.blake2b(row, digest_size=16).digest() for row in a], dtype="V16")
    return out


def feature_block(x):
    """Only first 30 packets; add nonlinear direction runs alongside score vectors."""
    # Fixed run descriptors are included equally in both matched sampling arms.
    direction = x[:, 1].astype("f4")
    valid = direction != 0
    size = x[:, 2].astype("f4") * valid
    delta = np.log1p(np.maximum(0, x[:, 0].astype("f4"))) * valid
    cols = [valid.sum(1), np.log1p(size.sum(1)), np.log1p((x[:, 0] * valid).sum(1))]
    for l, h in ((0, 5), (5, 10), (10, 20), (20, 30)):
        for sign in (-1, 1):
            mask = direction[:, l:h] == sign
            cols.extend([mask.sum(1), (size[:, l:h] * mask).sum(1) / 1500,
                         (delta[:, l:h] * mask).sum(1), (mask & (size[:, l:h] >= 1200)).sum(1)])
    boundaries = valid & np.column_stack([np.ones(len(x), dtype=bool),
                                          direction[:, 1:] != direction[:, :-1]])
    run = boundaries.cumsum(1)
    cols.append(boundaries.sum(1))
    for index in range(1, 7):
        mask = (run == index) & valid
        cols.extend([np.sum(direction * mask, 1), np.sum(size * mask, 1) / 1500,
                     np.sum(delta * mask, 1)])
    return np.column_stack([*cols, direction * size / 1500, delta]).astype("f4")


def lookup_days(ids, month):
    base = ROOT / "experiments/2026-10-28_data_audit"
    n = json.loads((base / "manifest.json").read_text())["selected_valid_rows"]
    meta = np.load(base / "meta.npy", mmap_mode="r")[:n]
    rows = meta[meta["day"] // 100 == int(month)]
    order = np.argsort(rows["id"])
    pos = order[np.searchsorted(rows["id"][order], ids)]
    np.testing.assert_array_equal(rows["id"][pos], ids)
    return rows["day"][pos]


def prepare(tag):
    p = input_path(tag)
    with np.load(p) as z:
        x, y, ids = [z[k] for k in ("X", "y", "id")]
        days = z["day"] if "day" in z else lookup_days(ids, tag)
        weights = z["weight"] if "weight" in z else np.ones(len(x), dtype="f4")
    keys = fingerprints(x)
    # Use void arrays for comparison, including hashes that may end in a zero byte.
    archive(CACHE / f"{tag}.npz", y=y, id=ids, day=days, weight=weights,
            key=keys, features=np.concatenate([feature_block(a) for a in np.array_split(x, max(1, len(x)//5000))]))
    dump(CACHE / f"{tag}.json", {"input": str(p.relative_to(ROOT)), "sha": sha(p), "n": len(y),
                                 "day_column": "source capture day; epoch days in July/November, YYYYMMDD in March–May",
                                 "feature_count": feature_block(x[:1]).shape[1], "weight_sum": float(weights.sum())})


def probability(tag, seed):
    p = input_path(tag)
    cache = CACHE / f"{tag}_{seed}.npz"
    if cache.exists():
        if sha(cache) != replay.read(cache.with_suffix(".json"))["sha256"]:
            raise RuntimeError(f"cache receipt mismatch: {cache}")
        return
    with np.load(p) as z:
        x, ids, y = z["X"], z["id"], z["y"]
    t, student = replay.Teacher("mixed20", seed), replay.Student("mixed20", seed, "prefix3")
    if tag in ("202407", "202411"):
        fp = DATA / f"features_val_{tag}_{seed}.npz"
        assert sha(fp) == replay.read(fp.with_suffix(".json"))["sha256"]
        with np.load(fp) as v:
            np.testing.assert_array_equal(v["id"], ids)
            scores = t.from_features(v["f"], v["q"])
        check = np.arange(0, len(x), max(1, len(x)//80))[:80]
        np.testing.assert_allclose(t.prob(x[check]), scores[check], atol=3e-5, rtol=2e-5)
    else:
        scores = t.prob(x)
    q = {"teacher": floats(scores), "prefix3": floats(student.prob(x))}
    if tag in ("202504", "202505"):
        old = DATA / f"confirmation/{tag}_reference_{seed}.npz"
        assert sha(old) == replay.read(old.with_suffix(".json"))["prediction_sha256"]
        with np.load(old) as d:
            np.testing.assert_array_equal(d["id"], ids)
            np.testing.assert_array_equal(d["y"], y)
            # Archived original used 2 CPU threads; record any ties/low-precision differences.
            agreement = {m: int(np.count_nonzero(q[m].argmax(1) != d[m])) for m in MODELS}
        assert max(agreement.values()) <= 5, agreement
    else:
        agreement = {}
    archive(cache, id=ids, **q)
    dump(cache.with_suffix(".json"), {"archive": p.name, "input": sha(p), "sha256": sha(cache),
                                      "argmax_mismatch_vs_historical": agreement,
                                      "min_probability": {m: float(q[m].min()) for m in MODELS}})
    print(tag, seed, agreement, flush=True)


def make_refs():
    ids, hashes = [], []
    for p in base_fit_paths():
        with np.load(p) as z:
            ids.append(z["id"])
            hashes.append(fingerprints(z["X"]))
    archive(CACHE / "base_fit.npz", id=np.unique(np.concatenate(ids)), key=np.unique(np.concatenate(hashes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["dev", "test"])
    args = parser.parse_args()
    setup()
    if args.phase == "test" and not (HERE / "selection.lock.json").exists():
        raise RuntimeError("lock before testing")
    datasets = DEV if args.phase == "dev" else TEST
    if args.phase == "dev" and not (CACHE / "base_fit.npz").exists():
        make_refs()
    for tag in datasets:
        rec = CACHE / f"{tag}.json"
        if not rec.exists() or replay.read(rec)["feature_count"] != feature_block(np.zeros((1, 3, 30), dtype="f4")).shape[1]:
            prepare(tag)
        for seed in SEEDS:
            probability(tag, seed)


if __name__ == "__main__":
    main()

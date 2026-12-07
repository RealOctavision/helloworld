"""Evaluate two frozen preservation candidates on historical W47 and the 2025 XS return panels."""
import argparse
import copy
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VINT = HERE.parent
MIDDLE = VINT / "middle_followup"
RETENTION = MIDDLE / "retention"
LOCAL = VINT / "local_followup"
sys.path[:0] = [str(RETENTION), str(MIDDLE)]
from evaluate_xs import read as read_xs
from train_middle import st, w44
from vintage_utils import W, keys, names, save, sha, load, dump
from fixed_assessment import save_csv
from contrasts import internal

ARMS = ("replay", "midpoint")
REFERENCES = ("raw_student", "block_ce", "raw_teacher", "residual_teacher")
METRICS = ("natural", "uniform", "accuracy")
PAIRS = [(a, b) for a in (*ARMS, "block_ce") for b in REFERENCES if a != b]
PAIRS.append(("replay", "midpoint"))
SERVICES = names("mixed20")


def read_panel(tag, seed):
    """Reuse the exact populations and locked parent/B predictions from the two earlier comparisons."""
    if tag == "W47":
        ip = LOCAL / "target_rows.npz"
        assert sha(ip) == load(LOCAL / "target_selection.json")["x_id_rank_row_sha"]
        with np.load(ip) as z, np.load(W / "design.npz") as design:
            x, ids, ix = z["X"], z["id"], z["row"]
            np.testing.assert_array_equal(ids, design["id"][ix])
            y, day = design["y20"][ix], design["day"][ix]
        assert len(np.unique(day)) == 7 and len(ids) == 100434
        reference = MIDDLE / "w47_predictions.npz"
        assert sha(reference) == load(MIDDLE / "w47_predictions_lock.json")["file_sha"]
        with np.load(reference) as z:
            np.testing.assert_array_equal(ids, z["id"])
            pred = {arm: z[f"{arm}_s{seed}"] for arm in REFERENCES}
        weights, keep = np.ones(len(y)), np.ones(len(y), dtype=bool)
    else:
        x, y, ids, day, weights, keep, _ = read_xs(tag, seed)
        ref = RETENTION / f"{tag}_s{seed}.npz"
        assert sha(ref) == load(RETENTION / f"receipt_{seed}.json")["outputs"][ref.name]
        with np.load(ref) as z:
            np.testing.assert_array_equal(z["id"], ids)
            pred = {arm: z[arm] for arm in REFERENCES}
    assert min(np.bincount(y, minlength=20)) > 0
    return x, y.astype("i8"), ids, day, weights, keep, pred


def overlap(x, ppi):
    return np.concatenate([np.isin(keys(x[lo:lo + 8192]), ppi)
                           for lo in range(0, len(x), 8192)])


def add_scores(tag, seed, group, mask, y, w, day, pred, summary, services, effects):
    y, w = y[mask], w[mask]
    dates, day_index = np.unique(day[mask], return_inverse=True)
    n = len(dates)
    rngseed, reps = (20221147, 4000) if tag == "W47" else (20261107, 1000)
    multiplicity = np.vstack([np.ones(n), np.random.default_rng(rngseed).multinomial(n, np.ones(n)/n, reps)])
    bootstrap_scores = {}
    for arm, labels in pred.items():
        daily = np.bincount((day_index * 20 + y) * 20 + labels[mask].astype("i8"),
                            weights=w, minlength=n * 400).reshape(n, 400)
        confusion = (multiplicity @ daily).reshape(-1, 20, 20)
        metrics = {metric: 100 * arr for metric, arr in internal(confusion, None).items()}
        bootstrap_scores[arm] = metrics
        summary.append(dict(panel=tag, seed=seed, subset=group, arm=arm, n=len(y), weighted_n=w.sum(),
                            **{m: metrics[m][0] for m in METRICS}))
        c = confusion[0]
        row, col, tp = c.sum(1), c.sum(0), c.diagonal()
        normalized = c / row[:, None]
        uf = 200 * normalized.diagonal() / (1 + normalized.sum(0))
        raw = np.bincount(y * 20 + labels[mask].astype("i8"), minlength=400).reshape(20, 20)
        for j, service in enumerate(SERVICES):
            services.append(dict(panel=tag, seed=seed, subset=group, arm=arm, service=service,
                                 observed=int(raw[j].sum()), true_positive=int(raw[j,j]),
                                 weighted_support=row[j], weighted_alerts=col[j], weighted_tp=tp[j],
                                 natural=200 * tp[j] / (row[j] + col[j]), uniform=uf[j]))
    for arm, ref in PAIRS:
        for m in METRICS:
            change = bootstrap_scores[arm][m] - bootstrap_scores[ref][m]
            finite = np.isfinite(change[1:])
            assert finite.all()
            lo, hi = np.quantile(change[1:], (.025, .975))
            effects.append(dict(panel=tag, seed=seed, subset=group, arm=arm, reference=ref, metric=m,
                                delta_pp=change[0], day_lo=lo, day_hi=hi, dates=n, resamples=reps))


def verify_reference(tag, seed, summary):
    if tag == "W47":
        with (LOCAL / "all.csv").open() as f:
            refs = {row["arm"]: row for row in csv.DictReader(f) if int(row["seed"]) == seed}
        keys_ref = ("ordinary", "uniform", "accuracy")
        scale = 100
    else:
        with (RETENTION / f"{tag}_s{seed}_scores.csv").open() as f:
            refs = {row["arm"]: row for row in csv.DictReader(f) if row["subset"] == "exclude_seen"}
        keys_ref, scale = METRICS, 1
    for row in summary:
        if row["subset"] == "strict" and row["arm"] in REFERENCES:
            expected = [float(refs[row["arm"]][m]) * scale for m in keys_ref]
            np.testing.assert_allclose([row[m] for m in METRICS], expected, atol=1e-8, rtol=0)


@torch.inference_mode()
def run(seed):
    st.setup()
    lockfile = HERE / "models_lock.json"
    lock = load(lockfile)
    replay_path = HERE / f"replay_inputs_s{seed}.npz"
    assert sha(replay_path) == lock["seeds"][str(seed)]["source"]["file_sha"]
    with np.load(replay_path) as z:
        replay_ids = z["id"]
        replay_ppi = np.unique(keys(z["X"]))
    purchase_ppi = np.unique(keys(w44()[0]))
    source = st.load(seed, "expanded_KD")
    assert st.weights_hash(source) == lock["seeds"][str(seed)]["parent_state_sha"]
    models = {}
    for arm in ARMS:
        path = HERE / f"{arm}_s{seed}.pt"
        assert sha(path) == lock["artifacts"][path.name]
        model = copy.deepcopy(source).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        assert sum(p.numel() for p in model.parameters()) == 443528
        models[arm] = model
    coverage = {}
    outputs = []
    for tag in ("W47", "202505", "202504"):
        x, y, ids, day, weights, keep, pred = read_panel(tag, seed)
        w44_seen = overlap(x, purchase_ppi)
        strict = keep & ~w44_seen
        source_ids = np.isin(ids, replay_ids)
        source_ppi = overlap(x, replay_ppi)
        source_seen = source_ppi if tag == "W47" else (source_ppi | source_ids)
        coverage[tag] = dict(n=len(ids), original_excluded=int((~keep).sum()), w44_ppi=int(w44_seen.sum()),
                             replay_id_numeric=int(source_ids.sum()), replay_ppi=int(source_ppi.sum()),
                             additional_replay_excluded=int((source_seen & strict).sum()),
                             shared_id_namespace=tag != "W47")
        for arm, model in models.items():
            q = st.rc.infer(model, x)
            assert q.shape == (len(x), 20) and np.isfinite(q).all()
            pred[arm] = q.argmax(1).astype("u1")
        predfile = HERE / f"pred_{tag}_s{seed}.npz"
        save(predfile, id=ids, strict=strict, strict_no_replay=strict & ~source_seen,
             **{a: pred[a] for a in ARMS})
        summary, per_service, effects = [], [], []
        for group, mask in (("strict",strict), ("strict_no_replay", strict & ~source_seen)):
            add_scores(tag, seed, group, mask, y, weights, day, pred, summary, per_service, effects)
        verify_reference(tag, seed, summary)
        outputs.append(predfile)
        for key, values in (("scores",summary), ("services",per_service), ("effects",effects)):
            dest = HERE / f"{key}_{tag}_s{seed}.csv"
            save_csv(dest, values)
            outputs.append(dest)
        print(tag, seed, coverage[tag], [(v["arm"], round(v["uniform"], 3)) for v in summary if v["subset"] == "strict"], flush=True)
    dump(HERE / f"evaluation_s{seed}.json",
         dict(utc=datetime.now(timezone.utc).isoformat(), program=sha(Path(__file__)), models=sha(lockfile),
              seed=seed, coverage=coverage, outputs={p.name: sha(p) for p in outputs}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=[301,302])
    run(parser.parse_args().seed)

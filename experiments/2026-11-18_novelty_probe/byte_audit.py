"""Retrospective monthly label-audit simulation on the fixed ORIG cohort."""
import hashlib
import json
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "2026-11-18_report_followup" / "remote"
CLASSES = 53
REPEATS = 200


def read_verified(path, expected):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"Input differs from the saved cohort: {path}")
    return np.load(path)


def inclusion(size, budget):
    # Certainty selection for very large flows, then PPS on the remainder.
    probabilities = np.zeros(len(size))
    active = np.arange(len(size))
    left = budget
    while left:
        candidate = left * (size[active] / size[active].sum())
        certain = candidate >= 1
        if not certain.any():
            probabilities[active] = candidate
            break
        probabilities[active[certain]] = 1
        left -= int(certain.sum())
        active = active[~certain]
    assert np.all((probabilities > 0) & (probabilities <= 1))
    assert abs(probabilities.sum() - budget) < 1e-8
    return probabilities


def simplex(rows):
    """Closest nonnegative share vector summing to one in Euclidean distance."""
    ordered = np.sort(rows, axis=1)[:, ::-1]
    offset = (ordered.cumsum(1) - 1) / np.arange(1, CLASSES + 1)
    k = (ordered > offset).sum(1) - 1
    return np.maximum(rows - offset[np.arange(len(rows)), k, None], 0)


def summary(estimates, truth):
    result = {}
    for key, values in (("raw", estimates), ("simplex", simplex(estimates))):
        error = 50 * np.abs(values - truth).sum(1)
        result[key] = {"mean": float(np.mean(error)), "p10_p90": np.quantile(error, [.1, .9]).tolist()}
    return result


def evaluate(data, early, final):
    months = np.unique(data["month"])
    results = {}
    for budget in (100, 500):
        monthly, annual = {}, {}
        total_bytes = float(data["bytes"].sum())
        overall_truth = np.zeros(CLASSES)
        for month in months:
            rng = np.random.default_rng(87001 + int(month))
            idx = rng.permutation(np.flatnonzero(data["month"] == month))
            byte = data["bytes"][idx].astype(float)
            y, pre, post = data["y"][idx], early[idx], final[idx]
            month_bytes = byte.sum()
            truth = np.bincount(y, weights=byte, minlength=CLASSES) / month_bytes
            baseline = np.bincount(post, weights=byte, minlength=CLASSES) / month_bytes
            estimates = {"model": np.tile(baseline, (REPEATS, 1))}
            sizes = {
                "uniform": np.ones(len(idx)),
                "bytes": np.maximum(1, byte),
                "bytes_disagree": np.maximum(1, byte) * np.where(pre != post, 3., 1.),
            }
            # Practical deterministic alternatives: review the largest predicted
            # impact flows and change only their own labels in the byte table.
            for key in ("bytes", "bytes_disagree"):
                top = np.argsort(-sizes[key], kind="stable")[:budget]
                delta = (np.bincount(y[top], weights=byte[top], minlength=CLASSES)
                         - np.bincount(post[top], weights=byte[top], minlength=CLASSES))
                estimates["top_" + key] = np.tile(baseline + delta / month_bytes, (REPEATS, 1))
            offsets = rng.random(REPEATS)
            for policy, size in sizes.items():
                pi = inclusion(size, budget)
                cumulative = pi.cumsum()
                cumulative[-1] = budget
                sample = np.searchsorted(cumulative, offsets[:, None] + np.arange(budget), side="right")
                assert np.all(np.diff(sample, axis=1) > 0)
                corrected, direct = [], []
                for ids in sample:
                    weight = byte[ids] / (pi[ids] * month_bytes)
                    actual = np.bincount(y[ids], weights=weight, minlength=CLASSES)
                    predicted = np.bincount(post[ids], weights=weight, minlength=CLASSES)
                    corrected.append(baseline + actual - predicted)
                    direct.append(actual)
                estimates[policy] = np.array(corrected)
                if policy == "bytes":
                    estimates["bytes_labels_only"] = np.array(direct)
            share = month_bytes / total_bytes
            overall_truth += share * truth
            monthly[int(month)] = {k: summary(v, truth) for k, v in estimates.items()}
            for name, values in estimates.items():
                annual.setdefault(name, np.zeros((REPEATS, CLASSES)))
                annual[name] += values * share
        results[budget] = {
            "months": monthly,
            "period": {k: summary(v, overall_truth) for k, v in annual.items()},
            "mean_month_raw": {k: float(np.mean([m[k]["raw"]["mean"] for m in monthly.values()]))
                               for k in annual},
            "mean_month_simplex": {k: float(np.mean([m[k]["simplex"]["mean"] for m in monthly.values()]))
                                   for k in annual},
        }
    return results


def original():
    cohort = BASE / "fresh"
    pred = BASE / "fresh_results"
    hashes = json.loads((cohort / "ready.json").read_text())["files_sha256"]
    predictions = json.loads((pred / "complete.json").read_text())["prediction_sha256"]
    data = {k: read_verified(cohort / f"{k}.npy", hashes[k]) for k in ("y", "month", "bytes")}
    early, final = [read_verified(pred / f"{k}.npy", predictions[k]) for k in ("initial", "always")]
    assert data["y"].shape == data["month"].shape == data["bytes"].shape == early.shape == final.shape
    result = evaluate(data, early, final)
    assert abs(result[500]["period"]["model"]["raw"]["mean"] - 3.56) <= .005
    (HERE / "byte_results.json").write_text(json.dumps(result, indent=2) + "\n")
    for k, d in result.items():
        print(k, "mean monthly error", d["mean_month_raw"], "pooled period",
              {name: v["raw"]["mean"] for name, v in d["period"].items()})


def temporal():
    matched = BASE / "matched"
    old = json.loads((BASE / "temporal_operations.json").read_text())
    with np.load(BASE / "temporal_raw_bytes.npz") as source:
        assert np.array_equal(source["id"], np.load(matched / "test/id.npy"))
        data = {"bytes": source["bytes"]}
    for k in ("y", "month"):
        data[k] = np.load(matched / "test" / f"{k}.npy")
    results = {}
    for seed, folder in zip(("9511", "9512", "9513"), ("results", "results_s9512", "results_s9513")):
        paths = [matched / folder / "past" / model / "predictions.npy" for model in ("first30", "whole")]
        early, final = [read_verified(p, old["prediction_sha256"][str(p.relative_to(BASE))]) for p in paths]
        result = evaluate(data, early, final)
        baseline = old["seeds"][seed]["past"]["whole"]["overall"]["byte_share_error"]
        assert abs(result[500]["period"]["model"]["raw"]["mean"] - 100 * baseline) < 1e-10
        results[seed] = result
    (HERE / "byte_temporal.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--temporal", action="store_true")
    if parser.parse_args().temporal:
        temporal()
    else:
        original()

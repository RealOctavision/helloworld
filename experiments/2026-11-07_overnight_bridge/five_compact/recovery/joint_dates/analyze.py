"""Conditional date uncertainty for the same five paired teachers and students."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
RECOVERY = HERE.parent
COMPACT = RECOVERY.parent
STUDY = COMPACT.parent
ROOT = STUDY.parents[1]
MONTHS = ("S_April", "S_May")
SEEDS = tuple(range(301, 306))
ARMS = ("rank72_KD", "direct_recovery", "trained_recovery")
REPETITIONS = 20000
RNG_SEED = 202611071017


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_truth(month):
    if month == "S_April":
        source = STUDY / "unseen_april/s_202504.npz"
        assert sha(source) == read(source.parent / "sample.json")["sample"]
        protocol = ROOT / "side_experiments/2026-11-05_temporal_robustness/protocol.json"
        codes = read(protocol)["cohorts"]["mixed20"]["codes"]
        mapping = np.full(53, -1)
        mapping[codes] = np.arange(20)
        with np.load(source) as sample:
            labels = mapping[sample["y"]]
            selected = labels >= 0
            return tuple(sample[key][selected] for key in ("id", "day", "weight")) + (labels[selected],)
    source = ROOT / "experiments/2026-11-06_mixed20_paired_final/review/replication/S_May.npz"
    assert sha(source) == read(source.parent / "manifest.json")["data_hashes"]["S_May"]
    with np.load(source) as sample:
        return tuple(sample[key] for key in ("id", "day", "weight", "y"))


def daily_statistics(labels, predictions, weights, date_index, n_days):
    # For weighted macro-F1, TP, actual support and predicted support suffice.
    code = date_index * 20
    correct = labels == predictions
    bins = n_days * 20
    actual = np.bincount(code + labels, weights=weights, minlength=bins)
    predicted = np.bincount(code + predictions, weights=weights, minlength=bins)
    tp = np.bincount((code + labels)[correct], weights=weights[correct], minlength=bins)
    return np.concatenate([tp.reshape(n_days, 20), (actual + predicted).reshape(n_days, 20)], axis=1)


def f1(stats, date_counts):
    sums = date_counts @ stats
    numer = 2 * sums[:, :20]
    denom = sums[:, 20:]
    return 100 * np.divide(numer, denom, out=np.zeros_like(numer), where=denom > 0).mean(axis=1)


def multiplicities(rng, n_days, block):
    n_blocks = (n_days + block - 1) // block
    anchors = rng.integers(0, n_days, size=(REPETITIONS, n_blocks, 1))
    draws = ((anchors + np.arange(block)) % n_days).reshape(REPETITIONS, -1)[:, :n_days]
    keys = draws + np.arange(REPETITIONS)[:, None] * n_days
    counts = np.bincount(keys.ravel(), minlength=REPETITIONS * n_days).reshape(REPETITIONS, n_days)
    assert (counts.sum(axis=1) == n_days).all()
    return counts.astype("f8")


def run():
    observed = []
    boot = {b: [] for b in (3, 1)}
    rng = {b: np.random.default_rng(RNG_SEED + b) for b in boot}
    info = []
    files = {}
    for month in MONTHS:
        ids, days, weights, labels = load_truth(month)
        dates, index = np.unique(days, return_inverse=True)
        assert np.all(np.diff(dates) == 1)
        counts = {b: multiplicities(rng[b], len(dates), b) for b in boot}
        counts[0] = np.ones((1, len(dates)))
        base_checks = read(COMPACT / f"{month}_verification.json")["outputs"]
        recovery_checks = read(RECOVERY / f"{month}_verification.json")["outputs"]
        with (RECOVERY / f"{month}_metrics.csv").open() as stream:
            reference = {(int(r["seed"]), r["arm"]): float(r["gap_natural"]) * 100
                         for r in csv.DictReader(stream) if r["subset"] == "all"}
        for seed in SEEDS:
            base = COMPACT / f"predictions/{month}/s{seed}.npz"
            other = RECOVERY / f"predictions/{month}/s{seed}.npz"
            preds = {}
            for file, expected, fields in ((base, base_checks, ("teacher", ARMS[0])),
                                            (other, recovery_checks, ARMS[1:])):
                assert sha(file) == expected[str(seed)]
                files[str(file.relative_to(STUDY))] = expected[str(seed)]
                with np.load(file) as data:
                    np.testing.assert_array_equal(data["id"], ids)
                    np.testing.assert_array_equal(data["y"], labels)
                    preds.update({arm: data[arm] for arm in fields})
            stats = {k: daily_statistics(labels, p, weights, index, len(dates)) for k, p in preds.items()}
            scores = {b: {k: f1(stat, mult) for k, stat in stats.items()} for b, mult in counts.items()}
            for arm in ARMS:
                point = (scores[0]["teacher"] - scores[0][arm]).item()
                np.testing.assert_allclose(point, reference[seed, arm], rtol=0, atol=1e-9)
                info.append({"month": month, "days": len(dates), "rows": len(ids), "seed": seed, "arm": arm})
                observed.append(point)
                for b in boot:
                    boot[b].append(scores[b]["teacher"] - scores[b][arm])
    observed = np.asarray(observed)
    output = []
    results = {}
    for block, draws in boot.items():
        samples = np.stack(draws, axis=1)
        maxima = np.max(observed - samples, axis=1)
        common = float(np.quantile(maxima, 0.95))
        upper = observed + common
        results[str(block)] = {"common_uplift_pp": common, "by_arm": {}}
        for arm in ARMS:
            pick = np.array([r["arm"] == arm for r in info])
            results[str(block)]["by_arm"][arm] = {
                "max_gap_pp": float(observed[pick].max()), "max_joint_upper_pp": float(upper[pick].max()),
                "point_pass_of_10": int((observed[pick] <= 2).sum()), "upper_pass_of_10": int((upper[pick] <= 2).sum())
            }
        output.extend({**row, "block_days": block, "gap_pp": point, "simultaneous_upper_pp": limit}
                      for row, point, limit in zip(info, observed, upper))
    with (HERE / "joint_bounds.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)
    provenance = dict(draws=REPETITIONS, seed=RNG_SEED, design_sha256=sha(HERE / "PLAN.md"),
                      code_sha256=sha(Path(__file__)), conditional_date_results=results,
                      fixed_predictions_sha256=files, csv_sha256=sha(HERE / "joint_bounds.csv"))
    (HERE / "results.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()

"""Does learning which prediction pairs waste bytes beat reviewing the largest flows?

One fifth of the monthly budget supplies labels for a pilot. All policies in the
paired comparison share those rows. No labels outside the budget inform the ranking.
"""
import json
from collections import defaultdict

import numpy as np

from byte_audit import BASE, CLASSES, HERE, inclusion, read_verified

REPEATS = 100


def share_error(estimated_bytes, true_bytes):
    return 50 * np.abs(estimated_bytes - true_bytes).sum() / true_bytes.sum()


def correction(ids, y, final, byte):
    return (np.bincount(y[ids], weights=byte[ids], minlength=CLASSES)
            - np.bincount(final[ids], weights=byte[ids], minlength=CLASSES))


def expected_share_gain(pilot_pair, pilot_final, pilot_y, pilot_weight, left_pair,
                        byte, pair_rate):
    """Expected drop in half the L1 byte error after a single direct correction."""
    # Pilot rows are already corrected. Estimate the remaining signed error.
    excess = (np.bincount(pilot_final, weights=pilot_weight, minlength=CLASSES)
              - np.bincount(pilot_y, weights=pilot_weight, minlength=CLASSES))
    first, post = np.divmod(left_pair, CLASSES)
    mistakes = pilot_final != pilot_y
    # For a wrong prediction, shrink the conditional destination toward the
    # pilot's error destinations and, if different, the early prediction.
    dest = np.bincount(pilot_y[mistakes], minlength=CLASSES).astype(float) + .5
    dest /= dest.sum()
    gains = np.minimum(byte, np.maximum(0., excess[post])) - byte
    denominator = np.zeros(len(byte))
    other_gain = np.zeros(len(byte))
    by_pair = np.bincount(pilot_pair[mistakes] * CLASSES + pilot_y[mistakes],
                          minlength=CLASSES ** 3).reshape(CLASSES ** 2, CLASSES)
    for label in range(CLASSES):
        # Four prior votes; split equally between an early rival and general
        # error destinations on disagreements. Exclude the original prediction.
        general_weight = np.where(first != post, 2., 4.)
        prob_mass = (by_pair[left_pair, label] + general_weight * dest[label]
                     + 2. * ((first != post) & (first == label)))
        prob_mass *= (post != label)
        denominator += prob_mass
        if excess[label] < 0:
            other_gain += prob_mass * np.minimum(byte, -excess[label])
    return pair_rate[left_pair] * (gains + other_gain / denominator)


def test_month(byte, early, final, y, budget, month):
    # Random tie order shared by all arms. For each pair, its first 'budget'
    # largest rows suffice, even if the pilot consumes some of them.
    rng = np.random.default_rng(3681 + int(month))
    perm = rng.permutation(len(y))
    byte, early, final, y = (arr[perm] for arr in (byte, early, final, y))
    pair = early.astype("int64") * CLASSES + final
    disagree = (early != final).astype("int64")
    post_status = 2 * final.astype("int64") + disagree
    order = np.lexsort((-byte, pair))
    groups = np.split(order, np.flatnonzero(np.diff(pair[order])) + 1)
    candidates = np.concatenate([g[:budget] for g in groups])
    pilot_size = budget // 5
    pi = inclusion(np.maximum(1, byte), pilot_size)
    cumulative = pi.cumsum()
    cumulative[-1] = pilot_size
    truth = np.bincount(y, weights=byte, minlength=CLASSES)
    model = np.bincount(final, weights=byte, minlength=CLASSES)
    pair_disagrees = (np.arange(CLASSES ** 2) // CLASSES != np.arange(CLASSES ** 2) % CLASSES).astype(int)
    errors = defaultdict(list)
    for offset in rng.random(REPEATS):
        pilot = np.searchsorted(cumulative, np.arange(pilot_size) + offset, side="right")
        assert len(np.unique(pilot)) == pilot_size
        wrong = (y[pilot] != final[pilot]).astype(float)
        overall = (wrong.sum() + .5) / (len(wrong) + 1)
        by_status = np.bincount(disagree[pilot], minlength=2)
        status_rate = ((np.bincount(disagree[pilot], weights=wrong, minlength=2) + 4 * overall)
                       / (by_status + 4))
        post_count = np.bincount(final[pilot], minlength=CLASSES)
        post_rate = ((np.bincount(final[pilot], weights=wrong, minlength=CLASSES) + 4 * overall)
                     / (post_count + 4))
        status_index = post_status[pilot]
        post_status_rate = ((np.bincount(status_index, weights=wrong, minlength=2 * CLASSES)
                             + 4 * status_rate[np.arange(2 * CLASSES) % 2])
                            / (np.bincount(status_index, minlength=2 * CLASSES) + 4))
        support = np.bincount(pair[pilot], minlength=CLASSES ** 2)
        pair_rate = ((np.bincount(pair[pilot], weights=wrong, minlength=CLASSES ** 2)
                      + 4 * status_rate[pair_disagrees]) / (support + 4))
        left = candidates[~np.isin(candidates, pilot)]
        score_by_policy = {
            "largest": byte[left],
            "fixed_disagreement": byte[left] * (1 + 2 * disagree[left]),
            "learned_disagreement": byte[left] * status_rate[disagree[left]],
            "learned_final": byte[left] * post_rate[final[left]],
            "learned_final_status": byte[left] * post_status_rate[post_status[left]],
            "learned_pair": byte[left] * pair_rate[pair[left]],
        }
        signed = expected_share_gain(pair[pilot], final[pilot], y[pilot],
                                     byte[pilot] * (1/pi[pilot] - 1), pair[left], byte[left], pair_rate)
        # Rank positive expected reductions first. Where these run out, use the
        # expected incorrectly assigned bytes. This is one batch after the pilot.
        gain_order = np.lexsort((left, -score_by_policy["learned_pair"], -np.maximum(0., signed)))
        audited = model + correction(pilot, y, final, byte)
        for policy, scores in score_by_policy.items():
            chosen = left[np.lexsort((left, -scores))[:budget - pilot_size]]
            estimate = audited + correction(chosen, y, final, byte)
            errors[policy].append(share_error(estimate, truth))
        chosen = left[gain_order[:budget - pilot_size]]
        errors["signed_gain"].append(share_error(audited + correction(chosen, y, final, byte), truth))
    return {k: float(np.mean(v)) for k, v in errors.items()}


def evaluate(y, months, byte, early, final):
    result = {}
    for budget in (100, 500):
        per_month = {}
        for month in np.unique(months):
            indices = np.flatnonzero(months == month)
            per_month[int(month)] = test_month(byte[indices].astype(float), early[indices],
                                              final[indices], y[indices], budget, month)
        result[budget] = {"months": per_month, "monthly_mean": {
            key: float(np.mean([d[key] for d in per_month.values()]))
            for key in next(iter(per_month.values()))}}
    return result


if __name__ == "__main__":
    cohort, pred = BASE / "fresh", BASE / "fresh_results"
    hashes = json.loads((cohort / "ready.json").read_text())["files_sha256"]
    ph = json.loads((pred / "complete.json").read_text())["prediction_sha256"]
    y, months, byte = [read_verified(cohort / f"{k}.npy", hashes[k]) for k in ("y", "month", "bytes")]
    early, final = [read_verified(pred / f"{k}.npy", ph[k]) for k in ("initial", "always")]
    output = {"orig": evaluate(y, months, byte, early, final)}
    matched = BASE / "matched"
    ph = json.loads((BASE / "temporal_operations.json").read_text())["prediction_sha256"]
    with np.load(BASE / "temporal_raw_bytes.npz") as source:
        assert np.array_equal(source["id"], np.load(matched / "test/id.npy"))
        byte = source["bytes"]
    y, months = [np.load(matched / "test" / f"{k}.npy") for k in ("y", "month")]
    for folder in ("results", "results_s9512", "results_s9513"):
        paths = [matched / folder / "past" / m / "predictions.npy" for m in ("first30", "whole")]
        early, final = [read_verified(p, ph[str(p.relative_to(BASE))]) for p in paths]
        output[folder] = evaluate(y, months, byte, early, final)
    (HERE / "budgeted_results.json").write_text(json.dumps(output, indent=2) + "\n")

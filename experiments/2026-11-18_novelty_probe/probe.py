"""Compare monthly updates and label selection on the existing stratified ORIG sample.

Run from the project root using the same Python environment as pairwise_quic.
All acquisition methods use the same model to request labels. The next month's
labels and weights are used only in scoring. No search over the evaluation months.
"""
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-11-18_pairwise_quic"))
from compare import CACHE, load, prior
from pair_repair import B, C, POSITIONS, PairRepair, fit_packet_update, head_fit

SEEDS = ("results", "results_s9512", "results_s9513")
N_LABELS = 500


def interleave(groups, rng):
    """Take one item from each nonempty group per round."""
    queues = deque(deque(groups[k]) for k in rng.permutation(list(groups)))
    ordered = []
    while queues:
        queue = queues.popleft()
        ordered.append(queue.popleft())
        if queue:
            queues.append(queue)
    return ordered


def select_rows(logits, month):
    rng = np.random.default_rng(6419 + month)
    order = np.argsort(-logits, axis=1, kind="stable")
    first, second = order[:, 0], order[:, 1]
    idx = np.arange(len(order))
    margin = logits[idx, first] - logits[idx, second]
    # Identical first-class rotation and class quotas for the three balanced policies.
    groups = {}
    for label in np.unique(first):
        rows = idx[first == label]
        by_margin = rows[np.argsort(margin[rows], kind="stable")]
        rivals = {r: by_margin[second[by_margin] == r] for r in np.unique(second[rows])}
        groups[label] = (rng.permutation(rows), by_margin, interleave(rivals, rng))
    selected = {"random500": rng.choice(len(idx), N_LABELS, replace=False)}
    for col, policy in enumerate(("predicted500", "margin500", "rivals500")):
        pool = {k: values[col] for k, values in groups.items()}
        selected[policy] = np.array(interleave(pool, np.random.default_rng(month))[:N_LABELS])
    for rows in selected.values():
        assert len(np.unique(rows)) == N_LABELS
    return selected


def direct_logit_pairs(support, edges, query, base):
    """Ordinary binary logistic residual on one-hot position/direction/size bins.

    Matches the existing pair selector, frozen-score offset, update strength,
    L2 penalty and clipping. A separate weight per occupied bin and position
    replaces class-density ratios. Uses only the recent month's labels.
    """
    keys = support["t"] + B * np.arange(POSITIONS)
    qkeys = query["t"] + B * np.arange(POSITIONS)
    y, z = support["y"], support["z"]
    offset = np.log((np.bincount(y, minlength=C) + .1) / prior)
    leading = base.argmax(1)
    output = base.copy()
    for edge in edges:
        a, b = edge.a, edge.b
        fit_rows = (y == a) | (y == b)
        cols, encoded = np.unique(keys[fit_rows].ravel(), return_inverse=True)
        indices = encoded.reshape(-1, POSITIONS)
        targets = (y[fit_rows] == a).astype(float)
        fixed = z[fit_rows, a] - z[fit_rows, b] + offset[a] - offset[b]

        def objective(beta):
            value = fixed + beta[indices].sum(1)
            errors = expit(value) - targets
            gradient = np.bincount(indices.ravel(), weights=np.repeat(errors, POSITIONS),
                                   minlength=len(cols))
            return (np.sum(np.logaddexp(0, value) - targets * value) + 6 * (beta @ beta),
                    gradient + 12 * beta)

        fit = minimize(objective, np.zeros(len(cols)), jac=True, method="L-BFGS-B",
                       options={"maxiter": 100})
        if not fit.success:
            raise RuntimeError(fit.message)
        table = np.zeros(POSITIONS * B)
        table[cols] = fit.x
        rows = np.flatnonzero((leading == a) | (leading == b))
        change = .5 * np.clip(table[qkeys[rows]].sum(1), -8, 8)
        rival = np.where(leading[rows] == a, b, a)
        output[rows, rival] += np.where(rival == a, change, -change)
    return output


def day_counts(query, pred, day):
    y, weights = query["y"], query["w"]
    cm = np.bincount((day * C + y) * C + pred, weights=weights,
                     minlength=(day.max() + 1) * C * C).reshape(-1, C, C)
    return np.stack([cm.diagonal(axis1=1, axis2=2), cm.sum(1) + cm.sum(2)], axis=2)


def run_month(month):
    natural = load(month - 1, "natural", SEEDS[0])
    selected = select_rows(natural["z"], month)
    day = np.load(CACHE / f"{month}_fresh_days.npy")
    counts, support_log = {}, {}
    query_size = {}
    for seed in SEEDS:
        natural = load(month - 1, "natural", seed)
        archive = load(202412, "quota", seed)
        query = load(month, "fresh", seed)
        query_size = {"rows": len(day), "represented_rows": int(round(sum(query["w"]))),
                      "days": int(day.max() + 1)}
        cohorts = {"quota2000": load(month - 1, "quota", seed), "natural2000": natural}
        for name, idx in selected.items():
            cohorts[name] = {k: v[idx] for k, v in natural.items()}
        for name, support in cohorts.items():
            h, z, t = (query[k] for k in ("h", "z", "t"))
            common = fit_packet_update(support, prior).predict(h, z, t)
            pairs = PairRepair(support, archive, prior)
            scores = {"head": head_fit(support, prior)(query), "packet": common,
                      "pair": pairs.predict(t, common, .5)}
            if len(support["y"]) == 2000:
                scores["direct"] = direct_logit_pairs(support, pairs.edges, query, common)
                scores["recent"] = PairRepair(support, archive, prior, use_shift=False).predict(t, common, .5)
            support_log.setdefault(name, {"n": len(support["y"]),
                                        "labels": np.bincount(support["y"], minlength=C).tolist(),
                                        "edges": []})["edges"].append(len(pairs.edges))
            for model, logits in scores.items():
                key = f"{name}/{model}"
                counts.setdefault(key, []).append(day_counts(query, logits.argmax(1), day))
    days = query_size["days"]
    rng = np.random.default_rng(10853 + month)
    draws = rng.multinomial(days, np.full(days, 1 / days), size=2000)
    values, boot = {}, {}
    for key, runs in counts.items():
        tables = np.array(runs)
        point = tables.sum(axis=1)
        f1 = 200 * point[:, :, 0] / np.maximum(1, point[:, :, 1])
        values[key] = {"mean": float(f1.mean()), "seeds": f1.mean(1).tolist(),
                       "class_f1": f1.mean(0).tolist()}
        boot[key] = (200 * (draws @ tables[:, :, :, 0]) /
                     np.maximum(1, draws @ tables[:, :, :, 1])).mean(axis=(0, 2))
    comparisons = [(f"{name}/pair", f"{name}/{model}")
                   for name in support_log for model in ("head", "packet")]
    comparisons += [(f"{name}/pair", f"{name}/{model}")
                    for name in ("quota2000", "natural2000") for model in ("direct", "recent")]
    comparisons += [(f"{name}/pair", f"{other}/pair")
                    for name, other in (("quota2000", "natural2000"),
                                        ("predicted500", "random500"),
                                        ("margin500", "predicted500"),
                                        ("rivals500", "random500"),
                                        ("rivals500", "predicted500"),
                                        ("rivals500", "margin500"))]
    deltas = {}
    for a, b in comparisons:
        deltas[f"{a} minus {b}"] = {
            "mean": values[a]["mean"] - values[b]["mean"],
            "day_interval": np.quantile(boot[a] - boot[b], [.025, .975]).tolist()}
    return {"query": query_size, "support": support_log, "scores": values, "deltas": deltas,
            "requested_rows_in_pool": {k: v.tolist() for k, v in selected.items()}}


if __name__ == "__main__":
    results = {}
    for month in (202504, 202505):
        results[month] = run_month(month)
        print(month, {k: round(v["mean"], 3) for k, v in results[month]["scores"].items()}, flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n")

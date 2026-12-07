"""Post-hoc check: same old and recent samples, same pair weights, different inputs."""
import json

import numpy as np

from compare import CACHE, load, prior, score, write
from pair_repair import C, PairRepair, fit_packet_update


def day_counts(y, prediction, w, day):
    index = day * C * C + y * C + prediction
    cm = np.bincount(index, weights=w, minlength=(day.max() + 1) * C * C)
    cm = cm.reshape(-1, C, C)
    return cm.diagonal(axis1=1, axis2=2), cm.sum(1) + cm.sum(2)


def main():
    results = {}
    for month in (202504, 202505):
        day = np.load(CACHE / f"{month}_fresh_days.npy")
        days = int(day.max() + 1)
        draws = np.random.default_rng(44107).multinomial(days, [1 / days] * days, size=1500)
        boot = {"change": [], "levels": []}
        scores = []
        for seed in ("results", "results_s9512", "results_s9513"):
            support = load(month - 1, "quota", seed)
            archive = load(202412, "quota", seed)
            query = load(month, "fresh", seed)
            adapter = fit_packet_update(support, prior)
            logits = adapter.predict(query["h"], query["z"], query["t"])
            row = {}
            for key, mode in (("levels", "levels"), ("change", True)):
                pairs = PairRepair(support, archive, prior, use_shift=mode)
                prediction = pairs.predict(query["t"], logits, .5).argmax(1)
                row[key] = score(query["y"], prediction, query["w"])["f1"]
                tp, denominator = day_counts(query["y"], prediction, query["w"], day)
                boot[key].append((200 * (draws @ tp) / np.maximum(1, draws @ denominator)).mean(1))
            scores.append(row)
        delta = np.mean(boot["change"], axis=0) - np.mean(boot["levels"], axis=0)
        results[month] = {
            "seed_scores": scores,
            "difference": float(np.mean([r["change"] - r["levels"] for r in scores])),
            "paired_day_interval": np.quantile(delta, [.025, .975]).tolist(),
        }
    write("evidence_control.json", results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

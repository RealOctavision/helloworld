"""Score the frozen purchase-only fits on the same closed-set held-out rows."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

from adapter import (BUDGETS, HERE, MODELS, N_CLASSES, SPEC_SHA, design, digest,
                     load_panel, np, read_probabilities, threadpool_limits, write_json)


def csv_out(name, rows):
    path = HERE / name
    temporary = path.with_suffix(".partial")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def safe_div(numerator, denominator, undefined=0.0):
    return np.divide(numerator, denominator, out=np.full(N_CLASSES, undefined), where=denominator > 0)


def metrics(y, pred):
    cm = np.bincount(y * N_CLASSES + pred, minlength=N_CLASSES**2).reshape((N_CLASSES, N_CLASSES))
    assert cm.sum() == len(y)
    support = cm.sum(1)
    alarms = cm.sum(0)
    tp = cm.diagonal()
    present = support > 0
    unit = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float), where=present[:, None])
    diagonal = unit.diagonal()
    mass = unit.sum(0)
    f1 = safe_div(2 * tp, support + alarms)
    balanced = safe_div(2 * diagonal, present.astype(float) + mass)
    summary = {"balanced_macro_f1": float(balanced[present].mean()),
               "macro_f1": float(f1[present].mean()), "accuracy": float(tp.sum() / len(y)),
               "balanced_accuracy": float(diagonal[present].mean())}
    details = {"support": support, "alarms": alarms, "tp": tp, "fp": alarms - tp, "fn": support - tp,
               "precision": safe_div(tp, alarms, np.nan), "recall": safe_div(tp, support, np.nan),
               "f1": np.where(present, f1, np.nan),
               "balanced_precision": safe_div(diagonal, mass, np.nan),
               "balanced_f1": np.where(present, balanced, np.nan)}
    return cm, summary, details


def csv_value(value):
    if isinstance(value, np.integer):
        return int(value)
    return float(value) if np.isfinite(value) else ""


def verify_receipt():
    fit_path = HERE / "fit_receipt.json"
    fit = json.loads(fit_path.read_text())
    for name, expected in fit["files"].items():
        assert digest(HERE / name) == expected, name
    assert len(fit["fits"]) == len(MODELS) * len(BUDGETS)
    assert fit["files"]["score_spec.md"] == SPEC_SHA
    assert fit["files"]["score_outputs.py"] == digest(HERE / "score_outputs.py")
    return fit, fit_path


def main():
    threadpool_limits(1)
    fit, fit_path = verify_receipt()
    receipt_path = HERE / "score_receipt.json"
    runtime_inputs = {"fit_receipt.json": digest(fit_path), "score_outputs.py": digest(Path(__file__))}
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        for name, value in {**receipt["inputs"], **receipt["outputs"]}.items():
            assert digest(HERE / name) == value, name
        print("Previous one-time score already verified; no new scoring")
        return
    # A restart after a machine failure requires the same previously opened rules.
    open_path = HERE / "score_open.json"
    if open_path.exists():
        assert json.loads(open_path.read_text())["frozen_inputs"] == runtime_inputs
    else:
        write_json(open_path, {"opened_utc": datetime.now(timezone.utc).isoformat(),
                               "frozen_inputs": runtime_inputs})
    purchase_ids, purchase_y = load_panel(HERE / "purchases.npz", 1024)
    names_path = HERE.parent / "student_support/portable/classes.json"
    classes = json.loads(names_path.read_text())
    assert len(classes) == len(set(classes)) == N_CLASSES
    test_path = HERE / "test_panel.npz"
    ids, all_y = load_panel(test_path, 100000)
    assert not np.intersect1d(purchase_ids, ids).size
    inside = all_y >= 0
    y = all_y[inside]
    assert len(y)
    support = np.bincount(y, minlength=N_CLASSES)
    runtime_inputs[test_path.name] = digest(test_path)
    rows, services, by_case, stored = [], [], {}, {}
    with np.load(HERE / "fitted_rules.npz", allow_pickle=False) as fits:
        for role, seed in MODELS:
            full_p, checked = read_probabilities("test", role, seed, ids)
            runtime_inputs.update(checked)
            p = full_p[inside]
            logits, features = design(p)
            original = p.argmax(1)
            np.testing.assert_array_equal(original, logits.argmax(1))
            _, defaults, default_detail = metrics(y, original)
            variants = [("original", 0, original)]
            for budget in BUDGETS:
                tag = f"{role}_{seed}_{budget}"
                marginal = (logits + fits[f"marginal_{tag}"]).argmax(1)
                residual = (logits + features @ fits[f"residual_{tag}"]).argmax(1)
                variants.extend([("marginal", budget, marginal), ("residual", budget, residual)])
            for rule, budget, pred in variants:
                key = (role, seed, rule, budget)
                cm, summary, detail = metrics(y, pred)
                label_counts = np.bincount(purchase_y[:budget][purchase_y[:budget] >= 0], minlength=N_CLASSES)
                if budget:
                    assert np.array_equal(label_counts, fit["fits"][f"{role}_{seed}_{budget}"]["counts"])
                transaction = dict(role=role, seed=seed, rule=rule, budget=budget)
                hit = pred == y
                was_hit = original == y
                raw_err_fixed = int((hit & ~was_hit).sum())
                new_err = int((~hit & was_hit).sum())
                assert int(hit.sum() - was_hit.sum()) == raw_err_fixed - new_err
                rows.append({**transaction, "scope_rows": len(y), "other_rows": int((~inside).sum()),
                             "observed_services": int((support > 0).sum()), "in_scope_bought": int(label_counts.sum()),
                             "services_bought": int((label_counts > 0).sum()), **summary,
                             **{f"delta_{k}_pp": 100 * (summary[k] - defaults[k]) for k in summary},
                             "changed": int((pred != original).sum()), "corrected": raw_err_fixed,
                             "spoiled": new_err})
                by_case[key] = summary
                stored[f"pred_{role}_{seed}_{rule}_{budget}"] = pred.astype("u1")
                stored[f"cm_{role}_{seed}_{rule}_{budget}"] = cm
                for c, name in enumerate(classes):
                    services.append({**transaction, "service": name, "bought_support": int(label_counts[c]),
                                     **{k: csv_value(v[c]) for k, v in detail.items()},
                                     **{f"delta_{k}_pp": csv_value(100 * (detail[k][c] - default_detail[k][c]))
                                        for k in ["precision", "recall", "f1", "balanced_f1"]}})
    schemes = [("original", 0)] + [(rule, b) for b in BUDGETS for rule in ["marginal", "residual"]]
    gaps, means = [], []
    for rule, budget in schemes:
        for seed in (301, 302):
            teacher = by_case["champion", seed, rule, budget]
            student = by_case["expanded_KD", seed, rule, budget]
            gap = {f"teacher_minus_student_{k}_pp": 100.0 * (teacher[k] - student[k]) for k in teacher}
            base_teacher = by_case["champion", seed, "original", 0]
            base_student = by_case["expanded_KD", seed, "original", 0]
            change = {f"gap_change_{k}_pp": 100.0 * ((teacher[k] - student[k]) - (base_teacher[k] - base_student[k]))
                      for k in teacher}
            gaps.append(dict(seed=seed, rule=rule, budget=budget, **gap, **change))
        for role in ("champion", "expanded_KD"):
            a, b = (by_case[role, seed, rule, budget] for seed in [301, 302])
            avg = {k: (a[k] + b[k]) / 2 for k in a}
            before = {k: np.mean([by_case[role, seed, "original", 0][k] for seed in [301, 302]]) for k in avg}
            means.append(dict(role=role, rule=rule, budget=budget, **avg,
                              **{f"delta_{k}_pp": 100 * (avg[k] - before[k]) for k in avg}))
    csv_out("summary.csv", rows)
    csv_out("services.csv", services)
    csv_out("paired_gaps.csv", gaps)
    csv_out("two_seed_means.csv", means)
    compressed = HERE / "heldout_predictions.npz"
    partial = compressed.with_suffix(".partial")
    with partial.open("wb") as out:
        np.savez_compressed(out, id=ids[inside], y=y.astype("u1"), **stored)
    partial.replace(compressed)
    outputs = [HERE / n for n in ["summary.csv", "services.csv", "paired_gaps.csv", "two_seed_means.csv",
                                    "heldout_predictions.npz", "score_open.json"]]
    write_json(receipt_path, {"inputs": runtime_inputs, "outputs": {p.name: digest(p) for p in outputs},
                              "completed_utc": datetime.now(timezone.utc).isoformat(), "n": len(ids),
                              "inside": len(y), "outside": int((~inside).sum()), "classes": classes,
                              "classes_sha256": digest(names_path), "supports": support.tolist(),
                              "absent": [n for n, s in zip(classes, support) if s == 0],
                              "observed": int((support > 0).sum()), "models": len(MODELS),
                              "scenarios_per_model": len(schemes), "service_rows": len(services)})
    print("Held-out score complete", len(ids), "eligible sampled flows,", len(y), "in scope", flush=True)


if __name__ == "__main__":
    main()

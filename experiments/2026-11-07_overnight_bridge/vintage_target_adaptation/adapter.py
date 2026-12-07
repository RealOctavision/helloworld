"""Fit the prespecified residual and marginal updates, without loading test data."""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
SPEC_SHA = "8d4eae8f5d63607669d43a93670eab1f898f2b41fa1d6b70668d9de94ec21470"
N_CLASSES = 20
MODELS = tuple((name, seed) for name in ("champion", "expanded_KD") for seed in (301, 302))
BUDGETS = (256, 1024)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def load_panel(path, size):
    with np.load(path, allow_pickle=False) as archive:
        ids, y = archive["id"], archive["y"]
    assert ids.shape == y.shape == (size,) and ids.dtype.kind in "iu"
    assert y.dtype.kind in "iu" and np.all((y >= -1) & (y < N_CLASSES))
    assert len(np.unique(ids)) == size
    return ids, y.astype(np.int64)


def read_probabilities(split, role, seed, ids):
    prefix = f"prob_{split}_{role}_{seed}"
    path = HERE / f"{prefix}.npy"
    id_path = HERE / f"{prefix}.ids.npy"
    p = np.load(path, allow_pickle=False)
    np.testing.assert_array_equal(np.load(id_path, allow_pickle=False), ids)
    assert p.shape == (len(ids), N_CLASSES) and p.dtype.kind == "f"
    assert np.all(np.isfinite(p)) and np.all((p >= 0) & (p <= 1.000001))
    np.testing.assert_allclose(p.sum(1, dtype=np.float64), 1.0, rtol=0, atol=2e-5)
    return p, {f.name: digest(f) for f in (path, id_path)}


def design(prob):
    logits = np.log(np.maximum(prob.astype(np.float64), 1e-12))
    features = np.maximum(logits, -16.0)
    features -= features.mean(1, keepdims=True)
    features /= 4.0
    # The last row of the coefficient matrix is the intercept.
    return logits, np.column_stack((features, np.ones(len(prob))))


def objective(flat_parameters, features, logits, y, weights):
    coefficients = flat_parameters.reshape(features.shape[1], N_CLASSES)
    adjusted = logits + features @ coefficients
    normalized = adjusted - logsumexp(adjusted, axis=1, keepdims=True)
    rows = np.arange(len(y))
    loss = -weights @ normalized[rows, y] + 0.01 * (flat_parameters @ flat_parameters)
    delta = np.exp(normalized)
    delta[rows, y] -= 1
    gradient = features.T @ (delta * weights[:, None]) + 0.02 * coefficients
    return float(loss), gradient.ravel()


def fit(prob, y):
    inside = y >= 0
    p = prob[inside].astype(np.float64)
    target = y[inside]
    counts = np.bincount(target, minlength=N_CLASSES)
    params = np.zeros((N_CLASSES + 1, N_CLASSES))
    shift = np.zeros(N_CLASSES)
    diagnostics = {"in_scope": len(target), "out_of_scope": int((~inside).sum()),
                   "counts": counts.tolist(), "present": int(np.count_nonzero(counts)),
                   "optimizer": "identity_no_in_scope"}
    if len(target) == 0:
        return params, shift, diagnostics
    shift = np.clip(np.log((counts + 5.0) / (p.sum(0) + 5.0)), -np.log(4.0), np.log(4.0))
    logits, features = design(p)
    weights = 1.0 / np.sqrt(counts[target] + 1.0)
    weights /= weights.sum()
    args = (features, logits, target, weights)
    initial_loss, _ = objective(params.ravel(), *args)
    opt = minimize(objective, params.ravel(), args=args, method="L-BFGS-B", jac=True,
                   options={"maxiter": 250, "ftol": 1e-12, "gtol": 1e-7})
    finite = np.isfinite(opt.fun) and np.isfinite(opt.x).all() and np.isfinite(opt.jac).all()
    if opt.success and finite:
        params = opt.x.reshape(params.shape)
        assert opt.fun <= initial_loss + 1e-10
        diagnostics["optimizer"] = "converged"
    else:
        diagnostics["optimizer"] = "identity_solver_failure"
    diagnostics.update(iterations=int(opt.nit), solver_status=int(opt.status), message=str(opt.message),
                       initial_loss=initial_loss, final_loss=float(opt.fun) if finite else None)
    return params, shift, diagnostics


def main():
    threadpool_limits(1)
    assert digest(HERE / "score_spec.md") == SPEC_SHA
    rules_path, receipt_path = HERE / "fitted_rules.npz", HERE / "fit_receipt.json"
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        for name, value in receipt["files"].items():
            assert digest(HERE / name) == value, name
        print("Frozen purchase fit already verified; no refit")
        return
    if (HERE / "score_receipt.json").exists():
        raise RuntimeError("Cannot fit after scoring")
    panel_path = HERE / "purchases.npz"
    ids, y = load_panel(panel_path, 1024)
    files = {p.name: digest(p) for p in (panel_path, HERE / "score_spec.md", HERE / "adapter.py", HERE / "score_outputs.py")}
    arrays, diagnostics = {}, {}
    for role, seed in MODELS:
        p, checked = read_probabilities("purchase", role, seed, ids)
        files.update(checked)
        for budget in BUDGETS:
            name = f"{role}_{seed}_{budget}"
            residual, marginal, details = fit(p[:budget], y[:budget])
            arrays[f"residual_{name}"] = residual
            arrays[f"marginal_{name}"] = marginal
            diagnostics[name] = details
    partial = rules_path.with_suffix(".partial")
    with partial.open("wb") as out:
        np.savez_compressed(out, **arrays)
    partial.replace(rules_path)
    files[rules_path.name] = digest(rules_path)
    write_json(receipt_path, {"fit_frozen_utc": datetime.now(timezone.utc).isoformat(),
                              "files": files, "fits": diagnostics,
                              "versions": {"numpy": np.__version__, "scipy": scipy.__version__}})
    print("Frozen eight budget/model fits before held-out labels", digest(receipt_path))


if __name__ == "__main__":
    main()

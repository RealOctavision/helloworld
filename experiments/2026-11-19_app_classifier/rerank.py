"""Learn to rank four plausible apps by candidate-specific timing and direction profiles."""
import json
import sys
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from disagreement import data
from learn import measure
from models import DATA, HERE


def shape_features(x, s, e):
    packet_time = x[:, 0].clip(0)
    size, sign = x[:, 2], x[:, 1]
    columns = [np.log1p(e[:, 0]), np.log1p(e[:, 1]), np.log1p(e[:, 2]),
               np.log1p(s[:, 20]), np.log1p(s[:, 2] + s[:, 3]), *e[:, 3:].T]
    for direction in (1, -1):
        active = sign == direction
        for left, right in ((0, 10), (10, 20), (20, 30)):
            a = active[:, left:right]
            timing = packet_time[:, left:right] * a
            volume = size[:, left:right] * a
            columns.extend([a.sum(1), np.log1p(timing.sum(1)), np.log1p(timing.max(1)),
                            np.log1p(volume.sum(1)), (volume >= 1100).sum(1)])
    return np.column_stack(columns).astype("f4")


def profiles(shape, y):
    centers, scales = [], []
    for c in range(53):
        samples = shape[y == c]
        subset = samples if len(samples) >= 8 else shape
        low, center, high = np.percentile(subset, [20, 50, 80], axis=0)
        centers.append(center)
        scales.append(np.maximum(high - low, .35))
    return np.asarray(centers, "f4"), np.asarray(scales, "f4")


def candidates(z, v, n, shape, refs, variant):
    mix = .85 * z + .15 * v
    apps = np.argsort(-mix, axis=1, kind="stable")[:, :4]
    # Confident unanimous cases keep their baseline prediction.
    first = apps[:, 0].copy()
    idx = np.flatnonzero((z.argmax(1) != v.argmax(1)) |
                         ((mix[np.arange(len(z)), first] - mix[np.arange(len(z)), apps[:, 1]]) < 5))
    ids = apps[idx]
    columns = [ids, np.broadcast_to(np.arange(4), ids.shape)]
    for logits in (z[idx], v[idx], n[idx]):
        val = np.take_along_axis(logits, ids, axis=1)
        columns += [val - logits.max(1, keepdims=True), val - val.mean(1, keepdims=True)]
    if variant != "scores":
        columns.extend(np.broadcast_to(col[:, None], ids.shape) for col in shape[idx].T)
    if variant == "profile":
        center, scale = refs
        dev = np.minimum(8, np.abs(shape[idx, None] - center[ids]) / scale[ids])
        for lo, hi in ((0, 8), (8, 23), (23, 38)):
            distance = dev[:, :, lo:hi].mean(2)
            columns.extend([distance, distance - distance.min(1, keepdims=True)])
    features = np.column_stack([col.reshape(-1) for col in columns]).astype("f4")
    prior = np.take_along_axis(mix[idx], ids, axis=1)
    return first, idx, ids, features, prior - prior.mean(1, keepdims=True)


def get(part):
    z, v, n, _, y = data(part)
    ix = np.load(HERE / "cache" / part / "ix.npy")
    src = DATA / ("test" if part == "test" else "selection")
    mats = [np.load(src / (k + ".npy"), mmap_mode="r") for k in ("X", "s", "extra")]
    shp = np.concatenate([shape_features(*(a[ids].astype("f4") for a in mats)) for ids in np.array_split(ix, 32)])
    return z, v, n, shp, y


def predict(prepared, model, mix, tilt, lp):
    initial, idx, ids, features, prior = prepared
    if not len(idx):
        return initial.copy()
    score = model.decision_function(features).reshape(-1, 4)
    return choose(initial, idx, ids, prior, score, mix, tilt, lp)


def choose(initial, idx, ids, prior, score, mix, tilt, lp):
    prediction = initial.copy()
    final = (1 - mix) * prior + mix * score - tilt * lp[ids]
    prediction[idx] = ids[np.arange(len(idx)), final.argmax(1)]
    return prediction


def run():
    training, valid = get("adapt"), get("valid")
    prototype = np.arange(len(training[-1])) % 4 == 0
    refs = profiles(training[3][prototype], training[-1][prototype])
    z, v, n, shape, y = (a[~prototype] for a in training)
    prior = np.load(HERE / "cache/adapt/eligible_prior.npy") + 1
    lp = np.log(prior / prior.sum()).astype("f4")
    w = prior / np.maximum(1, np.bincount(y, minlength=53))
    records = {}
    for variant in ("scores", "shape", "profile"):
        _, rows, ids, features, _ = candidates(z, v, n, shape, refs, variant)
        weight = np.repeat(w[y[rows]], 4)
        net = HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=25, learning_rate=.085,
            min_samples_leaf=45, l2_regularization=5, categorical_features=[0], early_stopping=False, random_state=411)
        net.fit(features, (ids == y[rows, None]).ravel(), sample_weight=weight / weight.mean())
        first, ix, ids, f, prior_score = candidates(*valid[:4], refs, variant)
        score = net.decision_function(f).reshape(-1, 4)
        options = []
        for mix in (0, .25, .5, .75, 1):
            for tilt in (-.15, 0, .15):
                p = choose(first, ix, ids, prior_score, score, mix, tilt, lp)
                r = measure(valid[-1], p)
                options.append(dict(mix=mix, tilt=tilt, accuracy=r["accuracy"], macro_f1=r["macro_f1"]))
        record = {m: max(options, key=lambda p: p[m]) for m in ("accuracy", "macro_f1")}
        records[variant] = record
        joblib.dump((net, refs, lp, record), HERE / "runs" / f"rerank_{variant}.joblib")
        print(variant, record, flush=True)
    (HERE / "runs/rerank_lock.json").write_text(json.dumps(records, indent=2))


def test():
    batch = get("test")
    records = {}
    for variant in ("scores", "shape", "profile"):
        net, refs, lp, options = joblib.load(HERE / "runs" / f"rerank_{variant}.joblib")
        prep = candidates(*batch[:4], refs, variant)
        records[variant] = {}
        for m, opt in options.items():
            p = predict(prep, net, opt["mix"], opt["tilt"], lp)
            rec = measure(batch[-1], p)
            records[variant][m] = {k: rec[k] for k in ("accuracy", "macro_f1")}
    (HERE / "rerank_test.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        for stage in sys.argv[1:]:
            {"train": run, "test": test}[stage]()

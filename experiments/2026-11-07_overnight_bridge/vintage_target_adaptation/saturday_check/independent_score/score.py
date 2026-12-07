"""Score a Saturday panel only after a separate person seals every prediction."""
import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SAT = HERE.parent
VINT = SAT.parent
SEEDS = (301, 302)
ARMS = ("raw_teacher", "marginal_teacher", "residual_teacher", "raw_student",
        "marginal_student", "residual_student", "head_ce", "block_ce", "block_kd", "midpoint", "replay")
METRICS = ("sample_macro_f1", "uniform_macro_f1", "sample_accuracy")
STUDENTS = ARMS[3:]
PAIRS = (("block_ce", "head_ce"), ("block_kd", "block_ce"), ("block_ce", "residual_student"),
         ("block_ce", "raw_student"), ("head_ce", "raw_student"), ("residual_student", "raw_student"),
         ("residual_teacher", "raw_teacher"), ("replay", "block_ce"), ("midpoint", "block_ce"),
         ("replay", "midpoint"), ("replay", "raw_student"), ("midpoint", "raw_student"),
         *((teacher, arm) for teacher in ("raw_teacher", "residual_teacher") for arm in STUDENTS))
ROWS = 100_000
RNG_SEED = 2022111201
DRAWS = 4000


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(name, value):
    file = HERE / name
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(file)


def table(name, rows):
    file = HERE / name
    tmp = file.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(file)


def read(path):
    return json.loads(path.read_text())


def check_blind_inputs():
    sources = [HERE / "PLAN.md", Path(__file__), HERE / "report.py", SAT / "weights_lock.json", SAT / "target_rows.npz",
               SAT / "target_selection.json", SAT / "all_predictions.npz", SAT / "all_predictions_lock.json"]
    digests = {f.name: sha(f) for f in sources}
    assert read(SAT / "target_selection.json")["x_id_rank_row_sha"] == digests["target_rows.npz"]
    selection = read(SAT / "target_selection.json")
    assert str(selection["date"]) == "20221112" and selection["n"] == ROWS
    assert selection["weights"] == digests["weights_lock.json"]
    lock = read(SAT / "all_predictions_lock.json")
    assert lock["file_sha"] == digests["all_predictions.npz"]
    assert lock["selection"] == digests["target_selection.json"]
    assert lock["input_sha"] == digests["target_rows.npz"]
    assert lock["weights_lock"] == digests["weights_lock.json"]
    assert read(SAT / "weights_lock.json")["used_new_target_labels"] == 0
    with np.load(SAT / "target_rows.npz") as z, np.load(SAT / "all_predictions.npz") as pred:
        assert set(pred.files) == {"id"} | {f"{a}_s{s}" for a in ARMS for s in SEEDS}
        ids = z["id"]
        assert len(ids) == ROWS == len(np.unique(ids)) and np.array_equal(ids, pred["id"])
        rank = z["rank"]
        assert (rank[1:] > rank[:-1]).all()
        assert len(np.unique(z["row"])) == ROWS and np.all((z["hour"] >= 0) & (z["hour"] < 24))
        for a in ARMS:
            for seed in SEEDS:
                p = pred[f"{a}_s{seed}"]
                assert p.shape == ids.shape and p.dtype == np.uint8 and (p < 20).all()
    return digests


def gate():
    assert not (SAT / "target_labels.npz").exists()
    saved = {"sealed_at": now(), "digests": check_blind_inputs(), "labels_present": False, "arms": ARMS, "seeds": SEEDS}
    stamp = HERE / "pre_disclosure.json"
    if stamp.exists():
        assert read(stamp)["digests"] == saved["digests"]
    else:
        dump(stamp.name, saved)


def input_keys(x):
    return np.ascontiguousarray(x, dtype="<i4").reshape(-1, 90).view("V360").ravel()


def overlap():
    with np.load(SAT / "target_rows.npz") as z:
        ids, canonical = z["id"], input_keys(z["X"])
    confirmed = {}
    for label, f in [
        ("W44_purchase", VINT / "purchase_rows.npz"), ("W45_sunday_test", VINT / "test_rows.npz"),
        ("W47_previously_scored", VINT / "local_followup/target_rows.npz"),
        *((f"EXT25_replay_{s}", VINT / f"preserve_source_only/replay_inputs_s{s}.npz") for s in SEEDS),
    ]:
        with np.load(f) as z:
            same_release = not label.startswith("EXT25")
            same_id = int(np.isin(ids, z["id"]).sum()) if same_release else None
            same_ppi = int(np.isin(canonical, input_keys(z["X"])).sum())
            assert not same_id and not same_ppi, (label, same_id, same_ppi)
            confirmed[label] = dict(id_within_same_release=same_id, exact_packet_input=same_ppi)
    return confirmed


def metrics(cm, present):
    rows = cm.sum(-1)
    cols = cm.sum(-2)
    diag = cm.diagonal(axis1=-2, axis2=-1)
    nat = np.divide(2*diag, rows + cols, out=np.zeros_like(rows), where=(rows+cols)>0)
    unit = np.divide(cm, rows[..., None], out=np.zeros_like(cm), where=rows[..., None]>0)
    den = unit.sum(-1) + unit.sum(-2)
    u = np.divide(2*unit.diagonal(axis1=-2, axis2=-1), den, out=np.zeros_like(rows), where=den>0)
    return 100*np.stack((nat[:, present].mean(1), u[:, present].mean(1),
                         diag.sum(1)/rows.sum(1)), axis=1)


def score():
    assert check_blind_inputs() == read(HERE / "pre_disclosure.json")["digests"]
    source_overlap = overlap()
    truth_file = SAT / "target_labels.npz"
    receipt=read(SAT / "target_label_receipt.json")
    assert receipt["label_sha"] == sha(truth_file)
    assert receipt["selection"] == sha(SAT / "target_selection.json")
    assert receipt["predictions_lock_sha"] == sha(SAT / "all_predictions_lock.json")
    classes = read(VINT / "score_receipt.json")["classes"]
    lut = {c: i for i, c in enumerate(classes)}
    with np.load(SAT / "target_rows.npz") as x, np.load(truth_file) as truth:
        ids = truth["id"]
        full_hours = truth["hour"].astype("i8")
        assert np.array_equal(x["id"], ids) and np.array_equal(x["hour"], full_hours)
        names = truth["app"].astype(str)
        y = truth["y"].astype("i8")
        assert np.array_equal(y, [lut.get(n, -1) for n in names])
    inside = y >= 0
    n = int(inside.sum())
    y, hour = y[inside], full_hours[inside]
    observed_hours, h = np.unique(hour, return_inverse=True)
    actual = np.bincount(y, minlength=20)
    assert receipt["queried"] == ROWS and receipt["mapped"] == n
    assert np.array_equal(actual, receipt["support"])
    present = actual > 0
    nh = len(observed_hours)
    rng = np.random.default_rng(RNG_SEED)
    weights = rng.multinomial(nh, np.full(nh, 1/nh), DRAWS)
    hourly_actual = np.bincount(h*20+y, minlength=20*nh).reshape(nh,20)
    valid = ((weights @ hourly_actual)[:,present] > 0).all(1)
    draws = np.concatenate((np.ones((1, nh)), weights[valid]), axis=0)
    all_scores, all_services, all_contrasts = [], [], []
    values = {}
    with np.load(SAT / "all_predictions.npz") as preds:
        assert np.array_equal(ids, preds["id"])
        for seed in SEEDS:
            for arm in ARMS:
                pred = preds[f"{arm}_s{seed}"][inside].astype("i8")
                hc = np.bincount(h*400 + y*20 + pred, minlength=400*nh).reshape(nh, 400)
                cm = hc.sum(0).reshape(20,20)
                assert cm.sum() == n and np.array_equal(cm.sum(1), actual)
                val = metrics((draws @ hc).reshape(-1,20,20), present)
                values[seed,arm] = val
                all_scores.append(dict(seed=seed, arm=arm, rows=n, correct=int(cm.trace()),
                                       observed_classes=int(present.sum()), **dict(zip(METRICS, val[0]))))
                unit = np.divide(cm, actual[:,None], out=np.zeros((20,20)), where=actual[:,None]>0)
                for j,c in enumerate(classes):
                    alarms = cm[:,j].sum()
                    tp = cm[j,j]
                    all_services.append(dict(seed=seed, arm=arm, service=c, actual=actual[j], alarms=alarms,
                                      tp=tp, precision_pct=100*tp/alarms if alarms else "",
                                      recall_pct=100*tp/actual[j] if actual[j] else "",
                                      sample_f1_pct=200*tp/(actual[j]+alarms) if actual[j]+alarms else "",
                                      uniform_f1_pct=200*unit[j,j]/(1+unit[:,j].sum()) if actual[j] else ""))
    for seed in (*SEEDS, "mean"):
        for a,b in PAIRS:
            ds=(sum(values[s,a]-values[s,b] for s in SEEDS)/len(SEEDS)
                if seed=="mean" else values[seed,a]-values[seed,b])
            lo,hi = np.quantile(ds[1:], [.025,.975], axis=0)
            for k,m in enumerate(METRICS):
                all_contrasts.append(dict(seed=seed, a=a, b=b, metric=m, delta_pp=ds[0,k],
                                       hour_q025=lo[k], hour_q975=hi[k]))
    table("scores.csv", all_scores)
    table("services.csv", all_services)
    table("contrasts.csv", all_contrasts)
    table("hours.csv", [dict(hour=int(hr), mixed20=int((hour==hr).sum()), total_selected=int((full_hours==hr).sum()))
                        for hr in np.unique(full_hours)])
    dump("scored.json", {"scored_at":now(),"label_sha256":sha(truth_file),"pre_disclosure_sha256":sha(HERE/"pre_disclosure.json"),
         "panel_rows":len(ids),"closed_set_rows":n,"out_of_scope_rows":len(ids)-n,"out_of_scope_truth_names":len(set(names[~inside])),
         "observed_scope_classes":int(present.sum()),"support":dict(zip(classes,map(int,actual))),
         "hour_clusters":observed_hours.tolist(),"raw_timestamp_timezone":"not assumed","paired_hour_draws_requested":DRAWS,
         "paired_hour_draws_used":int(valid.sum()),"hour_rng":RNG_SEED,"checked_overlap":source_overlap,
         "outputs":{f:sha(HERE/f) for f in ("scores.csv","services.csv","contrasts.csv","hours.csv")}})
    print(n, int(present.sum()), nh, int(valid.sum()))

if __name__=="__main__":
    {"gate":gate,"score":score}[sys.argv[1]]()

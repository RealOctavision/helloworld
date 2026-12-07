"""Frozen 53-way models on 2022 week 45, outside both official pretraining weeks."""
import datetime
import json
import sys
import joblib
import numpy as np
import tables
from threadpoolctl import threadpool_limits
from models import EXP, HERE, setup
from learn import measure
from predict import AppClassifier
from classify import ApplicationClassifier
from rerank import candidates,predict as rank,shape_features


def run(controls=False, distilled=False):
    setup(2)
    primary = AppClassifier(HERE/"deploy/distilled.quicmodel") if distilled else ApplicationClassifier()
    slim = {} if controls or distilled else {k: AppClassifier(HERE / "deploy" / (k + ".quicmodel")) for k in ("accurate", "compact")}
    source = EXP / "2026-11-18_quic_tls_comparison/public_data/CESNET-QUIC22-XS.h5"
    fields = ["BYTES", "BYTES_REV", "PACKETS", "PACKETS_REV", "PHIST_SRC_SIZES", "PHIST_DST_SIZES",
              "DURATION", "PHIST_SRC_IPT", "PHIST_DST_IPT"]
    extra = ["PPI_LEN", "PPI_ROUNDTRIPS", "PPI_DURATION", "FLOW_ENDREASON_IDLE", "FLOW_ENDREASON_ACTIVE", "FLOW_ENDREASON_OTHER"]
    rng = np.random.default_rng(220045)
    names = ("distilled",) if distilled else (("public","interpolation","scores_only") if controls else ("original", "rerank", *slim))
    predictions = {k: [] for k in names}
    if controls:
        net,refs,lp,options=joblib.load(HERE/'runs/rerank_scores.joblib')
    days, truth, screened, eligible = [], [], 0, 0
    with tables.open_file(source) as h:
        for node in sorted(h.root.flows._f_iter_nodes(), key=lambda n: n.name):
            day = datetime.datetime.strptime(node.name[1:], "%Y%m%d").date()
            if day.isocalendar()[:2] != (2022, 45):
                continue
            source_tags = dict(node.get_enum("APP"))
            lookup = np.full(max(source_tags.values())+1, -1)
            for j, name in enumerate(primary.classes):
                lookup[source_tags[name]] = j
            for start in range(0, node.nrows, 32768):
                block = node.read(start, min(start+32768, node.nrows))
                take = rng.random(len(block)) < .05
                screened += int(take.sum())
                r = block[take]
                mapped = lookup[r["APP"]]
                good = mapped >= 0
                r, labels = r[good], mapped[good]
                eligible += len(r)
                if not len(r):
                    continue
                x = r["PPI"].astype("i4")
                x[:, 0] = np.clip(x[:, 0], 0, 65000)
                x[:, 2] = np.clip(x[:, 2], 1, 1500)
                x *= (x[:, 1] != 0)[:, None, :]
                s = np.column_stack([r[k] for k in fields]).astype("f4")
                e = np.column_stack([r[k] for k in extra]).astype("f4")
                truth.append(labels)
                days.append(np.full(len(r), day.toordinal(), "i4"))
                if distilled:
                    predictions["distilled"].append(primary.predict(x,s))
                elif controls:
                    for j in range(0,len(x),512):
                        sl=slice(j,j+512);xx=x[sl].astype("f4")
                        z,v,n=primary.components(xx,s[sl],e[sl])
                        predictions["public"].append(v.argmax(1))
                        predictions["interpolation"].append((.85*z+.15*v).argmax(1))
                        prep=candidates(z,v,n,shape_features(xx,s[sl],e[sl]),refs,"scores")
                        opt=options["accuracy"]
                        predictions["scores_only"].append(rank(prep,net,opt["mix"],opt["tilt"],lp))
                else:
                    predictions["rerank"].append(primary.predict(x, s, e))
                    predictions["original"].append(primary.team.predict(x, s))
                    for name, model in slim.items():
                        predictions[name].append(model.predict(x, s))
            print(day, eligible, flush=True)
    y = np.concatenate(truth)
    day = np.concatenate(days)
    assert len(np.unique(day)) == 7 and len(np.unique(y)) == 53
    p = {k: np.concatenate(v) for k, v in predictions.items()}
    if controls or distilled:
        with np.load(HERE / "week45_predictions.npz") as previous:
            assert np.array_equal(y,previous["y"]) and np.array_equal(day,previous["day"])
            p.update({k:previous[k] for k in previous if k not in {"day","y",*p}})
    results = {"screened": screened, "matched": eligible, "classes": primary.classes, "support": np.bincount(y, minlength=53).tolist(),
               "days": 7, "metrics": {k: measure(y, pred) for k, pred in p.items()}}
    np.savez_compressed(HERE / "week45_predictions.npz", day=day, y=y, **p)
    (HERE / "week45_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run("--controls" in sys.argv,"--distilled" in sys.argv)

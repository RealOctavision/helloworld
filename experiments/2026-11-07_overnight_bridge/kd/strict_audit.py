"""Recompute locked predictions after input/ID overlap exclusions shared by the overnight lanes."""
from pathlib import Path
from setup_kd import OUT, SEEDS, np, rc, timestamp
from fixed_assessment import save_csv, summarize

MONTHS={"202504_reference":"202504","202505_reference":"202505","S_May":"S_May"}
AUDIT=OUT.parent/"compact/audit"


def recompute():
    shared=rc.read(AUDIT/"ready.json")
    assert rc.sha(AUDIT/"ready.json")=="4e1157e40151101450abd76cd26917a3c76c0ceaf2607bf818e1b585f17034b5"
    primary=rc.read(OUT/"results/receipt.json")
    repr_receipt=rc.read(OUT/"representations/results/receipt.json")
    crossed=rc.read(OUT/"crossed/results/receipt.json")
    rows=[]
    for population,short in MONTHS.items():
        mask_path=AUDIT/f"{short}.npz"
        assert rc.sha(mask_path)==shared["populations"][short]["mask_sha256"]
        with np.load(mask_path) as source:
            masks={key:source[key] for key in ("keep_mixed","keep_union")}
            audit_id=source["id"];audit_y=source["y"]
        for teacher in SEEDS:
            refp=OUT/f"results/{population}_s{teacher}.npz"
            assert rc.sha(refp)==primary["predictions_sha256"][refp.name]
            with np.load(refp) as z:
                ids,y,days,prior=[z[k] for k in ("id","y","day","prior")]
                original={k:z[k] for k in ("CE","KD","hint","teacher","archive")}
            np.testing.assert_array_equal(ids,audit_id);np.testing.assert_array_equal(y,audit_y)
            w=prior/np.bincount(y,minlength=20)
            def record(lane,training_seed,preds):
                full={name:summarize(y,p,prior,days)[0] for name,p in preds.items()}
                for policy,keep in masks.items():
                    y1=y[keep]
                    prior_cut=np.bincount(y1,weights=w[y1],minlength=20)
                    for name,p in preds.items():
                        s=summarize(y1,p[keep],prior_cut,days[keep])[0]
                        rows.append(dict(population=population,source=teacher,training_seed=training_seed,
                            lane=lane,arm=name,policy=policy,rows=len(y1),removed=len(y)-len(y1),
                            **s,natural_change_pp=s["natural"]-full[name]["natural"],
                            uniform_change_pp=s["uniform"]-full[name]["uniform"]))
            record("diagonal",teacher,original)
            path=OUT/f"representations/results/{population}_s{teacher}.npz"
            assert rc.sha(path)==repr_receipt["predictions_sha256"][path.name]
            with np.load(path) as z: record("representation",teacher,{k:z[k] for k in z.files})
            for seed in range(301,306):
                if seed==teacher:
                    counts={m:original[m] for m in ("CE","KD","hint")}
                else:
                    path=OUT/f"crossed/results/{population}_{teacher}_{seed}.npz"
                    assert rc.sha(path)==rc.read(path.with_suffix(".json"))["prediction_sha256"]
                    with np.load(path) as z:counts={k:z[k] for k in z.files}
                record("crossed",seed,counts)
    out=OUT/"strict_sensitivity.csv"
    save_csv(out,rows)
    rc.dump(OUT/"strict_receipt.json",dict(completed=timestamp(),audit_sha256=rc.sha(AUDIT/"ready.json"),
        policy=shared["policy"],crossed_receipt=rc.sha(OUT/"crossed/results/receipt.json"),
        representation_receipt=rc.sha(OUT/"representations/results/receipt.json"),table_sha256=rc.sha(out),rows=len(rows)))


if __name__=="__main__":
    recompute()

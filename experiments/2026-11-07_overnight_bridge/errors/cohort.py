"""ID and canonical-packet exclusion, split receipts, and consistent prediction IO."""
from assets import CACHE, CLASSES, DEV, HERE, SEEDS, archive, dump
import numpy as np


def load(tag):
    with np.load(CACHE / f"{tag}.npz") as z:
        return {k: z[k] for k in z.files}


def score(tag, seed, model, ids):
    with np.load(CACHE / f"{tag}_{seed}.npz") as z:
        np.testing.assert_array_equal(z["id"], ids)
        return z[model]


def duplicate(vals):
    _, inv, n = np.unique(vals, return_inverse=True, return_counts=True)
    return n[inv]>1


def strict_mask(rows, refs):
    check = {}
    for key in ("id", "key"):
        check[f"seen_{key}"] = np.isin(rows[key], refs[key])
        check[f"duplicate_{key}"] = duplicate(rows[key])
    keep = ~np.logical_or.reduce(list(check.values()))
    return keep, {**{k:int(v.sum()) for k,v in check.items()}, "n":len(keep), "kept": int(keep.sum())}


def prep_dev():
    chunks = [load(tag) for tag in DEV]
    data = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    data["month"] = np.concatenate([np.repeat(int(m),len(c["y"])) for m,c in zip(DEV,chunks)])
    with np.load(CACHE/"base_fit.npz") as refs:
        keep, audit = strict_mask(data,refs)
        archive(CACHE/"ever_seen.npz", **{k: np.unique(np.r_[refs[k],data[k]]) for k in ("id","key")})
    july_nov = data["month"] != 202503
    day = data["day"]
    group = {"fit": keep & (july_nov | (day<=20250326)),
             "threshold": keep & ~july_nov & (day>=20250327) & (day<=20250328),
             "select": keep & ~july_nov & (day>=20250329)}
    np.testing.assert_array_equal(sum(v.astype(int) for v in group.values()), keep)
    audit.update({k:{"rows":int(v.sum()), "bincount": np.bincount(data["y"][v],minlength=len(CLASSES)).tolist(),
                     "month_day":np.unique(day[v]).tolist()} for k,v in group.items()})
    archive(CACHE/"dev_splits.npz", id=data["id"], **group)
    dump(HERE/"dev_splits.json", audit)
    return data, chunks, group

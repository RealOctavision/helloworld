"""Prepare independently labeled flow cohorts. Only anonymous evaluation columns are saved."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OLD = EXP / "2026-11-18_quic_tls_comparison"
BUNDLE = EXP / "2026-11-15_weak8_colab/model_bundle"


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def save(name, provenance, **arrays):
    path = HERE / f"{name}.npz"
    np.savez_compressed(path, **arrays)
    provenance.update(output_sha256=sha(path), rows=len(arrays["y"]))
    (HERE / f"{name}_source.json").write_text(json.dumps(provenance, indent=2) + "\n")


def ucd():
    from sklearn.ensemble import RandomForestClassifier

    folder = EXP / "2026-11-15_external_datasets"
    packets = folder / "ucd/all.npz"
    archive = folder / "discovery/ucd_pretraining.zip"
    reference = EXP / "2026-11-14_main/external_ipt/discovery/ucd_human.zip"
    with np.load(packets) as z:
        d = dict(z)
    train = d["source"] == "human"
    with zipfile.ZipFile(reference) as z:
        for name, expected in zip(d["name"][train], d["id"][train]):
            assert hashlib.sha256(z.read(name)).hexdigest() == expected
    signed = d["X"][:,1] * d["X"][:,2]
    classes, y = np.unique(d["app"], return_inverse=True)
    model = RandomForestClassifier(n_estimators=160, min_samples_leaf=3,
                                   class_weight="balanced_subsample", random_state=811, n_jobs=2)
    model.fit(signed[train], y[train])
    hold = d["source"] == "pretrain"
    eligible = hold & ~np.isin(d["sd_hash"], d["sd_hash"][train])
    ids = np.flatnonzero(eligible)
    _, keep = np.unique(d["id"][ids], return_index=True)
    ids = ids[np.sort(keep)]
    assert not np.isin(d["id"][ids], d["id"][train]).any()
    b = []
    with zipfile.ZipFile(archive) as z:
        for i in ids:
            raw = z.read(d["name"][i])
            assert hashlib.sha256(raw).hexdigest() == d["id"][i]
            sizes = np.loadtxt(raw.splitlines(), usecols=2)
            assert np.all((sizes > 0) & (sizes == np.floor(sizes)))
            b.append(int(sizes.sum()))
    dates = np.char.replace(d["day"][ids], "-", "").astype("i8")
    save("ucd", dict(classes=classes.tolist(), human_reference=int(train.sum()),
         valid_before_overlap=int(hold.sum()), duplicate_or_reference_exclusions=int(hold.sum()-len(ids)),
         reference_days=np.unique(d["day"][train]).tolist(), input_sha256={p.name:sha(p) for p in [packets,archive,reference]}),
         b=np.array(b), y=y[ids], pred=model.predict(signed[ids]), day=dates)


def quic():
    import tables
    import torch
    from cesnet_models.models import MM_CESNET_V2_Weights, mm_cesnet_v2

    sys.path.insert(0, str(BUNDLE))
    from inference_api import Predictor
    torch.set_num_threads(3)
    spec = runpy.run_path(str(EXP / "2026-11-18_report_followup/remote/prepare.py"))
    team = Predictor("whole_flow_with_ipt", version="new")
    w = MM_CESNET_V2_Weights.DEFAULT.value
    ref = mm_cesnet_v2(num_classes=w.meta["num_classes"], flowstats_input_size=w.meta["flowstats_input_size"], ppi_input_channels=3)
    checkpoint = OLD / "public_data" / w.file_name
    ref.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"))
    ref.eval()
    transform = runpy.run_path(str(EXP / "2026-11-18_final_headtohead/v2.py"))["transform"]
    extra = ["PPI_LEN","PPI_ROUNDTRIPS","PPI_DURATION","FLOW_ENDREASON_IDLE","FLOW_ENDREASON_ACTIVE","FLOW_ENDREASON_OTHER"]
    path = OLD / "public_data/CESNET-QUIC22-XS.h5"
    result = []
    with tables.open_file(path) as h, torch.inference_mode():
        for n in sorted(h.root.flows._f_iter_nodes(), key=lambda n:n.name):
            day = int(n.name[1:])
            if not (20221107 <= day <= 20221113 or 20221121 <= day <= 20221127):
                continue
            index = np.sort(np.random.default_rng(14819+day).choice(n.nrows, min(3000,n.nrows), replace=False))
            r = n.read_coordinates(index)
            vocab = dict((int(i), k) for k,i in n.get_enum("APP"))
            labels = sorted(set(vocab.values()) | set(team.classes) | set(w.meta["classes"]))
            x = spec["canonical"](r["PPI"])
            stats = np.column_stack([r[k] for k in spec["FIELDS"]]).astype("f4")
            assert stats.shape == (len(r),37)
            final = team.predict(x, stats)
            xx, ff = transform(x, stats, np.column_stack([r[k] for k in extra]))
            public = np.concatenate([ref(torch.from_numpy(xx[i:i+512]),torch.from_numpy(ff[i:i+512])).argmax(1).numpy()
                                     for i in range(0,len(r),512)])
            result.append(dict(day=np.full(len(r),day), y=np.searchsorted(labels,[vocab[int(i)] for i in r["APP"]]),
                               pred=np.searchsorted(labels,np.array(team.classes)[final]),
                               public=np.searchsorted(labels,np.array(w.meta["classes"])[public]),
                               b=r["BYTES"].astype("i8")+r["BYTES_REV"].astype("i8"), ids=r["ID"]))
            print(day, len(r), flush=True)
    d = {k:np.concatenate([a[k] for a in result]) for k in result[0]}
    ids=d.pop("ids")
    assert len(np.unique(ids)) == len(ids)
    save("quic22", dict(classes=labels, team_classes=team.classes, public_classes=list(w.meta["classes"]),
         row_id_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), input_sha256={p.name:sha(p) for p in (path,checkpoint,BUNDLE/"manifest.json")}), **d)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=["quic", "ucd"])
    args=parser.parse_args()
    {"quic":quic, "ucd":ucd}[args.cohort]()

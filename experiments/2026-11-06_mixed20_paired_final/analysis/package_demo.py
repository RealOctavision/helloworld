"""Build the CPU student-only presentation package from locked local artifacts."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP.parents[1]/"reports/2026-11-06_혼합20_최종실험/학생단독시연.zip"
FILES = {
    "README.md": HERE/"portable_README.md",
    "model.py": EXP/"training/model.py",
    "factor_model.py": EXP/"factorized_control/factor_model.py",
    "replay.py": HERE/"portable_replay.py",
    "timed_replay.py": HERE/"timed_replay.py",
    "timer_cases.json": HERE/"one_second/timer_cases.json",
    "position.pt": EXP/"training/runs/B_oldKD_s201/best.pt",
    "compact.pt": EXP/"factorized_control/runs/s201/D_KD.pt",
    "long_compact.pt": EXP/"factorized_control/init_control/runs/s201/I_KD_50.pt",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compact_predictions(folder, arm, weight):
    path = folder/"predictions"/f"{arm}_s201_202504.npy"
    record = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == record.get("prediction_sha256", record.get("pred_sha256"))
    assert digest(weight) == record["sha256"]
    return np.load(path, allow_pickle=False)


def build():
    source = json.loads((HERE/"demo_cases.json").read_text())
    classes = json.loads((EXP/"review/replication/manifest.json").read_text())["classes"]
    factor = EXP/"factorized_control"
    predictions = {
        "factorized_KD":compact_predictions(factor, "D_KD", FILES["compact.pt"]),
        "long_KD":compact_predictions(factor/"init_control", "I_KD_50", FILES["long_compact.pt"]),
    }
    meta = dict(classes=classes, seed=201, files_sha256={k:digest(v) for k,v in FILES.items()}, cases=[])
    for case in source["cases"]:
        raw = case["ppi"]
        size, = (k for k in raw if k not in ("IPT_ms","DIR"))
        expected = {name:classes[values[case["row_index"]]] for name,values in predictions.items()}
        expected["position_KD"] = case["predicted"]
        meta["cases"].append(dict(flow_id=case["flow_id"], true=case["true"], expected=expected,
                                  ppi=dict(IPT_ms=raw["IPT_ms"], DIR=raw["DIR"], SIZE_bytes=raw[size])))
    temp = OUT.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name, path in FILES.items():
            archive.write(path, "혼합20_시연/"+name)
        archive.writestr("혼합20_시연/cases.json", json.dumps(meta, ensure_ascii=False, indent=2))
    temp.replace(OUT)


if __name__ == "__main__":
    build()

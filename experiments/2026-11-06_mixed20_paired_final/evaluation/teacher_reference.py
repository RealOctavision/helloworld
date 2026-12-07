"""Import teacher predictions only after their own package has committed full ordered IDs."""
import argparse
import json
import numpy as np
from readout import EXPERIMENT, MONTHS, ROOT, SEEDS, file_sha, full_meta, store_prediction

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    folder = EXPERIMENT / "teachers"
    for month in MONTHS:
        meta = full_meta(month)
        for seed in (SEEDS if args.strict else (301,)):
            if args.strict:
                source = folder / "strict/predictions" / f"{month}_s{seed}.npz"
                arm = "strict"
                known = None
            else:
                source = folder / "evaluation" / f"expanded_full_{month}.npz"
                arm = "expanded"
                report = json.loads((folder / "expanded_evaluation.json").read_text())[month]
                assert file_sha(source) == report["output_sha256"]
                known = report["full"]["natural"]
            with np.load(source) as z:
                assert np.array_equal(z["id"], meta["id"]) and np.array_equal(z["y"], meta["y"])
                pred = z["pred"]
            if known is not None:
                cm = np.bincount(meta["y"] * 20 + pred, minlength=400).reshape(20, 20)
                score = (2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))).mean()
                assert abs(score - known) < 1e-10
            store_prediction(arm, seed, month, pred, meta, source=str(source.relative_to(ROOT)), source_sha256=file_sha(source))

if __name__ == "__main__":
    main()

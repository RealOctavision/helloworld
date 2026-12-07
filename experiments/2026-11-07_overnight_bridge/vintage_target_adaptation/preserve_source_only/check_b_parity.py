"""Verify that removing the one new term reproduces the archived B control exactly."""
import json
from unittest.mock import patch

import numpy as np
import torch

import fit


def main():
    fit.st.setup()
    x, _, y, ok = fit.w44()
    target = torch.from_numpy(x[ok])
    labels = torch.from_numpy(y[ok].astype("i8"))
    report = {}
    for seed in fit.SEEDS:
        parent = fit.st.load(seed, "expanded_KD").eval().requires_grad_(False)
        ref = torch.load(fit.MID / f"block_ce_s{seed}.pt", weights_only=True, map_location="cpu")
        with np.load(fit.OUT / f"replay_inputs_s{seed}.npz") as z:
            source = torch.from_numpy(z["X"].astype("f4"))
        def zero_kl(learner, *_args, **_kwargs):
            return learner.sum() * 0
        with patch.object(fit.F, "kl_div", zero_kl):
            model, _ = fit.train(seed, parent, target, labels, source, fit.batches(seed))
        rebuilt = model.state_dict()
        assert ref.keys() == rebuilt.keys()
        errors = {k: float((value.double() - rebuilt[k].double()).abs().max())
                  for k, value in ref.items()}
        report[str(seed)] = {"checked_tensors": len(ref), "identical_tensors": sum(v == 0 for v in errors.values()),
                             "largest_abs_error": max(errors.values()), "steps": 220,
                             "source": fit.st.rc.sha(fit.MID / f"block_ce_s{seed}.pt")}
    print(json.dumps(report, indent=2), flush=True)
    fit.st.rc.dump(fit.OUT / "control_parity.json", report)
    assert all(s["largest_abs_error"] == 0 for s in report.values()), report


if __name__ == "__main__":
    main()

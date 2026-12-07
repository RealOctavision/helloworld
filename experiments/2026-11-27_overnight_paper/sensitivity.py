"""Exploratory sensitivity of CAL to kappa and pilot fraction at K=500 (fresh + external). Not pre-registered."""
import json, sys
from pathlib import Path
import numpy as np
import review_policies as rp
HERE = Path(__file__).resolve().parent
rp.BUDGETS = [500]
orig_pilots = rp.pilots
def make_pilots(div):
    def pilots(b, k, month):
        n = len(b); perm = np.random.default_rng(3681 + month).permutation(n)
        offsets = np.random.default_rng(5501 + month).random(rp.OFFSETS); m = max(1, k // div); out = []
        for off in offsets:
            pi = rp.inclusion(np.maximum(1.0, b[perm]), m); cum = pi.cumsum(); cum[-1] = m
            out.append(perm[np.searchsorted(cum, np.arange(m) + off, side="right")])
        return out
    return pilots
out = {}
for kappa in [0.25, 1.0, 4.0]:
    for div in [10, 5, 3]:
        rp.KAPPA = kappa; rp.pilots = make_pilots(div)
        r = {}
        for w in sys.argv[1:]:
            r.update({f"{w}:{k}": v for k, v in rp.__dict__[w]().items()})
        out[f"k{kappa}_d{div}"] = {k: v["500"]["CAL"] for k, v in r.items() if "500" in v}
        print(kappa, div, {g: round(float(np.mean([v for k, v in out[f'k{kappa}_d{div}'].items() if k.startswith(g)])), 3) for g in ['fresh', 'external:tls', 'external:ucd']}, flush=True)
(HERE / "sensitivity.json").write_text(json.dumps(out, indent=1) + "\n")

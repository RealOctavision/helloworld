"""Tables and hypothesis checks for review_results.json (PROTOCOL.md part B)."""
import json
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
res = json.loads((HERE / "review_results.json").read_text())
POL = ["TOP", "UNC", "TEAM", "CAL"]
KS = ["50", "100", "250", "500", "1000", "2000"]


def sign_p(w, n):
    """Two-sided exact sign test p-value (ties excluded by the caller)."""
    if n == 0:
        return float("nan")
    k = min(w, n - w)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def groups():
    g = {}
    for cohort, months in res.items():
        if cohort == "classifiers":
            continue  # exploratory, not part of the pre-registered tests
        if cohort == "external":
            for key, v in months.items():
                g.setdefault("ext:" + key.split("/")[0], {})[key] = v
        else:
            g[cohort] = months
    return g


out = {}
lines = []
for name, months in groups().items():
    lines.append(f"\n## {name} ({len(months)} dataset-months)")
    none = np.mean([m["none"] for m in months.values()])
    ece = [m["ece_bytes"] for m in months.values() if "ece_bytes" in m]
    accb = [m["acc_bytes"] for m in months.values() if "acc_bytes" in m]
    confb = [m["conf_bytes"] for m in months.values() if "conf_bytes" in m]
    lines.append(f"no review {none:.2f} | byte-weighted accuracy {np.mean(accb):.3f}, mean confidence {np.mean(confb):.3f}, ECE {np.mean(ece):.3f}")
    lines.append("| K | " + " | ".join(POL) + " |")
    lines.append("|---|" + "---:|" * len(POL))
    out[name] = {"none": none, "ece": float(np.mean(ece)) if ece else None}
    for k in KS:
        rows = [m[k] for m in months.values() if k in m and all(p in m[k] for p in POL)]
        if not rows:
            continue
        means = {p: float(np.mean([r[p] for r in rows])) for p in POL}
        out[name][k] = means
        best = min(means, key=means.get)
        lines.append(f"| {k} ({len(rows)}) | " + " | ".join(("**%.2f**" if p == best else "%.2f") % means[p] for p in POL) + " |")

# H1-H3 at K=500
lines.append("\n## Hypotheses at K=500")
g = groups()
f500 = out["fresh"]["500"]
lines.append(f"H1 fresh UNC < TOP: {f500['UNC']:.2f} vs {f500['TOP']:.2f} -> {'holds' if f500['UNC'] < f500['TOP'] else 'fails'}")
if "stale" in out and "500" in out["stale"]:
    s500 = out["stale"]["500"]
    lines.append(f"H2 stale UNC >= TEAM: {s500['UNC']:.2f} vs {s500['TEAM']:.2f} -> {'holds' if s500['UNC'] >= s500['TEAM'] else 'fails'}")
regimes = {"fresh": ["fresh"], "stale": ["stale"], "external": [n for n in g if n.startswith("ext:")]}
ok = True
for reg, names in regimes.items():
    rows = [m["500"] for n in names if n in g for m in g[n].values() if "500" in m and "CAL" in m["500"]]
    if not rows:
        lines.append(f"H3 {reg}: no data")
        continue
    means = {p: float(np.mean([r[p] for r in rows])) for p in POL}
    best_existing = min(means[p] for p in ("TOP", "UNC", "TEAM"))
    good = means["CAL"] <= 1.05 * best_existing
    ok &= good
    lines.append(f"H3a {reg}: CAL {means['CAL']:.2f} vs best existing {best_existing:.2f} (x{means['CAL'] / best_existing:.2f}) -> {'ok' if good else 'fails'}")
allrows = [m["500"] for n in g for m in g[n].values() if "500" in m and "CAL" in m["500"]]
for p in ("TOP", "UNC", "TEAM"):
    w = sum(r["CAL"] < r[p] - 1e-12 for r in allrows)
    l = sum(r["CAL"] > r[p] + 1e-12 for r in allrows)
    ok &= w / max(1, w + l) >= .5
    lines.append(f"H3b CAL vs {p}: {w} wins / {l} losses of {len(allrows)} dataset-months (sign test p={sign_p(w, w + l):.3g})")
lines.append(f"H3 overall: {'holds' if ok else 'fails'}")
text = "\n".join(lines)
print(text)
(HERE / "review_tables.md").write_text(text + "\n")
(HERE / "review_summary.json").write_text(json.dumps(out, indent=1) + "\n")

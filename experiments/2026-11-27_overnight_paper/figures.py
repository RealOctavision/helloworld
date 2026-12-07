"""Paper figures from the saved result files (no recomputation of models).
    uv run -q --with numpy --with matplotlib python figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = EXP.parent / "reports/2026-11-28_paper_draft/figures"
OUT.mkdir(parents=True, exist_ok=True)
R = EXP / "2026-11-18_report_followup/remote"
COL = {"TOP": "#7a7a7a", "TEAM": "#c97b2b", "UNC": "#2b6cb0", "CAL": "#2f855a", "B8": "#9b2c2c"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
res = json.loads((HERE / "review_results.json").read_text())
feas = json.loads((EXP / "2026-11-27_share_estimation_feasibility/results.json").read_text())
KS = [50, 100, 250, 500, 1000, 2000]


def curve(months, pol):
    xs, ys = [], []
    for k in KS:
        v = [m[str(k)][pol] for m in months.values() if str(k) in m and pol in m[str(k)]]
        if v:
            xs.append(k)
            ys.append(np.mean(v))
    return xs, ys


# Figure 1: CCDF of flow bytes (fresh) with Hill slope annotation
b = np.load(R / "fresh/bytes.npy").astype("f8")
x = np.sort(b)[::-1]
ccdf = np.arange(1, len(x) + 1) / len(x)
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
ax[0].loglog(x[::50], ccdf[::50], color="#2b6cb0")
ax[0].set_xlabel("flow bytes")
ax[0].set_ylabel("P(B > b)")
ax[0].set_title("(a) per-flow bytes, 2.37 M flows")
cum = np.cumsum(x) / x.sum()
ax[1].semilogx(np.arange(1, len(x) + 1) / len(x) * 100, cum * 100, color="#2b6cb0")
ax[1].axvline(1, color="#999", lw=.8, ls="--")
ax[1].set_xlabel("top % of flows (by bytes)")
ax[1].set_ylabel("% of all bytes")
ax[1].set_title("(b) top 1%% of flows carry %.0f%% of bytes" % (cum[len(x) // 100] * 100))
fig.tight_layout()
fig.savefig(OUT / "fig1_heavy_tail.png")

# Figure 2: error vs budget, fresh / stale / external
panels = [("fresh", res.get("fresh", {}), "(a) fresh model, CESNET-QUICEXT-25"),
          ("stale", res.get("stale", {}), "(b) stale past-only models")]
ext = res.get("external", {})
panels.append(("tls", {k: v for k, v in ext.items() if k.startswith("tls")}, "(c) CESNET-TLS-Year22"))
panels.append(("ucd", {k: v for k, v in ext.items() if k == "ucd/201804"}, "(d) UC Davis QUIC, Apr 2018"))
fig, ax = plt.subplots(1, 4, figsize=(10, 2.7))
for a, (name, months, title) in zip(ax, panels):
    if not months:
        a.set_title(title + " (pending)")
        continue
    for pol in ["TOP", "TEAM", "UNC", "CAL"]:
        xs, ys = curve(months, pol)
        if xs:
            a.plot(xs, ys, marker="o", ms=3, color=COL[pol], label=pol)
    if name == "fresh":
        f = feas["accurate"]["mean"]
        xs = [k for k in KS if str(k) in f]
        a.plot(xs, [f[str(k)]["B8A_soft"]["tv"] for k in xs], marker="s", ms=3, ls="--", color=COL["B8"], label="B8 (unbiased)")
    a.set_xscale("log")
    a.set_xlabel("labels per month (K)")
    a.set_title(title, fontsize=8)
ax[0].set_ylabel("monthly share error (TV, pp)")
ax[0].legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig2_budget_curves.png")

# Figure 3: coverage of design-based intervals
f = feas["accurate"]["mean"]
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for name, col, lab in [("B8A_soft", COL["B8"], "take-all + Neyman (bytes)"), ("B8B_soft", "#d69e2e", "take-all + Neyman (exp. residual)"), ("DIFF_SRS_soft", "#718096", "uniform difference")]:
    xs = [k for k in KS if str(k) in f]
    ax.plot(xs, [f[str(k)][name]["cov_major"] for k in xs], marker="o", ms=3, color=col, label=lab)
ax.axhline(.95, color="#999", ls="--", lw=.8)
ax.set_xscale("log")
ax.set_ylim(0, 1)
ax.set_xlabel("labels per month (K)")
ax.set_ylabel("95 % CI coverage (services ≥1 %)")
ax.legend(frameon=False, fontsize=6)
fig.tight_layout()
fig.savefig(OUT / "fig3_coverage.png")
print("figures written to", OUT)

# Figure 4: worst-case ratio to the best policy across regimes
reg = {"fresh": res["fresh"], "stale": res["stale"], "tls": {k: v for k, v in ext.items() if k.startswith("tls")},
       "ucd": {k: v for k, v in ext.items() if k.startswith("ucd")}}
worst = {p: [] for p in ["TOP", "TEAM", "UNC", "CAL"]}
regret = {}
for k in KS:
    w = {p: 0 for p in worst}
    for n, ms in reg.items():
        rows = [v[str(k)] for v in ms.values() if str(k) in v]
        if not rows:
            continue
        m = {p: np.mean([x[p] for x in rows]) for p in worst}
        bst = min(m.values())
        for p in worst:
            w[p] = max(w[p], m[p] / bst)
        regret.setdefault(str(k), {})[n] = {p: m[p] / bst for p in worst}
    for p in worst:
        worst[p].append(w[p])
(HERE / "regret.json").write_text(json.dumps(regret, indent=1) + "\n")
fig, ax = plt.subplots(figsize=(3.4, 2.6))
for p in worst:
    ax.plot(KS, worst[p], marker="o", ms=3, color=COL[p], label=p)
ax.axhline(1, color="#999", lw=.8)
ax.set_xscale("log")
ax.set_xlabel("labels per month (K)")
ax.set_ylabel("worst-case error / best policy")
ax.set_title("across fresh, stale, TLS, UC Davis", fontsize=8)
ax.legend(frameon=False, fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "fig4_worst_case.png")

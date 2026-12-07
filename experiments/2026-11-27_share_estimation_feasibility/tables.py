"""Markdown tables from results.json (uv run -q --with numpy python tables.py)."""
import json
from pathlib import Path

res = json.loads((Path(__file__).resolve().parent / "results.json").read_text())
CI = {"accurate": ["HT_SRS", "DIFF_SRS_hard", "DIFF_SRS_soft", "DIFF_STRAT_soft", "B8A_hard", "B8A_soft", "B8B_soft"],
      "stale": ["HT_SRS", "DIFF_SRS_hard", "B8A_hard"]}
FIX = {"accurate": ["TOP", "UNC", "TEAM"], "stale": ["TOP", "TEAM"]}

for cohort in ("accurate", "stale"):
    m = res[cohort]["mean"]
    Ks = [k for k in map(str, res["budgets"]) if k in m]
    print(f"\n## {cohort}: 월평균 TV (%p), no review = {m['none_hard']:.2f}" + (f", soft sum = {m['none_soft']:.2f}" if "none_soft" in m else ""))
    print("| 방법 | " + " | ".join(f"K={k}" for k in Ks) + " |")
    print("|---|" + "---:|" * len(Ks))
    for name in FIX[cohort]:
        print(f"| {name} | " + " | ".join(f"{m[k][name]:.2f}" for k in Ks) + " |")
    for name in CI[cohort]:
        print(f"| {name} | " + " | ".join(f"{m[k][name]['tv']:.2f}" for k in Ks) + " |")
    print(f"\n### {cohort}: 신뢰구간 (K=100 / K=500)")
    print("| 방법 | 포함률(1%+) | 포함률(전체) | 동시 | 동시 Bonf. | 폭(%p, 1%+) | p90 TV | 최대 편향/MC SE |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in CI[cohort]:
        a, b = m["100"][name], m["500"][name]
        f = lambda key, d=2: f"{a[key]:.{d}f} / {b[key]:.{d}f}"
        print(f"| {name} | {f('cov_major')} | {f('cov_present')} | {f('simul')} | {f('simul_bonf')} | "
              f"{f('width_major_pp')} | {f('tv_p90')} | {f('max_bias_in_mcse', 1)} |")

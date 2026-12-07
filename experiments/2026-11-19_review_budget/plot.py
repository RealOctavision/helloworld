"""Draw review-budget curves from results.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
for f in font_manager.findSystemFonts():
    if "AppleSDGothicNeo" in f:
        font_manager.fontManager.addfont(f)
plt.rcParams["font.family"] = "Apple SD Gothic Neo"
d = json.loads((HERE / "results.json").read_text())
K = d["budgets"]
series = [("top", "바이트가 큰 것부터", "#A9ADB3"), ("team", "자주 틀리는 서비스부터 (팀)", "#8B0029"), ("split_corr", "보정 추정 (사전 설계)", "#14263D")]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=False)
for ax, key, title in [(axes[0], "accurate_main_test", "정확한 모델 · 주 평가 12개월"), (axes[1], "stale_past_models", "낡은 모델 · 2025년 3~5월, 3개 시드")]:
    m = d[key]["mean"]
    ax.axhline(m["none"], color="#D8D8DB", lw=2, ls="--")
    ax.text(K[-1], m["none"], f" 확인 안 함 {m['none']:.2f}", va="bottom", ha="right", color="#585F69", fontsize=11)
    for s, label, c in series:
        ys = [m[f"{s}/{k}"] for k in K]
        ax.plot(K, ys, marker="o", ms=5, lw=2, color=c, label=label)
    ax.set_xscale("log"); ax.set_xticks(K); ax.set_xticklabels([str(k) for k in K])
    ax.set_title(title, fontsize=14, loc="left"); ax.set_xlabel("매달 확인한 흐름 수"); ax.set_ylabel("월별 통신량 오차 (%p)")
    ax.set_ylim(0, max(6.2, m["none"] * 1.1)); ax.grid(axis="y", color="#EEEEF0"); ax.spines[["top", "right"]].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=11, loc="lower center", ncol=3, bbox_to_anchor=(.5, -0.02))
fig.tight_layout(rect=(0, .07, 1, 1))
fig.savefig(HERE / "review_budget_curves.png", dpi=180)
print("saved")

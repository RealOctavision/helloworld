"""Per-service feature distributions (ETRI-style boxplots) from the training split.

Data: experiments/2026-11-18_final_headtohead/train (4,734,409 flows; same 53-class training set as the report).
  X: (N,3,30) int32 = [IPT ms, direction (+1 send / -1 receive / 0 pad), size bytes] for the first 30 packets
  s: (N,37) float32 = BYTES, BYTES_REV, PACKETS, PACKETS_REV, PHIST_SRC_SIZES x8, PHIST_DST_SIZES x8,
                      DURATION, PHIST_SRC_IPT x8, PHIST_DST_IPT x8
  y: class index into CLASSES (order from 2026-11-15_weak8_colab/assets/classes_manifest.json)
Up to 20,000 random flows per service (seed 0). Descriptive only; no model involved.
Usage: python feature_viz.py OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'experiments/2026-11-18_final_headtohead/train'
CLASSES = json.load(open(ROOT / 'experiments/2026-11-15_weak8_colab/assets/classes_manifest.json'))['classes']
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9c9c9c', 'xtick.color': '#444', 'ytick.color': '#444'})
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GRID = '#e6e6e6'

NAME = {'youtube': 'YouTube', 'instagram': 'Instagram', 'facebook-media': 'Facebook\nMedia',
        'discord': 'Discord', 'spotify': 'Spotify', 'google-drive': 'Google\nDrive', 'google-docs': 'Google\nDocs',
        'default-background': '일반\n배경', 'google-translate': 'Google\nTranslate', 'google-imasdk': 'Google\nIMA SDK',
        'google-fonts': 'Google\nFonts', 'google-gstatic': 'Google\ngstatic'}

X = np.load(TRAIN / 'X.npy', mmap_mode='r'); S = np.load(TRAIN / 's.npy', mmap_mode='r'); Y = np.load(TRAIN / 'y.npy')
rng = np.random.default_rng(0)

def sample(name, k=20000):
    idx = np.flatnonzero(Y == CLASSES.index(name))
    idx = np.sort(rng.choice(idx, min(k, len(idx)), replace=False))
    return np.asarray(X[idx]), np.asarray(S[idx])

def boxes(ax, values, names, ylabel, log=True, title=None):
    data = [np.log10(np.maximum(v, 1e-3)) if log else v for v in values]
    bp = ax.boxplot(data, widths=0.55, showfliers=False, patch_artist=True,
                    medianprops=dict(color='#1a1a1a', lw=1.6), whiskerprops=dict(color='#777', lw=1),
                    capprops=dict(color='#777', lw=1), boxprops=dict(lw=0))
    for patch, c in zip(bp['boxes'], PALETTE):
        patch.set_facecolor(c); patch.set_alpha(0.9)
    ax.set_xticks(range(1, len(names) + 1), [NAME[n] for n in names], fontsize=8.5)
    ax.set_ylabel(ylabel)
    if log:
        lo, hi = ax.get_ylim()
        ticks = np.arange(np.floor(lo), np.ceil(hi) + 1)
        ax.set_yticks(ticks, [f'{10**t:,.0f}' if t >= 0 else f'{10**t:g}' for t in ticks])
        ax.set_ylim(lo, hi)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    if title: ax.set_title(title, loc='left', fontsize=11, fontweight='bold')

def first30(x):
    ipt, d, size = x[:, 0].astype(float), x[:, 1], x[:, 2].astype(float)
    return dict(recv30=(size * (d == -1)).sum(1), sent30=(size * (d == 1)).sum(1),
                n30=(d != 0).sum(1), span30=ipt.sum(1) / 1000)

def whole(s):
    return dict(recv=s[:, 1], sent=s[:, 0], pkts=s[:, 2] + s[:, 3], dur=s[:, 20],
                ratio=(s[:, 1] + 1) / (s[:, 0] + 1))

summary = {}

# Figure 1: whole-flow statistics, 8 services (like ETRI slide 14: total BPS/PPS per class)
svc1 = ['youtube', 'instagram', 'facebook-media', 'discord', 'spotify', 'google-drive', 'google-docs', 'default-background']
W = {n: whole(sample(n)[1]) for n in svc1}
fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
boxes(axes[0, 0], [W[n]['recv'] for n in svc1], svc1, '바이트 (로그 눈금)', title='① 흐름 전체에서 받은 바이트')
boxes(axes[0, 1], [W[n]['pkts'] for n in svc1], svc1, '패킷 수 (로그 눈금)', title='② 흐름 전체 패킷 수 (보냄+받음)')
boxes(axes[1, 0], [W[n]['dur'] for n in svc1], svc1, '초 (로그 눈금)', title='③ 흐름 지속시간')
boxes(axes[1, 1], [W[n]['ratio'] for n in svc1], svc1, '받은 바이트 ÷ 보낸 바이트 (로그 눈금)', title='④ 내려받기 비율')
fig.suptitle('서비스별 흐름 전체 통계 분포 (학습 자료, 서비스당 무작위 최대 2만 흐름 · 상자 = 사분범위, 가로선 = 중앙값)',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / 'fig1_wholeflow_by_service.png', dpi=200); plt.close(fig)
summary['fig1'] = {n: {k: float(np.median(v)) for k, v in W[n].items()} for n in svc1}

# Figure 2: Google services sharing servers - first 30 packets look alike, whole flow differs (report 3.4, 7.2)
svc2 = ['google-drive', 'google-docs', 'google-translate', 'google-imasdk', 'google-fonts', 'google-gstatic']
F, G = {}, {}
for n in svc2:
    x, s = sample(n); F[n] = first30(x); G[n] = whole(s)
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
boxes(axes[0], [F[n]['recv30'] for n in svc2], svc2, '받은 바이트 (로그 눈금)', title='처음 30개 패킷에서 받은 바이트')
boxes(axes[1], [G[n]['recv'] for n in svc2], svc2, '받은 바이트 (로그 눈금)', title='흐름 전체에서 받은 바이트')
boxes(axes[2], [G[n]['dur'] for n in svc2], svc2, '초 (로그 눈금)', title='흐름 지속시간')
fig.suptitle('같은 Google 서버를 쓰는 6개 서비스: 피처 하나만 보면 분포가 크게 겹친다 → 여러 피처를 함께 봐야 구분된다',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(OUT / 'fig2_google_first30_vs_whole.png', dpi=200); plt.close(fig)
summary['fig2'] = {n: {'recv30_median': float(np.median(F[n]['recv30'])), 'recv_whole_median': float(np.median(G[n]['recv'])),
                       'recv30_iqr': [float(q) for q in np.percentile(F[n]['recv30'], [25, 75])],
                       'recv_whole_iqr': [float(q) for q in np.percentile(G[n]['recv'], [25, 75])]} for n in svc2}

# Figure 3: first-30-packet sequence shape - median size of received/sent packet at each position
svc3 = ['youtube', 'discord', 'google-drive', 'instagram']
fig, axes = plt.subplots(1, len(svc3), figsize=(14, 3.8), sharey=True)
pos = np.arange(1, 31)
for ax, n, c in zip(axes, svc3, PALETTE):
    x, _ = sample(n); d, size = x[:, 1], x[:, 2].astype(float)
    for sign, lab, ls in [(1, '보낸 패킷', '--'), (-1, '받은 패킷', '-')]:
        m = np.where(d == sign, size, np.nan)
        ok = (d == sign).sum(0) >= 200
        med = np.where(ok, np.nanmedian(np.where(ok, m, 0), 0), np.nan)
        ax.plot(pos, med, ls, color=c if sign == -1 else '#777', lw=2, label=lab)
    ax.set_title(NAME[n].replace('\n', ' '), loc='left', fontsize=11, fontweight='bold')
    ax.set_xlabel('패킷 순서'); ax.set_xticks([1, 10, 20, 30])
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
axes[0].set_ylabel('패킷 크기 중앙값 (byte)')
fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=9.5, loc='upper right', ncol=2, bbox_to_anchor=(0.99, 0.99))
fig.suptitle('처음 30개 패킷의 크기 패턴 (위치별 중앙값, 그 위치에 해당 방향 패킷이 200개 이상인 경우만)',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT / 'fig3_first30_size_pattern.png', dpi=200); plt.close(fig)

json.dump(summary, open(OUT / 'summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summary['fig2'], indent=1))

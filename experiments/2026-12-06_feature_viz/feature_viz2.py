"""More feature pictures from the same training split (see feature_viz.py for data layout).
fig4: 'flow barcode' - 300 random flows per service, each row = one flow, 30 columns = packets,
      color = direction x size (blue received, orange sent, darker = bigger, white = no packet).
      Rows sorted by number of packets for readability.
fig5: whole-flow histograms (PHIST) - share of packets in each size bin / interval bin, per service, as heatmaps.
Usage: python feature_viz2.py OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / 'experiments/2026-11-18_final_headtohead/train'
CLASSES = json.load(open(ROOT / 'experiments/2026-11-15_weak8_colab/assets/classes_manifest.json'))['classes']
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False, 'font.size': 10})
X = np.load(TRAIN / 'X.npy', mmap_mode='r'); S = np.load(TRAIN / 's.npy', mmap_mode='r'); Y = np.load(TRAIN / 'y.npy')
rng = np.random.default_rng(0)
NAME = {'youtube': 'YouTube', 'instagram': 'Instagram', 'facebook-media': 'Facebook Media', 'facebook-messenger': 'Messenger',
        'discord': 'Discord', 'spotify': 'Spotify', 'tiktok': 'TikTok', 'google-drive': 'Google Drive', 'google-docs': 'Google Docs',
        'google-translate': 'Google Translate', 'google-imasdk': 'Google IMA SDK', 'google-fonts': 'Google Fonts',
        'google-gstatic': 'Google gstatic', 'google-ads': 'Google Ads', 'usercentrics': 'Usercentrics',
        'default-background': '일반 배경', 'google-background': 'Google 배경', 'whatsapp': 'WhatsApp', 'dns-doh': 'DNS over HTTPS'}

def pick(name, k):
    idx = np.flatnonzero(Y == CLASSES.index(name))
    return np.sort(rng.choice(idx, min(k, len(idx)), replace=False))

# fig4: flow barcodes
svc = ['youtube', 'instagram', 'discord', 'spotify', 'google-drive', 'google-docs', 'google-fonts', 'default-background']
cmap = LinearSegmentedColormap.from_list('dir', ['#f47230', '#fde3d4', '#ffffff', '#d6e7fb', '#1b64be'])
fig, axes = plt.subplots(2, 4, figsize=(15, 9), gridspec_kw={'hspace': 0.38})
for ax, n in zip(axes.flat, svc):
    x = np.asarray(X[pick(n, 300)]); d, size = x[:, 1], x[:, 2].astype(float)
    img = -d * np.minimum(size, 1300)        # received (+) blue, sent (-) orange
    img = img[np.argsort((d != 0).sum(1), kind='stable')]
    ax.imshow(img, aspect='auto', cmap=cmap, norm=TwoSlopeNorm(0, -1300, 1300), interpolation='nearest')
    ax.set_title(NAME[n], loc='left', fontsize=11, fontweight='bold')
    ax.set_xticks([0, 9, 19, 29], [1, 10, 20, 30]); ax.set_yticks([])
    ax.set_xlabel('패킷 순서', fontsize=9)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0, 0].set_ylabel('흐름 300개 (패킷 수 순 정렬)', fontsize=9); axes[1, 0].set_ylabel('흐름 300개 (패킷 수 순 정렬)', fontsize=9)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=TwoSlopeNorm(0, -1300, 1300))
cb = fig.colorbar(sm, ax=axes, orientation='horizontal', fraction=0.03, pad=0.08, aspect=50)
cb.set_ticks([-1300, -600, 0, 600, 1300], labels=['보냄 1300B', '보냄 600B', '패킷 없음', '받음 600B', '받음 1300B'])
fig.suptitle('흐름 바코드: 서비스마다 처음 30개 패킷의 방향·크기 배열이 다르다 (학습 자료, 서비스당 무작위 300 흐름)',
             x=0.01, ha='left', fontsize=12)
fig.savefig(OUT / 'fig4_flow_barcode.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# fig5: whole-flow size / interval histograms as heatmaps
svc5 = ['youtube', 'instagram', 'facebook-media', 'tiktok', 'spotify', 'discord', 'whatsapp', 'dns-doh',
        'google-drive', 'google-docs', 'google-translate', 'google-imasdk', 'google-fonts', 'google-gstatic',
        'google-ads', 'usercentrics', 'google-background', 'default-background']
size_bins = ['0–15', '16–31', '32–63', '64–127', '128–255', '256–511', '512–1024', '>1024']
ipt_bins = ['0–15', '16–31', '32–63', '64–127', '128–255', '256–511', '512–1024', '>1024']
blocks = {'받은 패킷 크기 (byte)': (12, 20, size_bins), '보낸 패킷 크기 (byte)': (4, 12, size_bins),
          '받은 패킷 간격 (ms)': (29, 37, ipt_bins), '보낸 패킷 간격 (ms)': (21, 29, ipt_bins)}
mats = {k: [] for k in blocks}
for n in svc5:
    s = np.asarray(S[pick(n, 20000)])
    for k, (a, b, _) in blocks.items():
        h = s[:, a:b]; tot = h.sum(1, keepdims=True)
        mats[k].append((h / np.maximum(tot, 1))[tot[:, 0] > 0].mean(0))
seq = LinearSegmentedColormap.from_list('seq', ['#f4f8fe', '#9dc8f7', '#338ced', '#1757ac', '#0e3d7e'])
fig, axes = plt.subplots(1, 4, figsize=(17, 7.2), sharey=True)
for ax, (k, (_, _, labels)) in zip(axes, blocks.items()):
    m = np.array(mats[k]) * 100
    ax.imshow(m, aspect='auto', cmap=seq, vmin=0, vmax=70)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if m[i, j] >= 10: ax.text(j, i, f'{m[i, j]:.0f}', ha='center', va='center', fontsize=7.5,
                                      color='white' if m[i, j] >= 40 else '#1a1a1a')
    ax.set_xticks(range(8), labels, rotation=45, ha='right', fontsize=8)
    ax.set_title(k, loc='left', fontsize=11, fontweight='bold')
    for sp in ax.spines.values(): sp.set_visible(False)
axes[0].set_yticks(range(len(svc5)), [NAME[n] for n in svc5])
fig.suptitle('흐름 전체 패킷 분포 (흐름마다 구간별 비율을 구해 서비스별 평균, %) · 숫자는 10% 이상만 표시',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / 'fig5_wholeflow_histograms.png', dpi=200); plt.close(fig)
print('ok')

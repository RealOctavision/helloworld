"""What the representative model uses.
fig6: XGBoost total-gain importance of the representative model's flow-statistics tree
      (experiments/2026-11-21_widehead_final/all53/tree.ubj, sha256 bc47ce69..., the tree in domain_cnn g815 frozen.json),
      grouped by feature family and the top 15 single features. Input = stats69 (domain_cnn/features.py).
fig7: t-SNE map of the domain-decomposed CNN (seed 815, base stage, base.pt) hidden layer (2048, after GELU),
      700 random flows per service from the selection zone (not the test set).
Usage: GROUPS=1 python feature_viz3.py OUT_DIR
"""
import os, sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / 'experiments'
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
CLASSES = json.load(open(EXP / '2026-11-15_weak8_colab/assets/classes_manifest.json'))['classes']
plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c'})
BLUE = '#257de0'; GRID = '#e6e6e6'
PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']

# ---- stats69 feature names (order from features.stats69) ----
BINS_B = ['0–15B', '16–31B', '32–63B', '64–127B', '128–255B', '256–511B', '512–1024B', '>1024B']
BINS_T = ['0–15ms', '16–31ms', '32–63ms', '64–127ms', '128–255ms', '256–511ms', '512–1024ms', '>1024ms']
names, groups = [], []
for n in ['보낸 바이트', '받은 바이트', '보낸 패킷 수', '받은 패킷 수']: names.append(n); groups.append('바이트·패킷 수')
for who, bins, grp in [('보낸 크기', BINS_B, '보낸 패킷 크기 분포'), ('받은 크기', BINS_B, '받은 패킷 크기 분포')]:
    for kind in ['비율', '개수']:
        for b in bins: names.append(f'{who} {b} {kind}'); groups.append(grp)
names.append('지속시간'); groups.append('지속시간')
for who, grp in [('보낸 간격', '보낸 패킷 간격 분포'), ('받은 간격', '받은 패킷 간격 분포')]:
    for kind in ['비율', '개수']:
        for b in BINS_T: names.append(f'{who} {b} {kind}'); groups.append(grp)
assert len(names) == 69

imp = OUT / 'tree_importance.json'
if not imp.exists():
    import xgboost as xgb
    b = xgb.Booster(); b.load_model(str(EXP / '2026-11-21_widehead_final/all53/tree.ubj'))
    json.dump({t: b.get_score(importance_type=t) for t in ['total_gain', 'weight']}, open(imp, 'w'))
gain = json.load(open(imp))['total_gain']
g = np.zeros(69)
for k, v in gain.items(): g[int(k[1:])] = v
g = g / g.sum() * 100
order_groups = ['받은 패킷 크기 분포', '보낸 패킷 크기 분포', '바이트·패킷 수', '받은 패킷 간격 분포', '보낸 패킷 간격 분포', '지속시간']
gsum = {k: g[[i for i in range(69) if groups[i] == k]].sum() for k in order_groups}
order_groups.sort(key=lambda k: -gsum[k])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.8), gridspec_kw={'width_ratios': [1, 1.25]})
y = np.arange(len(order_groups))[::-1]
a1.barh(y, [gsum[k] for k in order_groups], color=BLUE, height=0.6)
for yi, k in zip(y, order_groups):
    a1.text(gsum[k] + 0.6, yi, f'{gsum[k]:.1f}%', va='center', fontsize=10)
    a1.text(-0.6, yi, f'{sum(1 for gg in groups if gg == k)}개', va='center', ha='right', fontsize=8, color='#777')
a1.set_yticks(y, order_groups); a1.tick_params(axis='y', pad=26)
a1.set_xlabel('전체 정보 이득(total gain) 중 비율 (%)'); a1.xaxis.grid(True, color=GRID); a1.set_axisbelow(True)
a1.set_xlim(0, max(gsum.values()) * 1.18)
a1.set_title('피처 묶음별 기여 (회색 숫자 = 묶음 안 피처 수)', loc='left', fontsize=11, fontweight='bold')
top = np.argsort(-g)[:15]
y2 = np.arange(15)[::-1]
a2.barh(y2, g[top], color=BLUE, height=0.6)
for yi, i in zip(y2, top): a2.text(g[i] + 0.15, yi, f'{g[i]:.1f}%', va='center', fontsize=9)
a2.set_yticks(y2, [names[i] for i in top], fontsize=9)
a2.set_xlabel('전체 정보 이득 중 비율 (%)'); a2.xaxis.grid(True, color=GRID); a2.set_axisbelow(True)
a2.set_xlim(0, g[top[0]] * 1.15)
a2.set_title('개별 피처 상위 15개', loc='left', fontsize=11, fontweight='bold')
fig.suptitle('대표 모델의 흐름 통계 트리(XGBoost)가 어떤 피처로 판단하나 · 통계 69개, 53개 서비스 × 400라운드의 분기 이득 합',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(OUT / 'fig6_tree_feature_importance.png', dpi=200); plt.close(fig)
json.dump({'groups': gsum, 'top15': [[names[i], float(g[i])] for i in top]}, open(OUT / 'fig6_summary.json', 'w'), ensure_ascii=False, indent=1)
print('fig6', {k: round(v, 1) for k, v in gsum.items()})

# ---- fig7: CNN embedding ----
os.environ['GROUPS'] = '1'
sys.path.insert(0, str(EXP / '2026-11-22_domain_cnn'))
import torch, core
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
core.setup(4)
m = core.Classifier(815, 'with_ipt', 'position', 'public', 'train')
m.load_state_dict(torch.load(EXP / '2026-11-22_domain_cnn/results/g815/base.pt', map_location='cpu', weights_only=True))
m.eval()
SEL = EXP / '2026-11-18_final_headtohead/selection'
X = np.load(SEL / 'X.npy', mmap_mode='r'); Y = np.load(SEL / 'y.npy')
svc = ['youtube', 'instagram', 'discord', 'spotify', 'google-drive', 'google-docs', 'google-translate', 'google-fonts']
LABEL = {'youtube': 'YouTube', 'instagram': 'Instagram', 'discord': 'Discord', 'spotify': 'Spotify', 'google-drive': 'Google Drive',
         'google-docs': 'Google Docs', 'google-translate': 'Google Translate', 'google-fonts': 'Google Fonts'}
rng = np.random.default_rng(0)
idx, lab = [], []
for j, n in enumerate(svc):
    pool = np.flatnonzero(Y == CLASSES.index(n)); pick = np.sort(rng.choice(pool, min(700, len(pool)), replace=False))
    idx.append(pick); lab.append(np.full(len(pick), j))
idx = np.concatenate(idx); lab = np.concatenate(lab)
hidden = []
hook = m.head[2].register_forward_hook(lambda mod, i, o: hidden.append(o.detach().numpy()))
with torch.no_grad():
    for lo in range(0, len(idx), 1024):
        m(torch.as_tensor(np.asarray(X[idx[lo:lo + 1024]]), dtype=torch.float32))
hook.remove()
H = np.concatenate(hidden)
Z = TSNE(2, perplexity=40, init='pca', random_state=0).fit_transform(PCA(50, random_state=0).fit_transform(H))
fig, ax = plt.subplots(figsize=(10.5, 8))
for j, n in enumerate(svc):
    p = Z[lab == j]
    ax.scatter(p[:, 0], p[:, 1], s=9, color=PALETTE[j], alpha=0.75, linewidths=0, label=LABEL[n])
    cx, cy = np.median(p, 0)
    ax.text(cx, cy, LABEL[n], fontsize=10, fontweight='bold', ha='center', va='center',
            bbox=dict(boxstyle='round,pad=0.25', fc='white', ec=PALETTE[j], lw=1.2, alpha=0.9))
ax.set_xticks([]); ax.set_yticks([])
for sp in ax.spines.values(): sp.set_visible(False)
ax.legend(frameon=False, markerscale=2.5, fontsize=9, loc='upper left', bbox_to_anchor=(1.0, 1.0))
ax.set_title('CNN이 처음 30개 패킷에서 만든 표현의 2차원 지도 (t-SNE)\n'
             '도메인 분해 CNN(시드 815) 분류층 은닉 2048차원 · 선택 구역에서 서비스당 무작위 700 흐름 · 점 하나 = 흐름 하나',
             loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(OUT / 'fig7_cnn_tsne.png', dpi=200); plt.close(fig)
print('fig7 done', H.shape)

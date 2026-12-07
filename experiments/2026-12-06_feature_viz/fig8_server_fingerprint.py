"""fig8: smallest received / sent packet per flow, from small_packets_sample.npz (made by check_small_packets.py).
Connection-ID lengths fixed (client CID 0 B, server CID 8 B) so CID length cannot explain the difference.
Usage: python fig8_server_fingerprint.py OUT_DIR
"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
E = json.load(open(ROOT / 'research/2026-09-22_plan_support/data/inspection.json'))['APP_enum']
OUT = Path(sys.argv[1])
C = dict(np.load(OUT / 'small_packets_sample.npz'))
names = [E[str(a)] for a in range(53)]
plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c'})
PALETTE = ['#257de0', '#f47230', '#00b894', '#6a4ce2']

def prov(n):
    if n.startswith(('google-', 'youtube', 'firebase', 'chrome-')): return 'Google'
    if n.startswith(('facebook-', 'instagram', 'whatsapp')): return 'Meta'
    return 'other'
P = np.array([prov(n) for n in names])[C['app']]
ok = np.isfinite(C['rmin']) & np.isfinite(C['smin']) & (C['occid'] == 0) & (C['scid'] == 8)
bg = C['app'] == 0
app = lambda n: C['app'] == names.index(n)

groups_r = [('Google 서비스 라벨', P == 'Google'), ('Meta 서비스 라벨', P == 'Meta'),
            ('일반 배경 → Google 서버 (ASN 396982)', bg & (C['asn'] == 396982)),
            ('일반 배경 → Meta 서버 (ASN 32934)', bg & (C['asn'] == 32934))]
groups_s = [('YouTube (Google 서버)', app('youtube')), ('Facebook Web (Meta 서버)', app('facebook-web')),
            ('Instagram (Meta 서버)', app('instagram'))]
bins = np.arange(15.5, 64.5, 1)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.0))
summary = {}
for ax, groups, key, title in [(a1, groups_r, 'rmin', '① 서버가 보낸 가장 작은 패킷 (받은 쪽)'),
                                (a2, groups_s, 'smin', '② 클라이언트가 보낸 가장 작은 패킷 (보낸 쪽)')]:
    for (lab, m), c in zip(groups, PALETTE):
        v = C[key][m & ok]
        ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype='step', lw=2, color=c,
                label=f'{lab}  · 중앙값 {np.median(v):.0f}B · n={len(v):,}')
        summary[f'{key}:{lab}'] = {'n': int(len(v)), 'median': float(np.median(v)), 'share_lt32': float(np.mean(v < 32))}
    ax.axvline(31.5, color='#9c9c9c', ls=':', lw=1.2)
    ax.text(31.2, ax.get_ylim()[1] * 0.97, '16–31B 구간 | 32–63B 구간', ha='center', va='top', fontsize=8.5, color='#666',
            bbox=dict(fc='white', ec='none', pad=1))
    ax.set_xlabel('흐름에서 가장 작은 패킷 크기 (byte)'); ax.set_ylabel('흐름 비율 (%)')
    ax.yaxis.grid(True, color='#e6e6e6'); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', fontsize=11, fontweight='bold')
    ax.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0.0, -0.24))
fig.suptitle('작은 패킷 크기는 서버 소프트웨어의 지문이다: 같은 일반 배경 라벨이라도 Meta 서버로 가면 Meta와 같은 크기\n'
             '원본 M 데이터 24일치 · 연결 ID 길이(클라이언트 0B, 서버 8B)를 같게 맞춘 흐름만',
             x=0.01, ha='left', fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(OUT / 'fig8_server_fingerprint.png', dpi=200, bbox_inches='tight'); plt.close(fig)
json.dump(summary, open(OUT / 'fig8_summary.json', 'w'), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))

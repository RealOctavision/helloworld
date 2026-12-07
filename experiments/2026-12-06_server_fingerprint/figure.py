"""fig9: server-fingerprint alarms (label-free, past-only) vs accuracy of a model trained Jun-Aug 2024 (pw815w9),
per operator, over the 360 days. Top: online alarm score (max TVD over channels, online_alarm.py) for Google (AS15169),
Meta (AS32934) and the other 5 operators (gray). Bottom: 7-day weighted accuracy on XS flows to Google / Meta / other
servers (XS 360-day sample, ASN joined by ID).
Usage: python figure.py
"""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/2026-11-28_past_future/drift'))
from common import XS, load, pred, weights  # noqa: E402
plt.rcParams.update({'font.family': 'AppleGothic', 'axes.unicode_minus': False, 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': '#9c9c9c'})
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#9c9c9c'
S = json.load(open(H / 'online_series.json')); AL = json.load(open(H / 'online_alarm.json'))['0.15']
days = [datetime.strptime(str(x), '%Y%m%d') for x in S['days']]
def score(op): return np.nanmax(np.array([[np.nan if v is None else v for v in s] for s in S['series'][str(op)].values()], float), 0)

y, d = (np.asarray(a) for a in load('y', 'day', base=XS)); w = weights(XS)
asn = np.load(ROOT / 'tmp/server_fp/xs_asn.npy'); ok = pred('pw815w9', 'w9', 'xs') == y
xd = np.unique(d)
def acc7(m):
    num = np.array([np.sum(w[(d == x) & m] * ok[(d == x) & m]) for x in xd]); den = np.array([np.sum(w[(d == x) & m]) for x in xd])
    ker = np.ones(7); n, dn = np.convolve(num, ker, 'same'), np.convolve(den, ker, 'same')
    return np.where(dn > 0, n / np.maximum(dn, 1e-9) * 100, np.nan)
xdays = [datetime.strptime(str(x), '%Y%m%d') for x in xd]

fig, (a1, a2) = plt.subplots(2, 1, figsize=(14, 7.6), sharex=True, gridspec_kw={'height_ratios': [1, 1.2], 'hspace': 0.12})
for op in S['series']:
    if op in ('15169', '32934'): continue
    a1.plot(days, score(op), color=GRAY, lw=1, alpha=0.6)
a1.plot([], [], color=GRAY, lw=1, label='기타 운영사 5곳 (Google Cloud, Cloudflare, Fastly, Microsoft, Akamai)')
a1.plot(days, score(15169), color=BLUE, lw=2, label='Google 서버 (AS15169)')
a1.plot(days, score(32934), color=ORANGE, lw=2, label='Meta 서버 (AS32934)')
a1.axhline(0.15, color='#444', ls=':', lw=1); a1.text(days[2], 0.155, '경보 기준 0.15', fontsize=8.5, color='#444', va='bottom')
for op, t, _ in AL:
    c = BLUE if op == 15169 else ORANGE if op == 32934 else GRAY
    a1.plot(datetime.strptime(str(t), '%Y%m%d'), 0.36, 'v', color=c, ms=8 if op in (15169, 32934) else 6)
a1.text(days[2], 0.39, '▼ 경보 (1년 15회)', fontsize=8.5, va='center', color='#444')
a1.set_ylim(0, 0.4); a1.set_ylabel('서버 지문 변화 점수\n(최근 7일 vs 직전 28일, TVD)')
a1.yaxis.grid(True, color='#e6e6e6'); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(0.0, 0.92))
a1.set_title('① 라벨 없이 계산한 운영사별 서버 지문 변화 (과거 데이터만 사용)', loc='left', fontsize=11, fontweight='bold')

a2.plot(xdays, acc7(asn == 15169), color=BLUE, lw=2, label='Google 서버로 가는 흐름')
a2.plot(xdays, acc7(asn == 32934), color=ORANGE, lw=2, label='Meta 서버로 가는 흐름')
a2.plot(xdays, acc7((asn != 15169) & (asn != 32934)), color=GRAY, lw=2, label='그 밖의 흐름')
a2.axvspan(datetime(2024, 6, 1), datetime(2024, 8, 31), color='#f0f0f0', zorder=0)
a2.text(datetime(2024, 7, 15), 72, '학습 기간\n(2024년 6~8월)', fontsize=9, color='#666', ha='center', va='center')
for t, yv, txt, c in [(datetime(2024, 11, 10), 70, 'Meta 일시 변화\n(11/7~13)', ORANGE), (datetime(2025, 1, 22), 74, 'Google 변화\n(2/1~17)  →', BLUE)]:
    a2.text(t, yv, txt, fontsize=9, color=c, ha='center', va='center')
a2.set_ylim(60, 100); a2.set_ylabel('정확도 (%, 7일 이동평균)')
a2.yaxis.grid(True, color='#e6e6e6'); a2.set_axisbelow(True)
a2.legend(frameon=False, fontsize=9, loc='lower left', ncol=3)
a2.set_title('② 2024년 6~8월로 학습한 모델의 정확도 (XS 평가 표본, 서버 운영사별)', loc='left', fontsize=11, fontweight='bold')
a2.xaxis.set_major_locator(mdates.MonthLocator()); a2.xaxis.set_major_formatter(mdates.DateFormatter('%y.%m'))
fig.suptitle('운영사별 지문이 크게 바뀐 시기에 그 운영사 흐름에서만 정확도가 떨어졌다 (지문 변화에는 클라이언트 구성 변화도 섞여 있음) · Google 2/5 경보는 무해한 클라이언트 변화, 해로운 서버 변화(2/17)는 2/19에 잡힘',
             x=0.01, ha='left', fontsize=12)
fig.savefig(H / 'fig9_server_change_timeline.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('ok')

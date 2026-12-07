"""Figures for the drift-study report (English labels for paper reuse). Output: figures/*.png"""
import datetime as dt
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

H = Path(__file__).resolve().parent; F = H / 'figures'; F.mkdir(exist_ok=True)
MONTHS = ['2024-06', '07', '08', '09', '10', '11', '12', '2025-01', '02', '03', '04', '05']
WIDE, DOM = '#4C72B0', '#DD8452'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})


def todate(d):
    d = int(d); return dt.date(d // 10000, d // 100 % 100, d % 100)


# 1. monthly Macro-F1 per training window
dec = json.loads((H / 'decay_xs.json').read_text())
fig, ax = plt.subplots(figsize=(7, 3.4))
wins = [('past', 'Jun-Dec 2024', (0, 6)), ('w9', 'Jun-Aug 2024', (0, 2)), ('w6', 'Sep-Nov 2024', (3, 5)), ('w3', 'Dec 2024-Feb 2025', (6, 8)), ('w0', 'Mar-May 2025', (9, 11))]
cols = plt.cm.viridis(np.linspace(0, .9, len(wins)))
for (wn, lab, span), c in zip(wins, cols):
    r = 'pw815' if wn == 'past' else f'pw815{wn}'
    v = list(dec[r]['by_month'].values())
    ax.plot(range(12), v, '-o', ms=3, color=c, label=f'train {lab}')
    ax.axvspan(span[0] - .3, span[1] + .3, color=c, alpha=.06)
ax.axvline(8.5, color='crimson', ls='--', lw=1); ax.text(8.55, 66, 'Feb 17 2025\nGoogle shift', color='crimson', fontsize=8)
ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS, rotation=45); ax.set_ylabel('Macro-F1 (XS, wide head)')
ax.legend(fontsize=7, ncol=2, loc='lower left'); ax.set_ylim(62, 92)
fig.tight_layout(); fig.savefig(F / 'fig1_monthly_by_window.png', dpi=200); plt.close(fig)

# 2. daily accuracy around the event + Google server bytes
da = json.loads((H / 'daily_all.json').read_text()); es = json.loads((H / 'event_server.json').read_text())
days = [todate(d) for d in da['days']]
sel = [i for i, d in enumerate(da['days']) if 20250101 <= d <= 20250331]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.2), sharex=True)
for r, c, lab in (('pw815', WIDE, 'wide head'), ('pg815', DOM, 'domain-supervised')):
    a1.plot([days[i] for i in sel], [da['models'][r]['acc'][i] for i in sel], color=c, lw=1.2, label=lab)
a1.set_ylabel('daily accuracy (%)'); a1.legend(fontsize=7, loc='lower left')
gd = [(todate(k), v['google']['srv10_median']) for k, v in es['daily'].items() if v['google']]
od = [(todate(k), v['other']['srv10_median']) for k, v in es['daily'].items()]
a2.plot(*zip(*gd), color='crimson', lw=1.2, label='Google services'); a2.plot(*zip(*od), color='gray', lw=1.2, label='other services')
a2.set_ylabel('server bytes in\nfirst 10 packets (median)'); a2.legend(fontsize=7)
for a in (a1, a2):
    a.axvline(dt.date(2025, 2, 17), color='crimson', ls='--', lw=.8); a.axvspan(dt.date(2025, 3, 15), dt.date(2025, 3, 18), color='gray', alpha=.15)
a1.text(dt.date(2025, 3, 15), a1.get_ylim()[0] + 1, ' no Google\n traffic', fontsize=7, color='gray')
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(F / 'fig2_event_daily.png', dpi=200); plt.close(fig)

# 3. decomposition (order A, mean of 3 seeds)
dc = json.loads((H / 'decompose.json').read_text())['runs']
steps = ['prior', 'newdom', 'newfp', 'dmix', 'fmix', 'within']
lab = ['service prior', 'new domains', 'new client stacks', 'domain mix', 'client-stack mix', 'within cell']
fig, ax = plt.subplots(figsize=(6, 2.6))
for j, arm in enumerate(('pw', 'pg')):
    m = np.array([[dc[f'{arm}{s}']['A']['delta'][st]['est'] for st in steps] for s in (815, 816, 817)]).mean(0)
    left = 0
    for i, v in enumerate(m):
        ax.barh(j, v, left=left, color=plt.cm.tab10(i), label=lab[i] if j == 0 else None); left += v
    ax.text(left + .2, j, f'{left:.1f} pp', va='center', fontsize=8)
ax.set_yticks([0, 1]); ax.set_yticklabels(['wide head', 'domain-supervised']); ax.set_xlabel('Macro-F1 lost from source (Jun-Dec 2024) to target (Mar-May 2025)')
ax.legend(fontsize=7, ncol=3, loc='upper center', bbox_to_anchor=(.5, -.35)); fig.tight_layout(); fig.savefig(F / 'fig3_decomposition.png', dpi=200); plt.close(fig)
print('figures done')

# 4. label budget: fine-tune with post-event labels (3 seeds), plus pre-event 10k (seed 815)
ft = json.loads((H / 'result_ft.json').read_text())
fz = ft['frozen']; ks = [0, 300, 1000, 10000]
fig, ax = plt.subplots(figsize=(4.6, 3))
for a, c, lab in (('w', WIDE, 'wide head'), ('g', DOM, 'domain-supervised'), ('r', 'gray', 'random sub-labels')):
    ys = [np.mean([fz[f'p{a}{s}'] for s in (815, 816, 817)])] + [ft['finetune'][f'post_k{k}']['mean'].get(a, np.nan) for k in ks[1:]]
    xs = [i for i, v in enumerate(ys) if not np.isnan(v)]
    ax.plot(xs, [ys[i] for i in xs], 'o' if a == 'r' else '-o', color=c, label=lab, ms=4)  # random: no k=300 run, markers only
ax.scatter([3], [ft['finetune']['pre_k10000']['mean']['w']], marker='x', color=WIDE, zorder=5, label='wide, 10k pre-event labels')
ax.axhline(87.56, color='k', ls=':', lw=.8); ax.text(0, 86.6, 'retrained on Mar-May (w0): 87.6', fontsize=7)
ax.set_xticks(range(4)); ax.set_xticklabels(['0', '300', '1k', '10k']); ax.set_xlabel('post-event labelled flows (Feb 17-28)')
ax.set_ylabel('Macro-F1, Mar-May 2025'); ax.legend(fontsize=7, loc='upper left', bbox_to_anchor=(0, .92), frameon=False); fig.tight_layout(); fig.savefig(F / 'fig4_label_budget.png', dpi=200); plt.close(fig)
print('fig4 done')

"""Harm judgment v2 (rule fixed in e5_판정v2_설계.md before running).
Step 1 (labels): per operator, D(day) = weighted accuracy on the operator's XS flows minus on all other flows, per model.
  S(s) = mean D over [s, s+14) - mean D over [s-14, s) (row-weighted). Eligible models: training end + 21 <= s - 14.
  Candidate = local minimum (+-10 days) of the median S over eligible models, <= -3pp.
  Harmful step = candidate where a majority of eligible models have S <= -3 and day-bootstrap (200) CI upper < 0.
  Windows with < 150 operator rows are not judged.
Step 2: alarm t 'caught' if a harmful step lies in [t-14, t+3]; 'early' if only in [t+4, t+21]; else 'harmless';
  'unjudged' if no eligible model / rows around t.
Usage: python e5_harm_v2.py
"""
import json, sys
from datetime import date, timedelta
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/2026-11-28_past_future/drift'))
from common import XS, load, pred, weights  # noqa: E402

NAMES = {15169: 'Google', 32934: 'Meta', 13335: 'Cloudflare', 20940: 'Akamai', 396982: 'Google Cloud', 54113: 'Fastly', 8075: 'Microsoft'}
BYNAME = {v: k for k, v in NAMES.items()}
MODELS = [('pw815w9', 'w9', 20240831), ('pg815w9', 'w9', 20240831), ('pw815w6', 'w6', 20241130), ('pg815w6', 'w6', 20241130),
          ('pw815', 'past', 20241231), ('pg815', 'past', 20241231), ('pw815w3', 'w3', 20250228), ('pg815w3', 'w3', 20250228)]
y, d = (np.asarray(a) for a in load('y', 'day', base=XS)); w = weights(XS); asn = np.load(ROOT / 'tmp/server_fp/xs_asn.npy')
days = np.unique(d); di = np.searchsorted(days, d); ND = len(days)
def dt(t): return date(t // 10000, t // 100 % 100, t % 100)
def shift(t, k): return int((dt(t) + timedelta(days=k)).strftime('%Y%m%d'))
ordinal = np.array([dt(int(x)).toordinal() for x in days])

OK = {r: (pred(r, win, 'xs') == y) for r, win, _ in MODELS}
# per model, per operator: daily weighted correct and weight for operator and rest; row counts for operator
TAB = {}
for op in NAMES:
    m = asn == op
    n_op = np.bincount(di[m], minlength=ND)
    TAB[op] = {'n': n_op, 'wo': np.bincount(di[m], w[m], ND), 'wr': np.bincount(di[~m], w[~m], ND), 'models': {}}
    for r, _, _ in MODELS:
        ok = OK[r]
        TAB[op]['models'][r] = (np.bincount(di[m], w[m] * ok[m], ND), np.bincount(di[~m], w[~m] * ok[~m], ND))


def win(s_ord, a, b):
    return np.flatnonzero((ordinal >= s_ord + a) & (ordinal < s_ord + b))


def step(op, r, s_ord, rng=None):
    T = TAB[op]; co, cr = T['models'][r]
    bi, ai = win(s_ord, -14, 0), win(s_ord, 0, 14)
    if len(bi) == 0 or len(ai) == 0 or T['n'][bi].sum() < 150 or T['n'][ai].sum() < 150: return np.nan
    if rng is not None: bi, ai = rng.choice(bi, len(bi)), rng.choice(ai, len(ai))
    def dd(ix): return 100 * (co[ix].sum() / T['wo'][ix].sum() - cr[ix].sum() / T['wr'][ix].sum())
    return dd(ai) - dd(bi)


def eligible(s):
    return [r for r, _, end in MODELS if shift(end, 21) <= shift(s, -14)]


rng = np.random.default_rng(0)
steps = {}
for op in NAMES:
    med = np.full(ND, np.nan); per = {}
    for j, s in enumerate(days):
        el = eligible(int(s))
        if not el: continue
        v = np.array([step(op, r, ordinal[j]) for r in el])
        if np.isfinite(v).sum() >= 1: med[j] = np.nanmedian(v); per[j] = dict(zip(el, v))
    found = []
    for j in np.flatnonzero(np.isfinite(med) & (med <= -3)):
        nb = np.flatnonzero(np.abs(ordinal - ordinal[j]) <= 10)
        if med[j] > np.nanmin(med[nb]): continue
        res = []
        for r, v in per[j].items():
            if not np.isfinite(v): continue
            hi = float(np.nanpercentile([step(op, r, ordinal[j], rng) for _ in range(200)], 97.5))
            res.append((r, round(float(v), 2), round(hi, 2)))
        good = sum(v <= -3 and hi < 0 for _, v, hi in res)
        found.append(dict(day=int(days[j]), median=round(float(med[j]), 2), harmful=good > len(res) / 2, models=res))
    steps[NAMES[op]] = found
    print(NAMES[op], [(f['day'], f['median'], 'H' if f['harmful'] else '-') for f in found])


def judge(opname, t):
    hs = [f['day'] for f in steps[opname] if f['harmful']]
    to = dt(t).toordinal()
    if not eligible(shift(t, 14)): return 'unjudged', None
    near = [s for s in hs if -14 <= dt(s).toordinal() - to <= 3]
    if near: return 'caught', near
    later = [s for s in hs if 4 <= dt(s).toordinal() - to <= 21]
    if later: return 'early', later
    j = np.searchsorted(days, t)
    if TAB[BYNAME[opname]]['n'][max(0, j - 14):j + 14].sum() < 300: return 'unjudged', None
    return 'harmless', None


e5 = json.load(open(H / 'e5_group_alarm.json')); e4 = json.load(open(H / 'e4_pre_registered.json'))['operators']
old = json.load(open(H / 'online_alarm.json'))['0.15']
SETS = {
    '2025 G (p99)': [(a['op'], a['day']) for a in e5['rules']['G']['alarms']],
    '2025 C (p99)': [(a['op'], a['day']) for a in e5['rules']['C']['alarms']],
    '2025 E4 (p99)': [(n, t) for n, v in e4.items() for t, _ in v['alarms_per_op_threshold']],
    'year 3ch (0.15)': [(NAMES[o], t) for o, t, _ in old],
    'year G (0.15)': [tuple(x) for x in e5['full_year_0.15']['G']],
    'year C (0.15)': [tuple(x) for x in e5['full_year_0.15']['C']],
}
out = {'steps': steps, 'sets': {}}
for name, al in SETS.items():
    rows = [dict(op=o, day=int(t), verdict=(v := judge(o, int(t)))[0], steps=v[1]) for o, t in sorted(al, key=lambda x: (x[1], x[0]))]
    cnt = {k: sum(r['verdict'] == k for r in rows) for k in ['caught', 'early', 'harmless', 'unjudged']}
    judged = cnt['caught'] + cnt['early'] + cnt['harmless']
    lo, hi = (20250101, 99999999) if name.startswith('2025') else (0, 99999999)
    recall = []
    for opn, fs in steps.items():
        for f in fs:
            if not f['harmful'] or not (lo <= f['day'] <= hi): continue
            s = dt(f['day']).toordinal()
            hit = [t for o, t in al if o == opn and -3 <= dt(int(t)).toordinal() - s <= 14]
            recall.append(dict(op=opn, step=f['day'], alarm=[int(x) for x in hit]))
    out['sets'][name] = dict(counts=cnt, precision=round(cnt['caught'] / judged, 2) if judged else None, alarms=rows, recall=recall)
    print(f'== {name}: {cnt} precision={out["sets"][name]["precision"]}')
    for r in rows: print('   ', r['op'], r['day'], r['verdict'], r['steps'] or '')
    print('    recall:', [(x['op'], x['step'], x['alarm']) for x in recall])
json.dump(out, open(H / 'e5_harm_v2.json', 'w'), indent=1)

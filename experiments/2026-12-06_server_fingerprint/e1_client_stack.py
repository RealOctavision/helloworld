"""E1: is the Feb-2025 accuracy drop on Google-server flows a client-mix change or a change inside fixed client stacks?
Population: XS rows whose server ASN is 15169 (Google). Source = 2025-01-01..01-31, target = 2025-02-18..03-10.
Client stack = (ALPS ext 17513/17613 present, ECH GREASE ext 65037 present, client first datagram size bucket, QUIC version).
Symmetric (two-fold averaged) Oaxaca split of the weighted-accuracy change:
  composition = sum_s (pB - pA) * (aA + aB) / 2     (stack shares changed)
  within      = sum_s (aB - aA) * (pA + pB) / 2     (accuracy changed inside the same stack)
A stack seen in only one period takes the other period's accuracy as its missing value (its mass goes to composition);
its share is reported as 'unmatched'.
D1 cells = stack (pre-stated criterion: composition >= 50% of the drop -> client mix is the main cause; within >= 50% ->
server response / traffic behind a fixed client is the main cause). D2 cells = stack x service (supplementary).
CI: day bootstrap (300) within each period. Population weights per day x service (common.weights).
Usage: python e1_client_stack.py
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; H = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'experiments/2026-11-28_past_future/drift'))
from common import XS, load, pred, weights  # noqa: E402

RUNS = [(r, 'past') for r in ['pw815', 'pw816', 'pw817', 'pg815', 'pg816', 'pg817']] + \
       [(r, 'w9') for r in ['pw815w9', 'pw816w9', 'pw817w9', 'pg815w9', 'pg816w9', 'pg817w9']] + [(r, 'w6') for r in ['pw815w6', 'pg815w6']]
SIZES = [1200, 1250, 1252, 1230, 1232, 1350, 1357]
y, day, qver, et = (np.asarray(a) for a in load('y', 'day', 'qver', 'ext_type', base=XS))
asn = np.load(ROOT / 'tmp/server_fp/xs_asn.npy'); w = weights(XS)
A = (asn == 15169) & (day >= 20250101) & (day <= 20250131); B = (asn == 15169) & (day >= 20250218) & (day <= 20250310)
idx = np.flatnonzero(A | B)
X = np.asarray(load('X', base=XS)[0][idx])
cf = np.where(X[:, 1, 0] == 1, X[:, 2, 0], 0); size_b = np.array([SIZES.index(v) if v in SIZES else len(SIZES) for v in cf])
alps = np.isin(et[idx], [17513, 17613]).any(1); ech = (et[idx] == 65037).any(1)
qb = np.select([qver[idx] == 1, qver[idx] == 0xff00001d], [0, 1], 2)
stack = np.unique(np.c_[alps, ech, size_b, qb], axis=0, return_inverse=True)[1].ravel()
stack_desc = {int(s): dict(alps=bool(alps[stack == s][0]), ech=bool(ech[stack == s][0]),
                           first=(SIZES + ['other'])[size_b[stack == s][0]], qver=['v1', 'd29', 'other'][qb[stack == s][0]]) for s in np.unique(stack)}
yy, dd, ww, isA = y[idx], day[idx], w[idx], A[idx]
cell2 = np.unique(np.c_[stack, yy], axis=0, return_inverse=True)[1].ravel()


def oaxaca(cell, ok, wA, wB):
    n = cell.max() + 1
    mA, mB = np.bincount(cell, wA, n), np.bincount(cell, wB, n)
    aA = np.divide(np.bincount(cell, wA * ok, n), mA, out=np.full(n, np.nan), where=mA > 0)
    aB = np.divide(np.bincount(cell, wB * ok, n), mB, out=np.full(n, np.nan), where=mB > 0)
    aA, aB = np.where(np.isnan(aA), aB, aA), np.where(np.isnan(aB), aA, aB)
    pA, pB = mA / mA.sum(), mB / mB.sum()
    comp = np.nansum((pB - pA) * (aA + aB) / 2); within = np.nansum((aB - aA) * (pA + pB) / 2)
    return 100 * (pA @ np.nan_to_num(aA)), 100 * (pB @ np.nan_to_num(aB)), 100 * comp, 100 * within, float(pB[mA == 0].sum()), float(pA[mB == 0].sum())


rng = np.random.default_rng(0)
dA, dB = np.unique(dd[isA]), np.unique(dd[~isA])
day_rows = {d: np.flatnonzero(dd == d) for d in np.r_[dA, dB]}
boot = []
for _ in range(300):  # resampled day multiplicities -> row weight multipliers
    mult = np.zeros(len(dd))
    for d in np.r_[rng.choice(dA, len(dA)), rng.choice(dB, len(dB))]: mult[day_rows[d]] += 1
    boot.append(mult)

out = {'n_rows': {'source': int(isA.sum()), 'target': int((~isA).sum())}, 'stacks': {}, 'runs': {}}
for s, desc in stack_desc.items():
    m = stack == s; pa, pb = ww[m & isA].sum() / ww[isA].sum(), ww[m & ~isA].sum() / ww[~isA].sum()
    if max(pa, pb) >= 0.01: out['stacks'][str(s)] = dict(desc, share_src=round(float(pa), 4), share_tgt=round(float(pb), 4))
for run, win in RUNS:
    ok = (pred(run, win, 'xs')[idx] == yy).astype('f8')
    res = {}
    for name, cell in [('D1_stack', stack), ('D2_stack_x_service', cell2)]:
        accA, accB, comp, within, unm_t, unm_s = oaxaca(cell, ok, ww * isA, ww * ~isA)
        bs = np.array([oaxaca(cell, ok, ww * isA * m, ww * ~isA * m)[2:4] for m in boot])
        drop = accB - accA
        res[name] = dict(acc_src=round(accA, 2), acc_tgt=round(accB, 2), change=round(drop, 2), composition=round(comp, 2), within=round(within, 2),
                         composition_share=round(comp / drop, 3) if drop else None,
                         composition_ci=[round(v, 2) for v in np.percentile(bs[:, 0], [2.5, 97.5])],
                         within_ci=[round(v, 2) for v in np.percentile(bs[:, 1], [2.5, 97.5])],
                         unmatched_tgt_mass=round(unm_t, 4), unmatched_src_mass=round(unm_s, 4))
    # accuracy per major stack (source vs target)
    res['acc_by_stack'] = {s: [round(100 * float(np.average(ok[(stack == int(s)) & side], weights=ww[(stack == int(s)) & side])), 1)
                               if ((stack == int(s)) & side).sum() >= 30 else None for side in (isA, ~isA)] for s in out['stacks']}
    out['runs'][run] = res
    d1 = res['D1_stack']; d2 = res['D2_stack_x_service']
    print(f"{run:9s} {d1['acc_src']:.1f}->{d1['acc_tgt']:.1f} ({d1['change']:+.1f})  D1 comp {d1['composition']:+.1f} {d1['composition_ci']} within {d1['within']:+.1f} {d1['within_ci']}"
          f"  | D2 comp {d2['composition']:+.1f} within {d2['within']:+.1f}")
print('stacks >=1%:'); [print(' ', s, v) for s, v in out['stacks'].items()]
json.dump(out, open(H / 'e1_client_stack.json', 'w'), indent=1)

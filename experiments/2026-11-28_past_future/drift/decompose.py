"""RQ2: decompose a past-only model's Macro-F1 drop from source (XS Jun-Dec 2024) to target (XS Mar-May 2025) into
  prior   : service prior shift                   (target reweighted to the source service prior)
  newdom  : flows whose normalized SNI never occurs for that service in the source
  newfp   : flows whose TLS-extension set (client fingerprint) never occurs in the source
  dmix    : shift of the domain mix within a service; fmix: shift of the fingerprint mix within (service, domain)
            (both over cells seen in both periods; dmix+fmix = joint cell-mix shift)
  within  : residual = change inside fixed (service, domain, fingerprint) cells (same SNI, same client stack)
XS rows are never training rows of any saved model. Population weights per day x service (common.weights).
Two step orders (A: prior,newdom,newfp,dmix,fmix; B: newdom,newfp,fmix,dmix,prior). CIs: day-block bootstrap (1000) with cell
ratios held fixed. Output: decompose.json.   python decompose.py [runs...]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import C, H, XS, cm, fingerprint, load, macro_f1, norm_sni, pred, weights  # noqa: E402

import os
RUNS = sys.argv[1:] or ['pw815', 'pg815', 'pw816', 'pg816', 'pw817', 'pg817']
WIN = os.environ.get('WIN', 'past')  # saved-run window (common.CODE)
SRC = [int(v) for v in os.environ.get('SRC', '202406-202412').split('-')]; TGT = [int(v) for v in os.environ.get('TGT', '202503-202505').split('-')]
OUTF = os.environ.get('OUT', 'decompose.json')
y, month, day, sni, et = (np.asarray(a) for a in load('y', 'month', 'day', 'sni', 'ext_type', base=XS))
w = weights(XS)
src = (month >= SRC[0]) & (month <= SRC[1]); tgt = (month >= TGT[0]) & (month <= TGT[1])
dom = np.unique(np.array([norm_sni(s) for s in sni]), return_inverse=True)[1].astype('i8')
fp = np.unique(fingerprint(et), return_inverse=True)[1].astype('i8')
if os.environ.get('FPSIZE') == '1':  # 2026-12-07: fold the client first-datagram size into the client fingerprint
    _X = load('X', base=XS)[0]; _cf = np.concatenate([np.where(_X[i:i + 200000, 1, 0] == 1, _X[i:i + 200000, 2, 0], 0) for i in range(0, len(y), 200000)])
    fp = np.unique(np.c_[fp, _cf], axis=0, return_inverse=True)[1].ravel().astype('i8')
ND, NF = dom.max() + 1, fp.max() + 1
MINSEEN = int(os.environ.get('MINSEEN', '3'))  # sampled source rows needed for a domain / fingerprint / cell to count as seen


def seen(key, n):
    cnt = np.bincount(key[src], minlength=n)
    return cnt[key] >= MINSEEN


dkey = y * ND + dom
seen_dom = np.zeros(len(y), bool)
u, inv = np.unique(dkey, return_inverse=True); sc = np.bincount(inv[src], minlength=len(u)); seen_dom = sc[inv] >= MINSEEN
seen_fp = seen(fp, NF)
cell = np.unique(np.c_[y, dom, fp], axis=0, return_inverse=True)[1].ravel()
NC = cell.max() + 1


def class_rescale(wt, mask, ref):
    """Scale weights inside `mask` so that each service total equals ref[c]."""
    tot = np.bincount(y[mask], weights=wt[mask], minlength=C)
    f = np.divide(ref, tot, out=np.zeros(C), where=tot > 0)
    out = np.zeros_like(wt); out[mask] = wt[mask] * f[y[mask]]; return out


ps = np.bincount(y[src], weights=w[src], minlength=C); ps = ps / ps.sum()
pt = np.bincount(y[tgt], weights=w[tgt], minlength=C); T = pt.sum(); pt = pt / T
# cell mix within service over cells seen in both periods (and with seen domain + fingerprint)
both = seen_dom & seen_fp
cs = np.bincount(cell[src & both], weights=w[src & both], minlength=NC)
ct = np.bincount(cell[tgt & both], weights=w[tgt & both], minlength=NC)
ok = (cs > 0) & (ct > 0) & (np.bincount(cell[src], minlength=NC) >= MINSEEN)
ys = np.bincount(cell, weights=None, minlength=NC)  # placeholder to keep shapes
cy = np.zeros(NC, 'i8'); cy[cell] = y
cs_c = np.bincount(cy[ok], weights=cs[ok], minlength=C); ct_c = np.bincount(cy[ok], weights=ct[ok], minlength=C)
ratio = np.zeros(NC); ratio[ok] = (cs[ok] / cs_c[cy[ok]]) / (ct[ok] / ct_c[cy[ok]])
inok = ok[cell]
# split the joint mix into domain mix within service (dmix) and fingerprint mix within (service, domain) (fmix)
dk = np.unique(np.c_[y, dom], axis=0, return_inverse=True)[1].ravel(); NDK = dk.max() + 1
cd = np.zeros(NC, 'i8'); cd[cell] = dk
ds = np.bincount(cd[ok], weights=cs[ok], minlength=NDK); dt = np.bincount(cd[ok], weights=ct[ok], minlength=NDK)
dky = np.zeros(NDK, 'i8'); dky[dk] = y
rd = np.divide(ds / np.maximum(cs_c[dky], 1e-12), dt / np.maximum(ct_c[dky], 1e-12), out=np.zeros(NDK), where=dt > 0)
ratio_d = np.zeros(NC); ratio_d[ok] = rd[cd[ok]]
ratio_f = np.divide(ratio, ratio_d, out=np.zeros(NC), where=ratio_d > 0)


def stages(order):
    """Target weights after each cumulative step; last = source rows matched to the same service prior and cell set."""
    wt = np.where(tgt, w, 0.); mask = tgt.copy(); out = [('target', wt.copy())]
    ref = lambda: (ps if 'prior' in done else pt) * T  # noqa: E731
    done = []
    for st in order:
        done.append(st)
        if st == 'prior':
            wt = class_rescale(wt, mask, ref())
        elif st == 'newdom':
            mask &= seen_dom; wt = class_rescale(wt, mask, ref())
        elif st == 'newfp':
            mask &= seen_fp; wt = class_rescale(wt, mask, ref())
        elif st in ('dmix', 'fmix'):
            mask &= inok; wt = np.where(mask, wt * (ratio_d if st == 'dmix' else ratio_f)[cell], 0.); wt = class_rescale(wt, mask, ref())
        out.append((st, wt.copy()))
    smask = src & inok
    out.append(('within', class_rescale(np.where(smask, w, 0.), smask, ps * T)))
    return out


ORDERS = {'A': ['prior', 'newdom', 'newfp', 'dmix', 'fmix'], 'B': ['newdom', 'newfp', 'fmix', 'dmix', 'prior']}
days = np.unique(day); di = np.searchsorted(days, day)
rng = np.random.default_rng(0); B = 1000
sd, td = np.unique(di[src]), np.unique(di[tgt])
boot = [(rng.choice(sd, len(sd)), rng.choice(td, len(td))) for _ in range(B)]
res = dict(window=WIN, source=SRC, target=TGT, min_seen=MINSEEN, target_share=dict(new_domain=float(np.average(~seen_dom[tgt], weights=w[tgt])),
           new_fingerprint=float(np.average(~seen_fp[tgt], weights=w[tgt])), outside_matched_cells=float(np.average(~inok[tgt], weights=w[tgt]))), runs={})
classes = (ps > 0) & (pt > 0)
for run in RUNS:
    p = pred(run, WIN, 'xs')
    rr = {}
    for name, order in ORDERS.items():
        st = stages(order)
        per_day = np.stack([np.stack([cm(y[di == d], p[di == d], wt[di == d]) for d in range(len(days))]) for _, wt in st])  # S x D x C x C
        f = [macro_f1(per_day[i].sum(0), classes) for i in range(len(st))]
        bf = np.empty((B, len(st)))
        for b, (bs, bt) in enumerate(boot):
            for i, (nm, _) in enumerate(st):
                bf[b, i] = macro_f1(per_day[i][bs if nm == 'within' else bt].sum(0), classes)
        steps = [st[i + 1][0] for i in range(len(st) - 1)]
        rr[name] = dict(f1=dict(zip([s[0] for s in st], f)),
                        delta={s: dict(est=f[i + 1] - f[i], ci=np.percentile(bf[:, i + 1] - bf[:, i], [2.5, 97.5]).tolist()) for i, s in enumerate(steps)},
                        total=dict(est=f[-1] - f[0], ci=np.percentile(bf[:, -1] - bf[:, 0], [2.5, 97.5]).tolist()))
    res['runs'][run] = rr
    print(run, {k: {s: round(v['est'], 2) for s, v in rr[k]['delta'].items()} for k in rr}, 'target', round(rr['A']['f1']['target'], 2), 'source', round(rr['A']['f1']['within'], 2), flush=True)
    (H / OUTF).write_text(json.dumps(res, indent=1) + '\n')

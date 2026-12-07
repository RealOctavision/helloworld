"""RQ2 on the second dataset (CESNET-TLS-Year22, CNN stage 1, tls/runs): source = held-out Jan-Jun 2022 days (in_period),
target = Sep-Dec 2022 (test). Both splits are class-capped per day, so there is no natural prior; steps: prior (target
service counts -> source), newdom (normalized SNI unseen for that service in source), dmix (domain mix within service over
domains seen in both), within (residual). No client fingerprint is available. Output: decompose_tls.json"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import norm_sni  # noqa: E402

H = Path(__file__).resolve().parent; R = H.parent / 'tls/runs'; T = Path('<project>/tmp/second_dataset/tls_split')
s, t = np.load(T / 'in_period.npz', allow_pickle=True), np.load(T / 'test.npz', allow_pickle=True)
y = np.r_[s['y'], t['y']].astype('i8'); C = int(y.max()) + 1
src = np.r_[np.ones(len(s['y']), bool), np.zeros(len(t['y']), bool)]; tgt = ~src
dom = np.unique(np.array([norm_sni(v) for v in np.r_[s['sni'], t['sni']]]), return_inverse=True)[1]
key = y * (dom.max() + 1) + dom
u, inv = np.unique(key, return_inverse=True)
ns, nt = np.bincount(inv[src], minlength=len(u)), np.bincount(inv[tgt], minlength=len(u))
seen = ns[inv] >= 3
ok = (ns > 0) & (nt > 0) & (ns >= 3)
cs_c = np.bincount(y[src & ok[inv]], minlength=C).astype('f8'); ct_c = np.bincount(y[tgt & ok[inv]], minlength=C).astype('f8')
uy = np.zeros(len(u), 'i8'); uy[inv] = y
ratio = np.zeros(len(u)); ratio[ok] = (ns[ok] / cs_c[uy[ok]]) / (nt[ok] / ct_c[uy[ok]])
ps = np.bincount(y[src], minlength=C).astype('f8')


def rescale(w, mask, ref):
    tot = np.bincount(y[mask], weights=w[mask], minlength=C); f = np.divide(ref, tot, out=np.zeros(C), where=tot > 0)
    o = np.zeros_like(w); o[mask] = w[mask] * f[y[mask]]; return o


def f1(p, w):
    cm = np.bincount(y * C + p, weights=w, minlength=C * C).reshape(C, C); tp = np.diag(cm); den = cm.sum(0) + cm.sum(1)
    return 100 * np.divide(2 * tp, den, out=np.zeros(C), where=den > 0)[(cm.sum(1) > 0)].mean()


classes_ok = (np.bincount(y[src], minlength=C) > 0) & (np.bincount(y[tgt], minlength=C) > 0)
out = {}
for arm in ('wide', 'domain', 'random'):
    rr = []
    for seed in (811, 812, 813):
        p = np.r_[np.load(R / f'{arm}_{seed}/in_period_pred.npy'), np.load(R / f'{arm}_{seed}/test_pred.npy')].astype('i8')
        w = tgt.astype('f8'); mask = tgt.copy(); f = [f1(p, w)]
        w = rescale(w, mask, ps); f.append(f1(p, w))
        mask &= seen; w = rescale(w, mask, ps); f.append(f1(p, w))
        mask &= ok[inv]; w = np.where(mask, w * ratio[inv], 0.); w = rescale(w, mask, ps); f.append(f1(p, w))
        sm = src & ok[inv]; f.append(f1(p, rescale(src.astype('f8'), sm, ps)))
        rr.append(f)
    m = np.mean(rr, 0)
    out[arm] = dict(f1=dict(zip(['target', 'prior', 'newdom', 'dmix', 'within'], m.tolist())),
                    delta=dict(zip(['prior', 'newdom', 'dmix', 'within'], np.diff(m).tolist())), per_seed=rr)
    print(arm, 'target %.2f source %.2f' % (m[0], m[-1]), {k: round(v, 2) for k, v in out[arm]['delta'].items()})
out['target_new_domain_share'] = float((~seen[tgt]).mean())
(H / 'decompose_tls.json').write_text(json.dumps(out, indent=1) + '\n'); print('new-domain share', out['target_new_domain_share'])

"""Byte-share (traffic) error of the representative model (3 domain CNNs + reranker v2, rv2_ensg3, test Macro-F1 92.25)
on the main test (2,371,448 flows), with the same definitions as the 11/18 report:
  byte-share error = 1/2 * sum_c |predicted byte share - true byte share|  (%p, 53 services)
  monthly review   = per month, take the k largest flows (ties in the byte_audit.py shuffle order, seed 87001+month)
                     and replace their predicted name with the true one.
The 89.81 model ('always') and the early model ('initial') are recomputed first and must match the saved numbers
(6.16 / 3.56 pooled, 3.93 -> 1.06 monthly mean with 100 reviews).
usage: uv run -q --with numpy python compute.py -> result.json"""
import json
from pathlib import Path
import numpy as np

E = Path(__file__).resolve().parent.parent; C = 53
F = E / '2026-11-18_report_followup/remote'
y = np.load(F / 'fresh/y.npy').astype('i8'); byte = np.load(F / 'fresh/bytes.npy').astype('f8'); month = np.load(F / 'fresh/month.npy')
assert np.array_equal(y, np.load(E / '2026-11-18_final_headtohead/test/y.npy'))
assert np.array_equal(np.load(F / 'fresh/id.npy'), np.load(E / '2026-11-18_final_headtohead/test/id.npy'))
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
MODELS = {'initial (87.00)': F / 'fresh_results/initial.npy',
          'full-flow 89.81': F / 'fresh_results/always.npy',
          'wide head 90.50': E / '2026-11-21_widehead_final/results/all53/test_pred.npy',
          'final 92.25 (3 domain CNN + reranker)': E / '2026-11-22_reranker_v2/runs/rv2_ensg3/test_pred.npy',
          '7-model 92.34': E / '2026-11-22_reranker_v2/runs/rv2_ensg4w3/test_pred.npy'}
BUDGETS = [10, 100, 500, 2000]
TOP3 = ['youtube', 'instagram', 'facebook-media']


def share(lbl, w): return np.bincount(lbl, weights=w, minlength=C) / w.sum()
def err(a, b): return 50 * np.abs(a - b).sum()


def macro_f1(p):
    cm = np.bincount(y * C + p, minlength=C * C).reshape(C, C); tp = np.diag(cm)
    return 100 * np.mean(2 * tp / np.maximum(cm.sum(0) + cm.sum(1), 1))


truth = share(y, byte)
order = {}
for m in np.unique(month):
    idx = np.random.default_rng(87001 + int(m)).permutation(np.flatnonzero(month == m))
    order[int(m)] = idx[np.argsort(-np.maximum(1, byte[idx]), kind='stable')]
out = {}
for tag, path in MODELS.items():
    p = np.load(path).astype('i8'); assert p.shape == y.shape
    r = dict(macro_f1=macro_f1(p), accuracy=100 * (p == y).mean(),
             byte_weighted_accuracy=100 * byte[p == y].sum() / byte.sum(),
             byte_share_error=err(share(p, byte), truth), flow_share_error=err(np.bincount(p, minlength=C) / len(p), np.bincount(y, minlength=C) / len(y)),
             top3={k: [100 * truth[names.index(k)], 100 * share(p, byte)[names.index(k)]] for k in TOP3})
    months = {}
    for m, ix in order.items():
        t, w = share(y[ix], byte[ix]), byte[ix]
        row = {'0': err(share(p[ix], w), t)}
        for k in BUDGETS:
            q = p[ix].copy(); q[:k] = y[ix][:k]; row[str(k)] = err(share(q, w), t)
        row['wrong_in_top100'] = int((p[ix][:100] != y[ix][:100]).sum())
        months[m] = row
    r['monthly'] = months
    r['monthly_mean'] = {k: float(np.mean([v[k] for v in months.values()])) for k in ['0'] + [str(b) for b in BUDGETS]}
    out[tag] = r
a = out['full-flow 89.81']; b = out['initial (87.00)']
assert abs(a['byte_share_error'] - 3.56) < .005 and abs(b['byte_share_error'] - 6.16) < .005, (a['byte_share_error'], b['byte_share_error'])
assert abs(a['monthly_mean']['0'] - 3.929) < .001 and abs(a['monthly_mean']['100'] - 1.061) < .001, a['monthly_mean']
assert abs(a['macro_f1'] - 89.81) < .005 and abs(out['final 92.25 (3 domain CNN + reranker)']['macro_f1'] - 92.25) < .005
print(f"{'model':40s} {'MacroF1':>7s} {'acc':>6s} {'byteAcc':>7s} {'byteErr':>7s} {'flowErr':>7s} | monthly mean: none / top10 / 100 / 500 / 2000")
for tag, r in out.items():
    mm = r['monthly_mean']
    print(f"{tag:40s} {r['macro_f1']:7.2f} {r['accuracy']:6.2f} {r['byte_weighted_accuracy']:7.2f} {r['byte_share_error']:7.2f} {r['flow_share_error']:7.2f} | "
          + ' / '.join(f"{mm[k]:.2f}" for k in ['0', '10', '100', '500', '2000']))
print('\nmonthly error (no review -> top 100), wrong flows among top 100')
print('month   ' + '  '.join(f'{t[:14]:>20s}' for t in out))
for m in order:
    print(m, '  '.join(f"{out[t]['monthly'][m]['0']:6.2f} -> {out[t]['monthly'][m]['100']:5.2f} ({out[t]['monthly'][m]['wrong_in_top100']:2d})" for t in out))
print('\ntop-3 byte share (true, predicted)')
for t, r in out.items(): print(f'{t:40s}', {k: [round(v, 2) for v in vs] for k, vs in r['top3'].items()})
(Path(__file__).parent / 'result.json').write_text(json.dumps(out, indent=1) + '\n')

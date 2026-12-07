"""How much Macro-F1 would each kind of error be worth if it were fixed perfectly (oracle)?
Uses the current best predictions (3-seed ensemble + reranker, test 91.56)."""
import json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parent.parent; C = 53
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
p = np.load(E / '2026-11-22_widehead_macro95/seeds/ens3/test_pred.npy').astype('i8')
def prov(n):
    if n.startswith('google') or n in ('youtube', 'firebase-crashlytics', 'chrome-remotedesktop'): return 'google'
    if n.startswith('facebook') or n in ('instagram', 'whatsapp'): return 'meta'
    if n.startswith('microsoft'): return 'microsoft'
    return 'other'
P = np.array([prov(n) for n in names]); ix = {n: i for i, n in enumerate(names)}
BG = np.array([ix[n] for n in ('default-background', 'google-background', 'facebook-background')])
def f1s(pp):
    cm = np.bincount(y * C + pp, minlength=C * C).reshape(C, C)
    return 100 * 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
base = f1s(p); B = base.mean(); err = y != p
print(f'current {B:.2f}  errors {err.sum()} / {len(y)}')
isbg = lambda a: np.isin(a, BG)
cats = {
 'Google service <-> google-background':       err & (((P[y]=='google') & isbg(p) & (p==ix['google-background'])) | ((y==ix['google-background']) & (P[p]=='google'))) & ~(isbg(y) & isbg(p)),
 'Google service <-> Google service (no bg)':  err & (P[y]=='google') & (P[p]=='google') & ~isbg(y) & ~isbg(p),
 'other service <-> default-background':       err & (((y==ix['default-background']) & ~isbg(p)) | ((p==ix['default-background']) & ~isbg(y))) & ~((P[y]=='google') | (P[p]=='google')) & ~((y==ix['google-ads'])|(p==ix['google-ads'])),
 'google-ads <-> default-background (Firebase twin)': err & (((y==ix['google-ads']) & (p==ix['default-background'])) | ((y==ix['default-background']) & (p==ix['google-ads']))),
 'Meta service <-> Meta (incl. fb-background)': err & (P[y]=='meta') & (P[p]=='meta'),
 'background <-> background':                  err & isbg(y) & isbg(p),
}
used = np.zeros_like(err)
for k, m in cats.items():
    m = m & ~used; used |= m; q = p.copy(); q[m] = y[m]
    print(f'{k:52s} rows {m.sum():6d} ({100*m.sum()/err.sum():4.1f}% of errors)  -> {f1s(q).mean():.2f} (+{f1s(q).mean()-B:.2f})')
m = err & ~used; q = p.copy(); q[m] = y[m]
print(f'{"everything else":52s} rows {m.sum():6d} ({100*m.sum()/err.sum():4.1f}% of errors)  -> {f1s(q).mean():.2f} (+{f1s(q).mean()-B:.2f})')
# hierarchy upper bound: fix every error that stays inside the same provider
m = err & (P[y]==P[p]) & ~((P[y]=='other') & (y!=p)); q=p.copy(); q[m]=y[m]
print(f'\nfix every same-provider error (Google/Meta/MS)       -> {f1s(q).mean():.2f} (+{f1s(q).mean()-B:.2f})')
# fixing only the worst-k services' rows (both their misses and false alarms)
order = np.argsort(base)
for k in (5, 10, 15):
    w = order[:k]; m = err & (np.isin(y, w) | np.isin(p, w)); q = p.copy(); q[m] = y[m]
    print(f'fix all errors touching the worst {k:2d} services       -> {f1s(q).mean():.2f} (+{f1s(q).mean()-B:.2f})  [{", ".join(names[i] for i in w[:k])}]')
# what a realistic partial fix gives: recover 30% of each category's errors
print('\nif each worst service gained +X F1 points:')
for x in (3, 5, 10): print(f'  worst 10 each +{x:2d} (capped at 100) -> {(np.minimum(base + x*np.isin(np.arange(C), order[:10]), 100)).mean():.2f}')

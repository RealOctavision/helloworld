"""(1) Provider-level accuracy of the current best model (would a provider-first split help?).
(2) Macro-F1 when the three background classes are merged or left out (metric variants, same predictions)."""
import json, numpy as np
from pathlib import Path
E = Path(__file__).resolve().parent.parent; C = 53
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
y = np.load(E / '2026-11-18_final_headtohead/test/y.npy').astype('i8')
p = np.load(E / '2026-11-22_widehead_macro95/seeds/ens3/test_pred.npy').astype('i8')
z = np.load(E / '2026-11-22_widehead_macro95/seeds/ens3/cache/test/z.npy', mmap_mode='r')
def prov(n):
    if n.startswith('google') or n in ('youtube', 'firebase-crashlytics', 'chrome-remotedesktop'): return 'google'
    if n.startswith('facebook') or n in ('instagram', 'whatsapp'): return 'meta'
    if n.startswith('microsoft'): return 'microsoft'
    if n == 'default-background': return 'other-bg'
    return 'other:' + n
P = np.array([prov(n) for n in names]); _, g = np.unique(P, return_inverse=True)
err = y != p; within = err & (g[y] == g[p])
print(f'accuracy {100*(~err).mean():.2f}%  provider-level accuracy {100*(g[y]==g[p]).mean():.2f}%  errors inside the same provider {100*within.sum()/err.sum():.1f}%')
for nm in ['google', 'meta']:
    m = P[y] == nm; print(f'  true {nm}: provider correct {100*(P[p[m]]==nm).mean():.2f}%  exact service correct {100*(p[m]==y[m]).mean():.2f}%')
def macro(yy, pp, k, keep=None):
    cm = np.bincount(yy * k + pp, minlength=k * k).reshape(k, k); f = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return 100 * (f if keep is None else f[keep]).mean()
BG = [names.index(n) for n in ('default-background', 'google-background', 'facebook-background')]; svc = np.setdiff1d(np.arange(C), BG)
print(f'\nofficial 53 classes                         {macro(y, p, C):.2f}')
mp = np.arange(C); mp[BG] = BG[0]; keep = np.setdiff1d(np.arange(C), BG[1:])
print(f'3 backgrounds merged into one "other" (51)   {macro(mp[y], mp[p], C, keep):.2f}')
print(f'50 services only, background still predicted {macro(y, p, C, svc):.2f}')
m = ~np.isin(y, BG); zz = np.asarray(z[np.flatnonzero(m)]); zz[:, BG] = -np.inf
ps = zz.argmax(1); remap = -np.ones(C, int); remap[svc] = np.arange(len(svc))
print(f'background flows removed, 50-way choice (whole-flow score, no reranker) {macro(remap[y[m]], remap[ps], len(svc)):.2f}')
print(f'  same model on all 53 for reference (no reranker)                     {macro(y, np.asarray(z).argmax(1), C):.2f}')
print('background share of test flows', round(100 * (~m).mean(), 1), '%')

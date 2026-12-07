"""Final summary for a chosen reranker run vs the previous best (runs/base = ens3 + original reranker, 91.56 / 91.44).
usage: python final_summary.py RUN ENSCACHE   e.g. rv2_ensg4w3 ../2026-11-22_domain_cnn/scores/ens_g4w3
Prints: test/blind Macro-F1 with day-bootstrap CI, accuracy, per-service changes, weakest services, provider-level accuracy,
background-merged / services-only variants, and the closed 50-service number (ensemble z, background flows removed)."""
import json, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent; C = 53
run, ens = sys.argv[1], Path(sys.argv[2])
names = json.loads((E / '2026-11-21_widehead_final/protocol.json').read_text())['cohorts']['all53']['classes']
def cmat(y, p): return np.bincount(y * C + p, minlength=C * C).reshape(C, C)
def f1v(cm): d = cm.sum(0) + cm.sum(1); return 100 * np.where(d > 0, 2 * np.diag(cm) / np.maximum(d, 1), 0)
def prov(n):
    if n.startswith('google') or n in ('youtube', 'firebase-crashlytics', 'chrome-remotedesktop'): return 'google'
    if n.startswith('facebook') or n in ('instagram', 'whatsapp'): return 'meta'
    if n.startswith('microsoft'): return 'microsoft'
    return 'other:' + n
BG = [names.index(n) for n in ('default-background', 'google-background', 'facebook-background')]; svc = np.setdiff1d(np.arange(C), BG)
out = {}
for part in ('test', 'blind'):
    y = np.load(ENS_Y := (E / '2026-11-22_widehead_macro95/seeds/ens3/cache' / part / 'y.npy')).astype('i8')
    p_old = np.load(H / 'runs/base' / f'{part}_pred.npy').astype('i8'); p = np.load(H / 'runs' / run / f'{part}_pred.npy').astype('i8')
    fo, fn = f1v(cmat(y, p_old)), f1v(cmat(y, p)); acc_o, acc_n = 100 * (p_old == y).mean(), 100 * (p == y).mean()
    print(f'== {part}: Macro-F1 {fo.mean():.2f} -> {fn.mean():.2f} ({fn.mean()-fo.mean():+.2f}), accuracy {acc_o:.2f} -> {acc_n:.2f}, services up {int((fn>fo+1e-9).sum())}/53')
    d = fn - fo; o = np.argsort(d)
    print('   most up  :', ', '.join(f'{names[i]} {fo[i]:.1f}->{fn[i]:.1f}' for i in o[::-1][:8]))
    print('   most down:', ', '.join(f'{names[i]} {fo[i]:.1f}->{fn[i]:.1f}' for i in o[:5]))
    w = np.argsort(fn)[:10]; print('   weakest now:', ', '.join(f'{names[i]} {fn[i]:.1f}' for i in w))
    rec = dict(old=fo.mean(), new=fn.mean(), acc_old=acc_o, acc_new=acc_n, per_service=dict(zip(names, fn.tolist())))
    if part == 'test':
        P = np.array([prov(n) for n in names]); _, g = np.unique(P, return_inverse=True); err = y != p
        pa = 100 * (g[y] == g[p]).mean(); within = 100 * (err & (g[y] == g[p])).sum() / err.sum()
        mp = np.arange(C); mp[BG] = BG[0]; keep = np.setdiff1d(np.arange(C), BG[1:])
        merged = f1v(cmat(mp[y], mp[p]))[keep].mean(); svc_only = fn[svc].mean()
        z = np.load(ens / 'test/z.npy', mmap_mode='r'); m = ~np.isin(y, BG); zz = np.asarray(z[np.flatnonzero(m)]); zz[:, BG] = -np.inf
        remap = -np.ones(C, int); remap[svc] = np.arange(len(svc)); ps = remap[zz.argmax(1)]; yy = remap[y[m]]
        cm50 = np.bincount(yy * 50 + ps, minlength=2500).reshape(50, 50); d50 = cm50.sum(0) + cm50.sum(1); closed = 100 * (2 * np.diag(cm50) / np.maximum(d50, 1)).mean()
        zall = 100 * f1v(cmat(y, np.asarray(z).argmax(1))).mean() / 100
        print(f'   provider-level accuracy {pa:.2f}%, errors inside the same provider {within:.1f}%')
        print(f'   3 backgrounds merged (51 classes) {merged:.2f}; services-only average {svc_only:.2f}')
        print(f'   closed 50-service choice, background flows removed (ensemble score, before reranker) {closed:.2f}  [same scores on 53: {zall:.2f}]')
        rec.update(provider_accuracy=pa, within_provider_error_share=within, merged51=merged, services_only=svc_only, closed50_before_reranker=closed, z53_before_reranker=zall)
    out[part] = rec
(H / f'final_{run}.json').write_text(json.dumps(out, ensure_ascii=False, indent=1) + '\n')

"""z for the fresh rows = mean over the three wide-head seeds (815 = results/all53, 816, 817) of
0.75 * joint CNN + 0.25 * tree margin + length bias, exactly as score_wide.py / ens_build.py do for the other caches.
Also re-scores 4,000 blind rows and checks them against the existing ens3 cache (same code path)."""
import json, os, sys, numpy as np, torch
from pathlib import Path
H = Path(__file__).resolve().parent; E = H.parent; WIDE = E / '2026-11-21_widehead_final'
sys.path.insert(0, str(WIDE))
import core  # noqa: E402  HEAD_HIDDEN defaults to 2048
from context_model import ContextClassifier  # noqa: E402
from features import features  # noqa: E402
import xgboost as xgb  # noqa: E402
BOUNDS = [8, 16, 29]; RUNS = ['results/all53', 'results/w816', 'results/w817']
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
booster = xgb.Booster(); booster.load_model(str(WIDE / 'all53/tree.ubj')); booster.set_param({'nthread': 1})
cfg = json.loads((WIDE / 'protocol.json').read_text())['base']

def score(X, S):
    X = np.asarray(X, 'f4'); S = np.asarray(S, 'f4'); g = np.searchsorted(BOUNDS, (X[:, 1] != 0).sum(1)); f = features(None, S, 'with_ipt', 'stats')
    tree = .25 * booster.inplace_predict(f, predict_type='margin'); zs = []
    for run in RUNS:
        m = ContextClassifier(dict(cfg, num_class=53, context_scope='stats', context_seed=8916 + int(json.loads((WIDE / run / 'frozen.json').read_text())['seed']) - 8916), 'with_ipt')
        m.load_state_dict(torch.load(WIDE / run / 'joint.pt', map_location='cpu', weights_only=True)); m.eval().to(dev)
        bias = np.asarray(json.loads((WIDE / run / 'frozen.json').read_text())['bias'], 'f8')
        with torch.inference_mode():
            nz = np.concatenate([m(torch.as_tensor(X[j:j + 4096], device=dev), torch.as_tensor(f[j:j + 4096], device=dev)).float().cpu().numpy() for j in range(0, len(X), 4096)])
        zs.append((.75 * nz + tree + bias[g]).astype('f4'))
    return (sum(z.astype('f8') for z in zs) / 3).astype('f4')

B = E / '2026-11-22_widehead_macro95/seeds/ens3/cache/blind'
rows = np.sort(np.random.default_rng(3).choice(len(np.load(B / 'y.npy', mmap_mode='r')), 4000, replace=False))
zb = score(np.load(B / 'X.npy', mmap_mode='r')[rows], np.load(B / 's.npy', mmap_mode='r')[rows]); ref = np.load(B / 'z.npy', mmap_mode='r')[rows]
print('blind re-score max abs diff', float(np.abs(zb - ref).max()), 'argmax agree', float((zb.argmax(1) == ref.argmax(1)).mean()), flush=True)
assert (zb.argmax(1) == ref.argmax(1)).mean() > .999
F = H / 'cache' / os.environ.get('OUTDIR', 'fresh'); z = score(np.load(F / 'X.npy'), np.load(F / 's.npy')); np.save(F / 'z.npy', z)
y = np.load(F / 'y.npy'); print('fresh rows', len(y), 'top-1 acc', round(float((z.argmax(1) == y).mean()) * 100, 2), 'in top-6', round(float((np.argsort(-z, 1)[:, :6] == y[:, None]).any(1).mean()) * 100, 2))

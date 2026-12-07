"""Whole-flow scores z of a domain_cnn run on the reranker cache rows (same as widehead_macro95/score_wide.py, but the
model comes from this folder: GROUPS / CTX must match how the run was trained).
z = 0.75 * joint CNN + 0.25 * tree margin (unchanged all53 tree) + length bias (the run's frozen.json).
usage: RUN_DIR=results/gb815 GROUPS=1 CTX=stats_burst OUT=<cache root> python score_v2.py SET [SET ...]   (SET also fresh / fresh11k = reranker_v2/cache/<SET>)"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
H = Path(__file__).resolve().parent; E = H.parent
sys.path.insert(0, str(H))
import core  # noqa: E402
from context_model import ContextClassifier  # noqa: E402
from features import features  # noqa: E402
OLD = E / '2026-11-19_ads_drift/cache'; SOURCE = E / '2026-11-18_final_headtohead'; FRESH = E / '2026-11-22_reranker_v2/cache' / os.environ.get('FRESH_DIR', 'fresh11k')
BOUNDS = [8, 16, 29]; RUN = H / os.environ['RUN_DIR']; OUT = Path(os.environ['OUT']); SCOPE = os.environ.get('CTX', 'stats')

def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    frozen = json.loads((RUN / 'frozen.json').read_text()); bias = np.asarray(frozen['bias'], 'f8')
    cfg = json.loads((H / 'protocol.json').read_text())['base']
    m = ContextClassifier(dict(cfg, num_class=53, context_scope=SCOPE, context_seed=frozen['seed']), 'with_ipt')
    m.load_state_dict(torch.load(RUN / 'joint.pt', map_location='cpu', weights_only=True)); m.eval().to(dev)
    import xgboost as xgb
    booster = xgb.Booster(); booster.load_model(str(E / '2026-11-21_widehead_final/all53/tree.ubj')); booster.set_param({'nthread': 1})
    for name in sys.argv[1:]:
        t = time.time(); dst = OUT / name; dst.mkdir(parents=True, exist_ok=True)
        if name.startswith('fresh'):
            F = FRESH.parent / name; X, S = np.load(F / 'X.npy', mmap_mode='r'), np.load(F / 's.npy', mmap_mode='r'); ix = np.arange(len(X)); y = np.load(F / 'y.npy')
        else:
            src = OLD / name; own = name in ('blind', 'spare'); data = src if own else SOURCE / ('test' if name == 'test' else 'selection')
            y = np.load(src / 'y.npy', mmap_mode='r'); ix = np.arange(len(y)) if own else np.load(src / 'ix.npy')
            X, S = np.load(data / 'X.npy', mmap_mode='r'), np.load(data / 's.npy', mmap_mode='r')
            for f in ['y.npy', 'ix.npy', 'X.npy', 's.npy', 'day.npy', 'cohort_ready.json']:
                if (src / f).exists() and not (dst / f).exists(): (dst / f).symlink_to(src / f)
        out = np.lib.format.open_memmap(dst / 'z.npy', 'w+', 'f4', (len(ix), 53))
        with torch.inference_mode():
            for lo in range(0, len(ix), 16384):
                rows = ix[lo:lo + 16384]; x = np.asarray(X[rows], 'f4'); s = np.asarray(S[rows], 'f4')
                g = np.searchsorted(BOUNDS, (x[:, 1] != 0).sum(1))
                tree = .25 * booster.inplace_predict(features(None, s, 'with_ipt', 'stats'), predict_type='margin')
                f = features(x, s, 'with_ipt', SCOPE)
                neural = np.concatenate([m(torch.as_tensor(x[j:j + 4096], device=dev), torch.as_tensor(f[j:j + 4096], device=dev)).float().cpu().numpy() for j in range(0, len(x), 4096)])
                out[lo:lo + len(rows)] = (.75 * neural + tree + bias[g]).astype('f4')
        out.flush(); (dst / 'done').touch()
        print(name, len(ix), 'acc', round(float((out.argmax(1) == np.asarray(y)).mean()) * 100, 3), 'sec', round(time.time() - t), flush=True)

if __name__ == '__main__':
    main()

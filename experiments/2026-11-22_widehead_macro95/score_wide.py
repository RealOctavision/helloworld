"""Whole-flow scores z of the wide-head model on the macro95 cache rows.

z = 0.75 * joint CNN (wide head) + 0.25 * tree margin + length bias (wide model's frozen.json).
The tree is the same file as the original 89.81% model (sha256 bc47ce69...); its margin is recomputed here
(single-thread xgboost: multi-thread OpenMP crashes in this sandbox).
python score_wide.py SET [SET ...]   -> cache/SET/z.npy (+ symlinks to y, ix, X, s, day, cohort_ready.json)
Env for seed replicates: RUN_DIR (results dir in 2026-11-21_widehead_final, default results/all53), OUT (cache root, default ./cache),
HEAD_HIDDEN (256 for original-head runs).
"""
import json, os, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
E = HERE.parent
WIDE = E / '2026-11-21_widehead_final'
sys.path.insert(0, str(WIDE))
import core  # noqa: E402  (HEAD_HIDDEN=2048)
from context_model import ContextClassifier  # noqa: E402
from features import features  # noqa: E402

OLD = E / '2026-11-19_ads_drift/cache'
SOURCE = E / '2026-11-18_final_headtohead'
BUNDLE = E / '2026-11-15_weak8_colab/model_bundle'
BOUNDS = [8, 16, 29]
RUN = WIDE / os.environ.get('RUN_DIR', 'results/all53')
OUTROOT = Path(os.environ.get('OUT', HERE / 'cache'))


def load():
    rec = json.loads((BUNDLE / 'manifest.json').read_text())['models']['whole_flow_with_ipt']
    b = json.loads((BUNDLE / rec['bias_file']).read_text()); assert b['length_boundaries'] == BOUNDS and rec['tree_weight'] == .25
    old_bias = np.asarray(b['bias'], 'f8')
    frozen = json.loads((RUN / 'frozen.json').read_text())
    new_bias = np.asarray(frozen['bias'], 'f8'); assert new_bias.shape == (4, 53)
    cfg = json.loads((WIDE / 'protocol.json').read_text())['base']
    m = ContextClassifier(dict(cfg, num_class=53, context_scope='stats', context_seed=8916), 'with_ipt')
    m.load_state_dict(torch.load(RUN / 'joint.pt', map_location='cpu', weights_only=True)); m.eval()
    return m, old_bias, new_bias


def main():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    m, old_bias, new_bias = load(); m.to(dev)
    for name in sys.argv[1:]:
        t = time.time(); src = OLD / name; dst = OUTROOT / name; dst.mkdir(parents=True, exist_ok=True)
        for f in ['y.npy', 'ix.npy', 'X.npy', 's.npy', 'day.npy', 'cohort_ready.json']:
            if (src / f).exists() and not (dst / f).exists(): (dst / f).symlink_to(src / f)
        own = name in ('blind', 'spare')
        data = src if own else SOURCE / ('test' if name == 'test' else 'selection')
        ix = np.load(src / 'ix.npy') if not own else np.arange(len(np.load(src / 'y.npy', mmap_mode='r')))
        X, S = np.load(data / 'X.npy', mmap_mode='r'), np.load(data / 's.npy', mmap_mode='r')
        zo = np.load(src / 'z.npy', mmap_mode='r')
        import xgboost as xgb
        booster = xgb.Booster(); booster.load_model(str(WIDE / 'all53/tree.ubj')); booster.set_param({'nthread': 1})
        out = np.lib.format.open_memmap(dst / 'z.npy', 'w+', 'f4', (len(ix), 53))
        with torch.inference_mode():
            for lo in range(0, len(ix), 16384):
                rows = ix[lo:lo + 16384]
                x = np.asarray(X[rows], 'f4'); s = np.asarray(S[rows], 'f4')
                g = np.searchsorted(BOUNDS, (x[:, 1] != 0).sum(1))
                f = features(None, s, 'with_ipt', 'stats')
                tree = .25 * booster.inplace_predict(f, predict_type='margin')
                neural = np.concatenate([m(torch.as_tensor(x[j:j + 4096], device=dev), torch.as_tensor(f[j:j + 4096], device=dev)).float().cpu().numpy()
                                         for j in range(0, len(x), 4096)])
                out[lo:lo + len(rows)] = (.75 * neural + tree + new_bias[g]).astype('f4')
        out.flush()
        y = np.load(src / 'y.npy', mmap_mode='r')
        print(name, len(ix), 'old acc', round(float((zo[:].argmax(1) == y).mean()) * 100, 3), 'wide acc', round(float((out.argmax(1) == y).mean()) * 100, 3), 'sec', round(time.time() - t), flush=True)


if __name__ == '__main__':
    main()

"""Reusable inference for the saved runs on arbitrary rows (drift study).
  cnn  <code_dir> <run> <data_dir> <out.npy>   CNN+context logits (set GROUPS=1 for domain/random arms), float16
  tree <code_dir> <data_dir> <out.npy>         XGBoost margins of <code_dir>/tree_past.ubj, float16
Fused score (runner.infer + test): .75*cnn + .25*tree + frozen bias[length group]; see fuse().
data_dir holds X.npy (n,3,30) canonical PPI [ipt, direction, size] and s.npy (n,37)."""
import json
import os
import sys
from pathlib import Path

import numpy as np


def lengths(X):
    return np.searchsorted([8, 16, 29], (np.asarray(X[:, 1]) != 0).sum(1))


def fuse(cnn, tree, X, frozen_path):
    b = np.array(json.loads(Path(frozen_path).read_text())['bias'], 'f4')
    z = .75 * cnn.astype('f4') + .25 * tree.astype('f4')
    return z + b[lengths(X)]


def main():
    mode = sys.argv[1]
    code = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(code))
    if mode == 'tree':
        import xgboost as xgb
        from features import features
        data = Path(sys.argv[3]); out = Path(sys.argv[4])
        s = np.load(data / 's.npy', mmap_mode='r')
        t = xgb.Booster(); t.load_model(code / 'tree_past.ubj'); t.set_param({'nthread': int(os.environ.get('NT', '8'))})
        res = np.empty((len(s), 53), 'f2')
        for lo in range(0, len(s), 200000):
            f = features(None, np.asarray(s[lo:lo + 200000]), 'with_ipt', 'stats')
            res[lo:lo + len(f)] = t.predict(xgb.DMatrix(f), output_margin=True)
        np.save(out, res); print('TREE_DONE', out, flush=True)
        return
    import torch
    os.chdir(code)
    import runner
    from context_model import ContextClassifier
    from features import features
    run = sys.argv[3]; data = Path(sys.argv[4]); out = Path(sys.argv[5])
    model = ContextClassifier(dict(runner.BASE_CONFIG, num_class=53, context_scope=runner.SCOPE, context_seed=runner.JOINT_SEED), runner.ARM).to(runner.DEV)
    model.load_state_dict(torch.load(code / run / 'joint.pt', map_location='cpu', weights_only=True)); model.eval()
    X = np.load(data / 'X.npy', mmap_mode='r'); s = np.load(data / 's.npy', mmap_mode='r')
    res = np.empty((len(X), 53), 'f2')
    with torch.inference_mode():
        for lo in range(0, len(X), 32768):
            xx = np.asarray(X[lo:lo + 32768], 'f4'); ff = features(xx, np.asarray(s[lo:lo + 32768]), runner.ARM, runner.SCOPE)
            for j in range(0, len(xx), 1024):
                z = model(torch.as_tensor(xx[j:j + 1024], device=runner.DEV), torch.as_tensor(ff[j:j + 1024], device=runner.DEV))
                res[lo + j:lo + j + len(z)] = z.cpu().numpy()
    np.save(out, res); print('CNN_DONE', run, out, flush=True)


if __name__ == '__main__':
    main()

"""RQ4 baseline: update a past-only run with k freshly labelled flows (M Jan-Feb 2025, XS patterns excluded), then recalibrate
exactly as runner.calibrate (XS Jan / XS Feb) and evaluate on XS Mar-May.
Fresh pool (env POOL): all = Jan 1-Feb 28, pre = Jan 1-Feb 16, post = Feb 17-28 2025. Fresh rows: class-balanced water-filling over the 360-day sample (drift/extract_months.py), rng seed fixed per (k, seed).
Training: joint model, service CE only, batch 128 = 64 fresh + 64 replay (past train rows, sqrt-prior classes),
steps = clip(10 * k / 64, 500, 3000), lr 2e-5 (base) / 2e-4 (context), cosine. The past tree is kept (weight .25).
  GROUPS=0|1 SEED=<s> python finetune.py <code_dir> <run> <k> <out_name>"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

code = Path(sys.argv[1]).resolve(); RUN, K, NAME = sys.argv[2], int(sys.argv[3]), sys.argv[4]
sys.path.insert(0, str(code)); os.chdir(code)
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402
import core  # noqa: E402
import fit_bias  # noqa: E402
import runner  # noqa: E402
from context_model import ContextClassifier  # noqa: E402
from features import features  # noqa: E402

M = Path('<project>/tmp/drift/months'); L = Path('<project>/tmp/drift/logits')
OUT = code / NAME; OUT.mkdir(exist_ok=True)
SEED = int(os.environ['SEED']); C = 53
core.C = fit_bias.C = C
DEV = runner.DEV

# fresh rows
y_all = np.load(M / 'y.npy'); day = np.load(M / 'day.npy'); kept = np.load(M / 'kept.npy')
POOL = os.environ.get('POOL', 'all')  # all: Jan 1-Feb 28 2025; pre: Jan 1-Feb 16 (before the Feb-17 Google shift); post: Feb 17-28
lo_, hi_ = {'all': (20250101, 20250228), 'pre': (20250101, 20250216), 'post': (20250217, 20250228)}[POOL]
pool = np.flatnonzero((day >= lo_) & (day <= hi_) & kept)
rng = np.random.default_rng(SEED * 1000 + K)
per = [rng.permutation(pool[y_all[pool] == c]) for c in range(C)]
avail = np.array([len(p) for p in per]); take = np.zeros(C, int); left = K
while left > 0 and (take < avail).any():
    open_ = np.flatnonzero(take < avail); share = max(1, left // len(open_))
    for c in open_:
        add = min(share, avail[c] - take[c], left); take[c] += add; left -= add
        if left == 0:
            break
fresh = np.sort(np.concatenate([per[c][:take[c]] for c in range(C)]))
FX = np.asarray(np.load(M / 'X.npy', mmap_mode='r')[fresh], 'f4'); FS = np.asarray(np.load(M / 's.npy', mmap_mode='r')[fresh]); FY = y_all[fresh].astype('i8')
FF = features(FX, FS, runner.ARM, runner.SCOPE)
# replay rows
P = runner.P; prior = np.array(P['train_population'], 'f8'); prior /= prior.sum()
train = runner.Cohort('train', list(range(C)))
buckets = [np.flatnonzero(train.y == c) for c in range(C)]
q = np.sqrt(prior) / np.sqrt(prior).sum()

model = ContextClassifier(dict(runner.BASE_CONFIG, num_class=C, context_scope=runner.SCOPE, context_seed=runner.JOINT_SEED), runner.ARM).to(DEV)
model.load_state_dict(torch.load(code / RUN / 'joint.pt', map_location='cpu', weights_only=True))
steps = int(np.clip(10 * K / 64, 500, 3000)); rates = [2e-5, 2e-4]
extra = list(model.packet.parameters()) + list(model.metadata.parameters()) + list(model.residual.parameters())
opt = torch.optim.AdamW([dict(params=model.base.parameters(), lr=rates[0]), dict(params=extra, lr=rates[1])], weight_decay=.01)
torch.manual_seed(SEED + K)
for step in range(1, steps + 1):
    model.train()
    fi = rng.integers(0, len(FY), 64)
    cl = np.minimum(np.searchsorted(np.cumsum(q), rng.random(64)), C - 1)
    ri = train.rows[np.array([buckets[c][rng.integers(len(buckets[c]))] for c in cl])]
    rx = np.asarray(train.data['X'][np.sort(ri)], 'f4'); rs = np.asarray(train.data['s'][np.sort(ri)]); ry = np.asarray(train.data['y'][np.sort(ri)], 'i8')
    x = torch.as_tensor(np.concatenate([FX[fi], rx]), device=DEV)
    f = torch.as_tensor(np.concatenate([FF[fi], features(rx, rs, runner.ARM, runner.SCOPE)]), device=DEV)
    yy = torch.as_tensor(np.concatenate([FY[fi], ry]), device=DEV)
    rate = min(1, step / 100) * (.01 + .99 * (1 + math.cos(math.pi * step / steps)) / 2)
    for pg, lr in zip(opt.param_groups, rates):
        pg['lr'] = lr * rate
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x, f), yy); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); opt.step()
    if step % 500 == 0:
        print('FT', NAME, step, steps, round(float(loss), 4), flush=True)
torch.save(model.state_dict(), OUT / 'joint.pt')
if not (OUT / 'tree.ubj').exists():
    (OUT / 'tree.ubj').symlink_to(code / 'tree_past.ubj')

# cached tree margins instead of in-process XGBoost
TREE = {s: np.load(L / f'{s}_code_tree.npy', mmap_mode='r') for s in ('calibration', 'selection', 'test')}


@torch.inference_mode()
def infer(model, data, where=None, tree=None):
    model.eval()
    rows = data.rows if where is None else data.rows[where]
    out = np.empty((len(rows), data.k), 'f4')
    for lo in range(0, len(rows), 32768):
        ix = rows[lo:lo + 32768]; xx = np.asarray(data.data['X'][ix], 'f4')
        ff = features(xx, data.data['s'][ix], runner.ARM, runner.SCOPE)
        for j in range(0, len(ix), 1024):
            out[lo + j:lo + j + 1024] = model(torch.as_tensor(xx[j:j + 1024], device=DEV), torch.as_tensor(ff[j:j + 1024], device=DEV)).cpu().numpy()
        if tree is not None:
            out[lo:lo + len(ix)] = .75 * out[lo:lo + len(ix)] + .25 * np.asarray(TREE[data.name][ix], 'f4')
    return out


runner.infer = infer
cal, sel = runner.Cohort('calibration', list(range(C))), runner.Cohort('selection', list(range(C)))
cal.name, sel.name = 'calibration', 'selection'
runner.calibrate(OUT, model, True, prior, cal, sel)
frozen = json.loads((OUT / 'frozen.json').read_text())
test = runner.Cohort('test', list(range(C))); test.name = 'test'
z = infer(model, test, tree=True)
pred = (z + np.array(frozen['bias'])[test.lengths()]).argmax(1)
m = test.selected('month')
res = dict(pool=POOL, k=K, fresh_rows=int(len(fresh)), fresh_per_class=take.tolist(), steps=steps, run=RUN, seed=SEED, groups=core.GROUPS,
           overall=core.metric(test.y, pred), by_month={str(mm): core.metric(test.y[m == i], pred[m == i]) for i, mm in enumerate(P['months'])})
core.dump(OUT / 'test.json', res); np.save(OUT / 'test_pred.npy', pred.astype('u1'))
print('FT_RESULT', NAME, K, res['overall']['macro_f1'], flush=True)

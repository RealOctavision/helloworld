"""Frozen M2 + early packet-embedding pools; source-only linear-head fitting."""
from pathlib import Path
import argparse, hashlib, json, math, sys, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

O = Path(__file__).resolve().parent
R = O.parents[1]
OLD = R / 'experiments/2026-11-14_cnn_temporal_confirmation'
TYPES = R / 'experiments/2026-11-14_cnn_packet_types'
sys.path.insert(0, str(OLD))
from model import Teacher

ARMS = ['global', 'typed', 'shuffled', 'segments']
ALL_ARMS = ['original'] + ARMS

def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def ah(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def dump(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def statehash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def load_data(name, protocol):
    path = TYPES / 'prepared' / name
    if not path.exists():
        path = O / 'prepared' / name
        manifest = json.loads((O / 'prepared/manifest.json').read_text())
        expected = manifest['artifacts'][name]
    else:
        expected = protocol['data_sha256'][name]
    assert sha(path) == expected, name
    return dict(np.load(path))

def metrics(y, pred):
    cm = np.bincount(y * 20 + pred, minlength=400).reshape(20, 20)
    den = cm.sum(0) + cm.sum(1)
    f = 100 * np.divide(2 * cm.diagonal(), den, out=np.zeros(20), where=den > 0)
    recall = 100 * np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(20), where=cm.sum(1) > 0)
    return dict(n=len(y), macro_f1=float(f.mean()), accuracy=float(100 * cm.trace() / len(y)),
                f1=f.tolist(), recall=recall.tolist(), confusion=cm.tolist())

def shuffled_q(z, seed, split):
    valid = z['X'][:, 1] != 0
    assert np.array_equal(valid, np.arange(30)[None] < valid.sum(1)[:, None])
    rng = np.random.default_rng(np.random.SeedSequence([seed, split, 161115]))
    order = np.argsort(np.where(valid, rng.random(valid.shape), 2.), axis=1, kind='stable')
    q = np.take_along_axis(z['qp'], order, axis=1)
    assert np.array_equal(np.sort(np.where(valid, q, 0), axis=1),
                          np.sort(np.where(valid, z['qp'], 0), axis=1))
    return q

def masks(x, q, segment=False):
    valid = x[:, 1] != 0
    if segment:
        # np.array_split(range(30), 4): [0:8], [8:16], [16:23], [23:30].
        positions = torch.arange(30, device=x.device)
        group = (positions >= 8).int() + (positions >= 16).int() + (positions >= 23).int()
        out = group[None, None] == torch.arange(4, device=x.device)[None, :, None]
        return out & valid[:, None]
    return torch.stack([(q & 1) != 0, (q & 4) != 0, (q & 2) != 0, (q & 7) == 0], 1) & valid[:, None]

def pool(embedded, mask):
    count = mask.sum(-1)
    values = torch.bmm(mask.to(embedded.dtype), embedded.transpose(1, 2)) / count.clamp(min=1)[..., None]
    return torch.cat([values.flatten(1), (count > 0).to(embedded.dtype)], 1)

def make_model(source, seed, p, device):
    path = OLD / f'fits/{source}_{seed}_raw/best.pt'
    assert sha(path) == p['backbones'][f'{source}_{seed}']
    m = Teacher(R / p['pretrained_checkpoint'], seed)
    m.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model'], strict=True)
    m.requires_grad_(False)
    m.eval()
    return m.to(device)

@torch.inference_mode()
def batch_features(model, x, q, random_q):
    b = model.backbone
    e = torch.cat((b.packet_ipt_nn_embedding(torch.bucketize(x[:, 0].contiguous(), b.ipt_bins)),
                   (x[:, 1] > 0).int().unsqueeze(-1), (x[:, 1] < 0).int().unsqueeze(-1),
                   b.packet_size_nn_embedding(x[:, 2].int())), 2).transpose(1, 2)
    g = b.cnn_ppi_global_pool(b.cnn_ppi(b.cnn_ppi_stem(e)))
    assert g.shape[1:] == (448,) and e.shape[1:] == (32, 30)
    return {'global': g, 'typed': torch.cat((g, pool(e, masks(x, q))), 1),
            'shuffled': torch.cat((g, pool(e, masks(x, random_q))), 1),
            'segments': torch.cat((g, pool(e, masks(x, q, True))), 1)}

@torch.inference_mode()
def extract(model, z, seed, split, device):
    rq = shuffled_q(z, seed, split)
    accum = {a: [] for a in ARMS}
    for i in range(0, len(z['y']), 512):
        batch = batch_features(model, torch.tensor(z['X'][i:i+512], dtype=torch.float32, device=device),
                               torch.tensor(z['qp'][i:i+512], device=device),
                               torch.tensor(rq[i:i+512], device=device))
        for a in ARMS:
            accum[a].append(batch[a].cpu())
    return {a: torch.cat(v) for a, v in accum.items()}

def fit_head(tr, va, y, vy, old_head, seed, p):
    # Train-only scaling; transform original head so epoch zero is the same function.
    mean = tr.mean(0)
    scale = tr.std(0, correction=0).clamp(min=1e-6)
    x, v = (tr - mean) / scale, (va - mean) / scale
    head = nn.Linear(tr.shape[1], 20)
    with torch.no_grad():
        head.weight.zero_()
        head.weight[:, :448].copy_(old_head.weight.detach().cpu() * scale[:448])
        head.bias.copy_(old_head.bias.detach().cpu() + old_head.weight.detach().cpu() @ mean[:448])
    initial = head(v).detach()
    original = F.linear(va[:, :448], old_head.weight.detach().cpu(), old_head.bias.detach().cpu())
    error = float((initial - original).abs().max())
    assert error < 2e-4, error
    assert torch.equal(initial.argmax(1), original.argmax(1))
    opt = torch.optim.AdamW(head.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    steps = math.ceil(len(y) / p['batch_size'])
    total, warm = steps * p['epochs'], steps * p['warmup_epochs']
    def factor(s):
        return (s + 1) / warm if s < warm else .5 * (1 + math.cos(math.pi * min(s-warm, total-warm) / (total-warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    best, checkpoint, history = None, None, []
    order = hashlib.sha256()
    for epoch in range(p['epochs'] + 1):
        if epoch:
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed * 100000 + epoch))
            order.update(perm.numpy().tobytes())
            for ix in perm.split(p['batch_size']):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(head(x[ix]), y[ix])
                loss.backward()
                nn.utils.clip_grad_norm_(head.parameters(), float('inf'), error_if_nonfinite=True)
                opt.step()
                sched.step()
        with torch.no_grad():
            logits = head(v)
            ce = float(F.cross_entropy(logits, vy))
            f1 = metrics(vy.numpy(), logits.argmax(1).numpy())['macro_f1']
        history.append(dict(epoch=epoch, val_f1=f1, val_ce=ce))
        key = (f1, -ce, -epoch)
        if best is None or key > best:
            best = key
            checkpoint = {'weight': head.weight.detach().clone(), 'bias': head.bias.detach().clone(),
                          'mean': mean.clone(), 'scale': scale.clone(), 'epoch': epoch}
    return checkpoint, dict(best_f1=best[0], epoch=checkpoint['epoch'], updates=total,
                            initial_logit_max_error=error, order_sha256=order.hexdigest(), history=history)

def fit(p, device):
    (O / 'fits').mkdir(exist_ok=True)
    started = time.perf_counter()
    for source in p['sources']:
        va = load_data(f'val_{source}.npz', p)
        for seed in p['seeds']:
            folder = O / f'fits/{source}_{seed}'
            folder.mkdir(exist_ok=True)
            if (folder / 'done.json').exists():
                d = json.loads((folder / 'done.json').read_text())
                assert d['protocol_sha256'] == sha(O / 'protocol.json')
                assert d['heads_sha256'] == sha(folder / 'heads.pt')
                continue
            tr = load_data(f'train_{source}_s{seed}.npz', p)
            assert np.bincount(tr['y'], minlength=20).tolist() == [200] * 20
            assert not np.intersect1d(tr['id'], va['id']).size
            m = make_model(source, seed, p, device)
            before = statehash(m)
            ts = time.perf_counter()
            features = extract(m, tr, seed, source * 10 + 1, device)
            validation = extract(m, va, seed, source * 10 + 2, device)
            # Sources are tiny; save cached features for reproducibility and diagnostics.
            torch.save({'train': features, 'validation': validation}, folder / 'source_features.pt')
            heads, records = {}, {}
            for arm in ARMS:
                heads[arm], records[arm] = fit_head(features[arm].clone(), validation[arm].clone(),
                    torch.tensor(tr['y'], dtype=torch.long), torch.tensor(va['y'], dtype=torch.long), m.head, seed, p)
                print('FIT', source, seed, arm, records[arm]['epoch'], records[arm]['best_f1'], flush=True)
            assert len({d['order_sha256'] for d in records.values()}) == 1
            assert before == statehash(m)
            assert not m.training and not any(t.requires_grad for t in m.parameters())
            torch.save(heads, folder / 'heads.pt')
            dump(folder / 'done.json', dict(source=source, seed=seed, protocol_sha256=sha(O/'protocol.json'),
                heads_sha256=sha(folder/'heads.pt'), backbone_state_unchanged=True, backbone_state_sha256=before,
                train_ids_sha256=ah(tr['id']), val_ids_sha256=ah(va['id']), train_ppi_sha256=ah(tr['X']),
                records=records, seconds=time.perf_counter()-ts))
            del m, features, validation
            if device == 'mps': torch.mps.empty_cache()
    dump(O/'training_complete.json', dict(completed_utc=now(), protocol_sha256=sha(O/'protocol.json'),
                                         fits=40, frozen_backbones=10, seconds=time.perf_counter()-started))

@torch.inference_mode()
def evaluate(p, device, phase):
    complete = json.loads((O/'training_complete.json').read_text())
    assert complete['protocol_sha256'] == sha(O/'protocol.json')
    if phase == 'holdout':
        assert json.loads((O/'development_summary.json').read_text())['advance_to_holdout']
    (O / phase).mkdir(exist_ok=True)
    for source, target in p[phase]:
        ev = load_data(f'eval_{target}.npz', p)
        va = load_data(f'val_{source}.npz', p)
        dates, days = np.unique(ev['day'], return_inverse=True)
        early = ((ev['qp'] & 2 != 0) & (ev['X'][:, 1] != 0)).any(1)
        for seed in p['seeds']:
            name = f'{source}_{target}_{seed}'
            out = O / phase / name
            if out.with_suffix('.json').exists(): continue
            ts = time.perf_counter()
            tr = load_data(f'train_{source}_s{seed}.npz', p)
            assert not np.intersect1d(ev['id'], np.r_[tr['id'], va['id']]).size
            m = make_model(source, seed, p, device)
            before = statehash(m)
            folder = O / f'fits/{source}_{seed}'
            d = json.loads((folder/'done.json').read_text())
            assert d['heads_sha256'] == sha(folder/'heads.pt')
            heads = torch.load(folder/'heads.pt', map_location='cpu', weights_only=True)
            rq = shuffled_q(ev, seed, target*10+3)
            pred = {a: [] for a in ALL_ARMS}
            for i in range(0, len(ev['y']), 512):
                feats = batch_features(m, torch.tensor(ev['X'][i:i+512], dtype=torch.float32, device=device),
                                       torch.tensor(ev['qp'][i:i+512], device=device), torch.tensor(rq[i:i+512], device=device))
                pred['original'].append(m.head(feats['global']).argmax(1).cpu().numpy())
                for arm in ARMS:
                    h = heads[arm]
                    logits = F.linear((feats[arm].cpu()-h['mean'])/h['scale'], h['weight'], h['bias'])
                    assert torch.isfinite(logits).all()
                    pred[arm].append(logits.argmax(1).numpy())
            pred = {a: np.concatenate(v) for a, v in pred.items()}
            previous = TYPES / f'evaluation/{name}_raw_pred.npz'
            if previous.exists():
                old = np.load(previous)
                assert np.array_equal(old['id'], ev['id']) and np.array_equal(old['y'], ev['y'])
                assert np.array_equal(old['pred'], pred['original']), 'Original baseline mismatch'
            tr_early = ((tr['qp'] & 2 != 0) & (tr['X'][:,1] != 0)).any(1)
            majority = np.array([tr_early[tr['y']==c].mean() >= .5 for c in range(20)])
            minority = early != majority[ev['y']]
            # Exact-PPI overlap control, common to every arm.
            def keys(x): return np.ascontiguousarray(x, dtype='<i4').reshape(len(x),90).view('V360').ravel()
            source_keys = np.unique(keys(np.concatenate([tr['X'], va['X']])))
            ek = keys(ev['X']); ix = np.searchsorted(source_keys, ek)
            common = ~((ix < len(source_keys)) & (source_keys[np.minimum(ix,len(source_keys)-1)] == ek))
            groups = {'all': np.ones(len(early),bool), 'common_unseen':common, 'source_minority_type':minority,
                      'observed_0rtt':early, 'no_observed_0rtt':~early}
            scores = {a: {g:metrics(ev['y'][mask], pred[a][mask]) for g,mask in groups.items()} for a in ALL_ARMS}
            day_cm = np.stack([np.bincount(days*400 + ev['y']*20 + pred[a], minlength=len(dates)*400).reshape(len(dates),20,20) for a in ALL_ARMS])
            np.savez_compressed(out.with_suffix('.npz'), id=ev['id'], y=ev['y'], pred=np.stack([pred[a] for a in ALL_ARMS]),
                                arms=ALL_ARMS, minority=minority, early=early, common_unseen=common, dates=dates, day_confusion=day_cm)
            assert before == statehash(m)
            dump(out.with_suffix('.json'), dict(source=source, target=target, seed=seed, scores=scores,
                prediction_sha256=sha(out.with_suffix('.npz')), heads_sha256=d['heads_sha256'],
                protocol_sha256=sha(O/'protocol.json'), previous_original_predictions_exact=previous.exists(),
                backbone_state_unchanged=True, seconds=time.perf_counter()-ts, evaluated_utc=now()))
            print('EVAL', name, {a:round(scores[a]['all']['macro_f1'],5) for a in ALL_ARMS}, flush=True)
            del m, rq
            if device == 'mps': torch.mps.empty_cache()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('phase', choices=['fit','development','holdout'])
    ap.add_argument('--device', default='mps')
    args = ap.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    p = json.loads((O/'protocol.json').read_text())
    for name, value in p['code_sha256'].items(): assert sha(O/name) == value, name
    assert sha(OLD/'model.py') == p['base_model_sha256']
    assert sha(R/p['pretrained_checkpoint']) == p['pretrained_sha256']
    assert args.device != 'mps' or torch.backends.mps.is_available()
    if args.phase == 'fit': fit(p, args.device)
    else: evaluate(p, args.device, args.phase)

if __name__ == '__main__': main()

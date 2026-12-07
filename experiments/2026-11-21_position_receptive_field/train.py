"""One run: python train.py --name NAME --spec 'readout=seg3' --seed 815 [--cap 10000 --steps 24000]
Training loop copied from 2026-11-15_overnight53_local/train.py (same sampler, LR schedule, clipping).
Evaluation: last checkpoint only; calibration probe -> alpha; full selection set -> corrected Macro-F1. No test reads.
"""
import argparse, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from model import Net, BASE, receptive_field
from core import metric, infer, calibration, load_arrays, dump, sha, setup, C, DATA

HERE = Path(__file__).resolve().parent


def load_data(cap, test=False):
    """Local: slice the project arrays. Remote (env PRF_COMPACT=path.npz): the same slices, exported by export_compact.py."""
    import os
    if os.environ.get('PRF_COMPACT'):
        z = np.load(os.environ['PRF_COMPACT'] + f'_cap{cap}.npz')
        out = {k: (z[k].astype('f4') if k.endswith('_x') else z[k].astype('i8') if k.endswith(('_y', '_id')) else z[k]) for k in z.files}
        out['source'] = 'compact:' + os.environ['PRF_COMPACT']
        return out
    d = load_arrays(); medium = BASE / 'medium'
    td = {k: np.load(medium / f'{k}.npy', mmap_mode='r') for k in ['X', 'y', 'split', 'id']}
    ix = np.load(medium / f'train_cap{cap}.npy'); assert np.all(td['split'][ix] == 0)
    prior = np.array(json.loads((medium / 'manifest.json').read_text())['train_support'], dtype='f8'); prior /= prior.sum()
    out = dict(source=f'local medium train_cap{cap}', train_x=np.array(td['X'][ix], dtype='f4'), train_y=np.array(td['y'][ix], dtype='i8'),
               train_id=np.asarray(ix, dtype='i8'), prior=prior)
    for key, f in [('cal', 'calibration_probe'), ('probe', 'selection_probe'), ('sel', 'selection_indices')] + ([('test', 'test_indices'), ('calfull', 'calibration_indices')] if test else []):
        rows = np.load(DATA / f'{f}.npy'); out[key + '_x'] = np.array(d['X'][rows], dtype='f4'); out[key + '_y'] = np.array(d['y'][rows], dtype='i8')
    return out


LENGTH_BOUNDS = [8, 16, 29]


def full_decision(cal_lg, cal_y, cal_x, sel_lg, sel_y, sel_x, test_lg, test_x, prior, probe_bias):
    """Same rule as the 11/15 reference (calibrate_full.py + fit_length_bias.py): fit on full calibration,
    choose on full selection, then apply once to test."""
    from fit_bias import fit
    start = np.array(calibration(cal_lg, cal_y, prior, np.full(C, 1 / C))['bias'])
    cb, _ = fit(cal_lg, cal_y, start)
    cands = [('raw', np.zeros(C)), ('probe_prior', probe_bias), ('full_prior', start)]
    cands += [(f'full_class_shrink{s}', start + s * (cb - start)) for s in [.25, .5, .75, 1.]]
    rows = [dict(name=n, bias=b, macro_f1=metric(sel_y, (sel_lg + b).argmax(1))['macro_f1']) for n, b in cands]
    best = max(rows, key=lambda r: r['macro_f1']); sb = np.asarray(best['bias'])
    group = lambda x: np.searchsorted(LENGTH_BOUNDS, (x[:, 1] != 0).sum(1), side='left')
    cg, vg, tg = group(cal_x), group(sel_x), group(test_x)
    biases = np.tile(sb, (4, 1)); cp = (cal_lg + sb).argmax(1)
    for g in range(4):
        keep = cg == g; out = ~keep
        fixed = np.bincount(cal_y[out].astype('i8') * C + cp[out], minlength=C * C).reshape(C, C)
        b, _ = fit(cal_lg[keep], cal_y[keep], sb, fixed_cm=fixed); biases[g] = b; cp[keep] = (cal_lg[keep] + b).argmax(1)
    lrows = []
    for s in [0., .25, .5, .75, 1.]:
        b = sb[None] + s * (biases - sb[None]); lrows.append(dict(shrink=s, bias=b, macro_f1=metric(sel_y, (sel_lg + b[vg]).argmax(1))['macro_f1']))
    lb = max(lrows, key=lambda r: (r['macro_f1'], -r['shrink']))
    sel_pred = (sel_lg + lb['bias'][vg]).argmax(1); test_pred = (test_lg + lb['bias'][tg]).argmax(1)
    info = dict(class_rule=best['name'], class_rule_selection=best['macro_f1'], length_shrink=lb['shrink'],
                selection_macro_f1=lb['macro_f1'], class_candidates={r['name']: r['macro_f1'] for r in rows},
                length_candidates={r['shrink']: r['macro_f1'] for r in lrows}, bias=lb['bias'].tolist())
    return info, sel_pred, test_pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--name', required=True); p.add_argument('--spec', default='')
    p.add_argument('--seed', type=int, default=815); p.add_argument('--steps', type=int, default=24000)
    p.add_argument('--cap', type=int, default=10000); p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=5e-4); p.add_argument('--eval-every', type=int, default=6000)
    p.add_argument('--device', default=__import__('os').environ.get('PRF_DEVICE', 'mps')); p.add_argument('--threads', type=int, default=4)
    p.add_argument('--test', action='store_true', help='also score the XS test split (stage 3 only)')
    a = p.parse_args()
    setup(a.threads); started = time.monotonic()
    out = HERE / 'runs' / a.name; out.mkdir(parents=True, exist_ok=True)
    if (out / 'result.json').exists():
        print('SKIP complete', a.name); return
    (out / 'source').mkdir(exist_ok=True)
    for f in ['model.py', 'train.py']: shutil.copy2(HERE / f, out / 'source' / f)
    data = load_data(a.cap, a.test)
    train_x, train_y, prior = data['train_x'], data['train_y'], data['prior']
    class_rows = [np.flatnonzero(train_y == c) for c in range(C)]
    sampler = np.full(C, 1 / C)  # sampler_power 0, as in the reference run
    cal_y, probe_y = data['cal_y'], data['probe_y']
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    m = Net(a.spec, a.seed).to(a.device)
    params = sum(v.numel() for v in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=.01)
    dump(out / 'protocol.json', dict(**vars(a), cfg=m.cfg, receptive_field=receptive_field(m.cfg), parameters=params,
         train_rows=len(train_y), data_source=data['source'], torch=torch.__version__,
         bn='training running statistics and affine', time_input='zeroed', test_accessed=bool(a.test)))
    print('START', a.name, a.spec, 'params', params, 'rf', receptive_field(m.cfg), flush=True)
    history = []; order = hashlib.sha256()

    def run(x):
        return infer(m, x, np.arange(len(x)), a.device, batch=2048)

    def evaluate(x):
        corr = calibration(run(data['cal_x']), cal_y, prior, sampler)
        return corr, np.array(corr['bias']), run(x)

    for step in range(1, a.steps + 1):
        m.train(); classes = rng.choice(C, a.batch, p=sampler); u = rng.random(a.batch)
        rows = np.array([class_rows[c][min(int(q * len(class_rows[c])), len(class_rows[c]) - 1)] for c, q in zip(classes, u)])
        order.update(data['train_id'][rows].tobytes())
        x = torch.as_tensor(train_x[rows], device=a.device); y = torch.as_tensor(train_y[rows], device=a.device)
        lr = a.lr * min(1, step / 500) * (.01 + .99 * (1 + math.cos(math.pi * step / a.steps)) / 2)
        for g in opt.param_groups: g['lr'] = lr
        opt.zero_grad(set_to_none=True); loss = F.cross_entropy(m(x), y); loss.backward()
        norm = nn.utils.clip_grad_norm_(m.parameters(), 5.); opt.step()
        if step % 500 == 0:
            lv = float(loss.detach().cpu()); assert math.isfinite(lv) and math.isfinite(float(norm.detach().cpu()))
            print('TRAIN', a.name, step, round(lv, 4), round(time.monotonic() - started), flush=True)
        if step % a.eval_every == 0 and step < a.steps:
            corr, bias, lg = evaluate(data['probe_x'])
            history.append(dict(step=step, probe_corrected=metric(probe_y, (lg + bias).argmax(1))['macro_f1'],
                                alpha=corr['alpha'], elapsed=time.monotonic() - started))
            dump(out / 'history.json', history); print('PROBE', a.name, step, round(history[-1]['probe_corrected'] * 100, 3), flush=True)
    torch.save(dict(state={k: v.detach().cpu() for k, v in m.state_dict().items()}, spec=a.spec, seed=a.seed), out / 'last.pt')
    corr, bias, lg = evaluate(data['sel_x'])
    sel_y = data['sel_y']; pred = (lg + bias).argmax(1)
    np.save(out / 'selection_pred.npy', pred.astype('i1')); np.save(out / 'selection_raw_pred.npy', lg.argmax(1).astype('i1'))
    res = dict(name=a.name, spec=a.spec, seed=a.seed, parameters=params, receptive_field=receptive_field(m.cfg),
               alpha=corr['alpha'], selection_rows=len(sel_y), device=a.device,
               selection_corrected=metric(sel_y, pred), selection_raw_macro_f1=metric(sel_y, lg.argmax(1))['macro_f1'],
               batch_order_sha256=order.hexdigest(), elapsed_seconds=time.monotonic() - started)
    pr = (run(data['probe_x']) + bias).argmax(1)
    res['probe_corrected_macro_f1'] = metric(probe_y, pr)['macro_f1']
    if m.cfg['readout'] == 'attention':  # mean attention by position over probe rows, per head
        acc = torch.zeros(30, 4); n = 0; m.eval()
        with torch.inference_mode():
            for i in range(0, 51200, 2048):
                xb = torch.as_tensor(np.asarray(data['probe_x'][i:i + 2048], dtype='f4'), device=a.device); m(xb)
                acc += m.last_attention.sum(0).cpu(); n += len(xb)
        res['attention_by_position'] = (acc / n).tolist()
    if a.test:
        tl = run(data['test_x'])
        tp = (tl + bias).argmax(1); np.save(out / 'test_pred.npy', tp.astype('i1'))
        res['test_corrected'] = metric(data['test_y'], tp)
        info, sp_full, tp_full = full_decision(run(data['calfull_x']), data['calfull_y'], data['calfull_x'], lg, sel_y, data['sel_x'],
                                               tl, data['test_x'], prior, bias)
        np.save(out / 'selection_pred_full.npy', sp_full.astype('i1')); np.save(out / 'test_pred_full.npy', tp_full.astype('i1'))
        res['full_decision'] = info; res['test_full'] = metric(data['test_y'], tp_full)
    for k in ('selection_corrected', 'test_corrected', 'test_full'):
        if k in res: res[k] = {q: res[k][q] for q in ('macro_f1', 'accuracy', 'macro_recall', 'f1', 'support', 'rows')}
    dump(out / 'result.json', res)
    print('DONE', a.name, 'selection', round(res['selection_corrected']['macro_f1'] * 100, 3), 'sec', round(res['elapsed_seconds']), flush=True)


if __name__ == '__main__':
    main()

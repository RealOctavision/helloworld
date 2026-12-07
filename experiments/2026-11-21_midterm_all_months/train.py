"""Fine-tune three public QUIC22-initialized M2 classifiers on the 12-month XS split."""
from pathlib import Path
import copy
import hashlib
import json
import math
import time
import zipfile

import numpy as np
import torch
from torch import nn
from cnn_comparison import Classifier

WORK = Path(__file__).resolve().parent
PARTS = WORK.parent
P = json.loads((WORK / 'protocol.json').read_text())
OUT = WORK / 'results'
OUT.mkdir(exist_ok=True)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_data():
    n = sum(p['rows'] for p in P['parts'])
    x = torch.empty(n, 3, 30, dtype=torch.float32, device='cuda')
    y, sp, mo = (np.empty(n, dtype='u1') for _ in range(3))
    start = 0
    for part in P['parts']:
        path = PARTS / part['name']
        assert digest(path) == part['sha256']
        sl = slice(start, start + part['rows'])
        with np.load(path) as a:
            signed = a['size']
            raw = np.stack([a['ipt'], np.sign(signed), np.abs(signed)], axis=1)
            x[sl] = torch.from_numpy(raw.astype('f4')).to('cuda')
            y[sl], sp[sl], mo[sl] = a['y'], a['split'], a['month']
        start = sl.stop
    return x, y, sp, mo


def metrics(y, pred, nc):
    cm = np.bincount(y.astype('i8') * nc + pred, minlength=nc*nc).reshape(nc, nc)
    count = cm.sum(axis=1)
    denominator = count + cm.sum(axis=0)
    f1 = np.divide(2 * np.diag(cm), denominator, out=np.zeros(nc), where=denominator>0)
    return dict(n=int(count.sum()), accuracy=float(cm.trace()/count.sum()),
                macro_f1=float(f1.mean()), support=count.tolist(),
                f1=f1.tolist(), confusion=cm.tolist())


@torch.inference_mode()
def predict(model, x, rows):
    model.eval()
    preds = []
    valid = torch.tensor(True, device='cuda')
    for ix in rows.split(1024):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(x[ix])
        valid &= torch.isfinite(logits).all()
        preds.append(logits.argmax(1).to(torch.uint8))
    assert valid.item()
    return torch.cat(preds).cpu().numpy()


def run(name, group, data):
    start = time.monotonic()
    x, y, sp, mo = data
    codes = group['codes']
    k = len(codes)
    lut = np.full(53, -1, dtype='i8')
    lut[codes] = np.arange(k)
    labels = lut[y]
    target = torch.from_numpy(labels).to('cuda')
    splits = {}
    for key in ('train', 'selection', 'test'):
        rows = np.flatnonzero((labels >= 0) & (sp == P[key + '_split']))
        expected = np.array([np.array(P['expected'][key][str(m)])[codes] for m in P['months']])
        actual = np.bincount(mo[rows].astype('i8')*k + labels[rows], minlength=12*k).reshape(12,k)
        assert np.array_equal(expected, actual) and np.all(actual.sum(1)>0)
        splits[key] = (rows, torch.from_numpy(rows).to('cuda'))
    train = splits['train'][1]
    seed = P['seed']
    model = Classifier(WORK / 'public.pth', seed, 'with_ipt')
    if k != 20:
        model.head = nn.Linear(448, k)
        torch.manual_seed(seed + 20000)
        model.head.reset_parameters()
    model.cuda()
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=P['peak_lr'], weight_decay=.01, fused=True)
    steps = math.ceil(len(train)/P['batch_size']) * P['epochs']
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=P['peak_lr'], total_steps=steps,
                                                  pct_start=.05, cycle_momentum=False)
    best, history = None, []
    for epoch in range(1, P['epochs']+1):
        model.train()
        order = train[torch.randperm(len(train), device='cuda')]
        total_loss = torch.zeros((), device='cuda')
        for step, ix in enumerate(order.split(P['batch_size']), 1):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(x[ix]), target[ix])
            loss.backward()
            opt.step()
            schedule.step()
            total_loss += loss.detach() * len(ix)
            if step == 200 or step % 2000 == 0:
                print(name, epoch, step, 'of', len(order.split(P['batch_size'])),
                      'elapsed', round(time.monotonic()-start), 'loss', round(loss.item(),4), flush=True)
        train_loss = float(total_loss.item()/len(train))
        assert math.isfinite(train_loss)
        val_rows, val_gpu = splits['selection']
        val = metrics(labels[val_rows], predict(model, x, val_gpu), k)
        history.append(dict(epoch=epoch, train_loss=train_loss, val_macro_f1=val['macro_f1']))
        print(name, history[-1], flush=True)
        if best is None or val['macro_f1'] > best[0]:
            best = (val['macro_f1'], epoch, copy.deepcopy(model.state_dict()))
    model.load_state_dict(best[2])
    torch.save({k:v.cpu() for k,v in best[2].items()}, OUT / (name + '.pt'))
    test_rows, test_gpu = splits['test']
    pred = predict(model, x, test_gpu)
    np.save(OUT / (name + '_prediction.npy'), pred)
    gold = labels[test_rows]
    months = mo[test_rows]
    month_results = {}
    for j, m in enumerate(P['months']):
        mask = months==j
        month_results[str(m)] = metrics(gold[mask], pred[mask], k)
    result = dict(cohort=name, classes=group['classes'], seed=seed, best_epoch=best[1],
                  parameters=sum(p.numel() for p in model.parameters()),
                  counts={key:len(r) for key,(r,_) in splits.items()}, history=history,
                  test=metrics(gold,pred,k), by_month=month_results,
                  elapsed_seconds=time.monotonic()-start)
    (OUT / (name + '.json')).write_text(json.dumps(result, indent=2))
    print('TEST', name, result['test']['macro_f1'], result['test']['accuracy'], flush=True)


def main():
    import importlib.metadata
    assert torch.cuda.is_bf16_supported()
    assert digest(WORK/'public.pth') == P['checkpoint_sha256']
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high')
    environment = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       cuda=torch.version.cuda, cesnet=importlib.metadata.version('cesnet-models'))
    (OUT/'environment.json').write_text(json.dumps(environment))
    print(environment, flush=True)
    data = load_data()
    for name in ('google_included20', 'google_only20', 'non_google13'):
        run(name, P['cohorts'][name], data)
    with zipfile.ZipFile(PARTS/'midterm12_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUT.iterdir()):
            archive.write(path, path.name)
    print('RESULT_SHA256', digest(PARTS/'midterm12_results.zip'), flush=True)


if __name__ == '__main__':
    main()

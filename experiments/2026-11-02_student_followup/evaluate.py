"""MPS inference only on the previous exact nonoverlap evaluation populations.

Run after verified training recovery.  The selected checkpoint is frozen by
February validation; this program never updates weights or chooses a candidate.
Existing outputs are reused only after checking their input/checkpoint/code hashes.
"""
import fcntl
import hashlib
import json
import os
import platform
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from followup_models import make_model
from prefix_stats import prefix_statistics

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREVIOUS = ROOT / 'experiments/2026-11-01_student_improvements'
INPUTS = PREVIOUS / 'evaluation_inputs'
MONTHS = ['202501', '202504', '202505']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def array_digest(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str((array.dtype.str, array.shape)).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def save_npz(path, **arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def metrics(y, pred, classes):
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    if y.shape != pred.shape or y.ndim != 1:
        raise ValueError('Expected same-length one-dimensional labels')
    if np.any(y < 0) or np.any(y >= classes) or np.any(pred < 0) or np.any(pred >= classes):
        raise ValueError('Label outside cohort')
    cm = np.bincount(y * classes + pred,
                     minlength=classes * classes).reshape(classes, classes)
    support = cm.sum(1)
    predicted_support = cm.sum(0)
    def f1(confusion):
        den = confusion.sum(0) + confusion.sum(1)
        return np.divide(2 * np.diag(confusion), den,
                         out=np.zeros(classes), where=den > 0)
    equal = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float),
                      where=support[:, None] > 0)
    class_f1 = f1(cm)
    precision = np.divide(np.diag(cm), predicted_support, out=np.zeros(classes),
                          where=predicted_support > 0)
    present = support > 0
    return dict(n=len(y), accuracy=float(np.mean(y == pred)) if len(y) else None,
                macro_f1=float(class_f1.mean()) if len(y) else None,
                uniform_macro_f1=float(f1(equal).mean()) if len(y) else None,
                balanced_accuracy=float(np.diag(equal).mean()) if len(y) else None,
                present_class_macro_f1=float(class_f1[present].mean()) if present.any() else None,
                present_classes=int(present.sum()), fixed_classes=classes,
                per_class_f1=class_f1.tolist(), precision=precision.tolist(),
                recall=np.diag(equal).tolist(), confusion=cm.tolist(),
                support=support.tolist(), predicted_support=predicted_support.tolist())


def load_source(cohort, month):
    path = INPUTS / f'{cohort}_{month}.npz'
    source_hash = digest(path)
    old_hashes = json.loads((PREVIOUS / 'evaluation_hashes.json').read_text())
    expected_hash = old_hashes[f'evaluation_inputs/{cohort}_{month}.npz']
    if source_hash != expected_hash:
        raise ValueError(f'Previously frozen evaluation population changed: {path}')
    with np.load(path, allow_pickle=False) as source:
        data = {key: source[key] for key in ['X', 'id', 'y']}
    if data['X'].shape != (len(data['y']), 3, 30):
        raise ValueError(f'Invalid canonical evaluation input: {path}')
    if not np.isfinite(data['X']).all():
        raise ValueError(f'Nonfinite input: {path}')
    if len(np.unique(data['id'])) != len(data['id']):
        raise ValueError(f'Repeated source IDs: {path}')
    return data, dict(source=str(path.relative_to(ROOT)), source_sha256=source_hash,
                       source_id_sha256=array_digest(data['id']),
                       source_y_sha256=array_digest(data['y']),
                       source_rows=len(data['y']))


def validate_frozen_sources():
    manifest = json.loads((HERE / 'input_hashes.json').read_text())
    for name in ['protocol.json', 'followup_models.py', 'prefix_stats.py']:
        if digest(HERE / name) != manifest[name]:
            raise ValueError(f'Frozen training/preprocessing source changed: {name}')


def expected_runs(protocol, cohort):
    return [(variant, seed, f'{variant}_s{seed}')
            for variant in protocol['runs_by_cohort'][cohort]
            for seed in protocol['seeds']]


def load_model(protocol, cohort, variant, seed):
    directory = HERE / 'recovered' / cohort / f'{variant}_s{seed}'
    record = json.loads((directory / 'metrics.json').read_text())
    if record.get('completed') is not True:
        raise ValueError(f'Incomplete fit cannot be evaluated: {directory}')
    for field, value in [('cohort', cohort), ('variant', variant), ('seed', seed),
                         ('protocol_sha256', digest(HERE / 'protocol.json'))]:
        if record.get(field) != value:
            raise ValueError(f'Fit identity differs: {directory}: {field}')
    path = directory / 'best.pt'
    checkpoint_hash = digest(path)
    if checkpoint_hash != record['best_sha256']:
        raise ValueError(f'Checkpoint hash differs: {path}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    for field in ['cohort', 'variant', 'seed', 'protocol_sha256', 'input_sha256',
                  'initial_state_sha256', 'code_hashes']:
        if payload['meta'].get(field) != record.get(field):
            raise ValueError(f'Checkpoint/fit metadata mismatch: {path}: {field}')
    if payload['epoch'] != record['selected_epoch'] or payload['updates'] != record['selected_updates']:
        raise ValueError(f'Checkpoint selection differs: {path}')
    if record['code_hashes']['followup_models.py'] != digest(HERE / 'followup_models.py'):
        raise ValueError('Inference model code differs from frozen training implementation')
    if record['classes'] != protocol['cohorts'][cohort]['classes']:
        raise ValueError('Class order differs')
    model = make_model(len(record['classes']), variant, seed)
    model.load_state_dict(payload['model'], strict=True)
    model.eval()
    return model, record, checkpoint_hash


def summaries(x, record, raw=None):
    if record['variant'] != 'prefix_fullstats':
        return None
    if raw is None:
        raw = prefix_statistics(x)
    mean = np.asarray(record['prefix_mean'], dtype=np.float32)
    std = np.asarray(record['prefix_std'], dtype=np.float32)
    if mean.shape != (37,) or std.shape != (37,) or np.any(std <= 0):
        raise ValueError('Invalid train-fitted prefix scaling')
    return (raw - mean) / std


@torch.inference_mode()
def parity_check(model, x, stats):
    n = min(32, len(x))
    cx = torch.tensor(x[:n], dtype=torch.float32)
    cs = None if stats is None else torch.tensor(stats[:n], dtype=torch.float32)
    cpu = model(cx, cs)
    model.to('mps')
    apple = model(cx.to('mps'), None if cs is None else cs.to('mps')).cpu()
    error = float((cpu - apple).abs().max()) if n else 0.
    if error >= .002:
        raise ValueError(f'CPU/MPS logit parity failed: {error}')
    return error


@torch.inference_mode()
def infer(model, x, y, stats=None, *, return_margins=False):
    """Keep at most 512 input flows and logits resident on MPS at a time."""
    labels, logp, margins = [], [], []
    for start in range(0, len(y), 512):
        stop = min(start + 512, len(y))
        gx = torch.tensor(x[start:stop], dtype=torch.float32, device='mps')
        gs = None if stats is None else torch.tensor(stats[start:stop], dtype=torch.float32, device='mps')
        logits = model(gx, gs).cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Nonfinite inference logits')
        lp = logits.log_softmax(1)
        labels.append(lp.argmax(1).numpy())
        if return_margins:
            top = logits.topk(2, dim=1).values
            margins.append((top[:, 0] - top[:, 1]).numpy())
        logp.append(lp[np.arange(stop-start), y[start:stop]].numpy())
    result = (np.concatenate(labels), np.concatenate(logp))
    return (*result, np.concatenate(margins)) if return_margins else result


def check_reuse(path, identity):
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    for field, value in identity.items():
        if record.get(field) != value:
            raise ValueError(f'Existing evaluation identity differs: {path}: {field}')
    if digest(path.parent / 'predictions.npz') != record['predictions_sha256']:
        raise ValueError(f'Existing evaluation predictions changed: {path}')
    return record


def gpu_lock():
    handle = (HERE / '.postprocess_gpu.lock').open('a+')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('Follow-up MPS evaluation/robustness is already running') from error
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()) + '\n')
    handle.flush()
    return handle


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError('Apple GPU MPS unavailable; no silent CPU fallback')
    lock = gpu_lock()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    validate_frozen_sources()
    protocol = json.loads((HERE / 'protocol.json').read_text())
    expected = protocol['planned_fits'] * len(MONTHS)
    out = HERE / 'evaluation'
    out.mkdir(exist_ok=True)
    code_hashes = {p.name: digest(p) for p in [Path(__file__), HERE / 'followup_models.py', HERE / 'prefix_stats.py']}
    protocol_hash = digest(HERE / 'protocol.json')
    records = []
    started = time.time()
    dump(out / 'environment.json', dict(
        torch=str(torch.__version__), numpy=str(np.__version__),
        python=platform.python_version(), platform=platform.platform(),
        device='Apple GPU MPS; 32-flow CPU inference parity per model-month only',
        cpu_threads=1, started_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=protocol_hash, code_hashes=code_hashes))
    try:
        for cohort, specification in protocol['cohorts'].items():
            if cohort not in protocol['runs_by_cohort']:
                continue
            classes = len(specification['classes'])
            runs = expected_runs(protocol, cohort)
            for month in MONTHS:
                data, source_meta = load_source(cohort, month)
                y, x = data['y'], data['X']
                lengths = (x[:, 1] != 0).sum(1)
                raw_prefix = None
                for variant, seed, run in runs:
                    model, fitted, checkpoint_hash = load_model(protocol, cohort, variant, seed)
                    identity = dict(cohort=cohort, month=month, run=run, variant=variant, seed=seed,
                                    checkpoint_sha256=checkpoint_hash, protocol_sha256=protocol_hash,
                                    code_hashes=code_hashes, **source_meta)
                    destination = out / cohort / month / run
                    destination.mkdir(parents=True, exist_ok=True)
                    reused = check_reuse(destination / 'metrics.json', identity)
                    if reused is not None:
                        records.append(reused)
                        del model
                        continue
                    if variant == 'prefix_fullstats' and raw_prefix is None:
                        raw_prefix = prefix_statistics(x)
                    stats = summaries(x, fitted, raw_prefix)
                    parity_error = parity_check(model, x, stats)
                    timer = time.perf_counter()
                    pred, true_logp = infer(model, x, y, stats)
                    seconds = time.perf_counter()-timer
                    save_npz(destination / 'predictions.npz',
                             predicted_label=pred.astype(np.uint8),
                             true_log_probability=true_logp.astype(np.float32))
                    subsets = {}
                    for name, mask in [('length_gt8', lengths > 8), ('length_le8', lengths <= 8)]:
                        subsets[name] = dict(**metrics(y[mask], pred[mask], classes),
                                             gt_cross_entropy=float(-true_logp[mask].mean()) if mask.any() else None)
                    record = dict(**identity, completed=True, classes=specification['classes'],
                                  kd=fitted['kd'], parameters=fitted['parameters'],
                                  inference_parameters=fitted['inference_parameters'],
                                  selected_epoch=fitted['selected_epoch'], selected_updates=fitted['selected_updates'],
                                  cpu_mps_logit_max_error=parity_error, inference_seconds=seconds,
                                  gt_cross_entropy=float(-true_logp.mean()),
                                  length_subsets=subsets,
                                  subset_note='Original untransformed valid packet count; fixed class set retained, support and present-class F1 reported.',
                                  predictions_sha256=digest(destination / 'predictions.npz'),
                                  prediction_alignment='Prediction order exactly matches source NPZ id/y arrays identified by hashes.',
                                  **metrics(y, pred, classes))
                    dump(destination / 'metrics.json', record)
                    records.append(record)
                    dump(out / 'status.json', dict(state='running', completed=len(records), expected=expected,
                         current=f'{cohort}/{month}/{run}', elapsed_seconds=time.time()-started))
                    print(json.dumps(dict(cohort=cohort, month=month, run=run,
                                          n=len(y), uniform_f1=record['uniform_macro_f1'], seconds=seconds)), flush=True)
                    del model, stats
                del data, x, y, raw_prefix
                torch.mps.empty_cache()
        if len(records) != expected:
            raise ValueError(f'Expected {expected} evaluations, obtained {len(records)}')
        dump(out / 'results.json', dict(completed=True, expected=expected, records=records,
             elapsed_seconds=time.time()-started, code_hashes=code_hashes,
             protocol_sha256=protocol_hash,
             scope='Inference only; same Jan/Apr/May evaluation IDs; no fitting or test-based selection.'))
        dump(out / 'status.json', dict(state='completed', completed=len(records), expected=expected,
                                      elapsed_seconds=time.time()-started))
    except Exception:
        reason = traceback.format_exc()
        dump(out / 'status.json', dict(state='failed', completed=len(records), expected=expected,
                                      reason=reason, elapsed_seconds=time.time()-started))
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()

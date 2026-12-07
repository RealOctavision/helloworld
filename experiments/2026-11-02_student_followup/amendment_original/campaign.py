"""Bounded CUDA-only follow-up fits with auditable checkpoints and exact updates.

No execution is triggered by import.  A fresh run refuses existing results;
``--resume`` only continues the same immutable protocol within its original
wall-clock deadline.  Completed fit archives omit optimizer/RNG resume payloads.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import fcntl
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from followup_models import make_model

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
KD_VARIANTS = {'hybrid_logitKD', 'hybrid_pooledKD', 'hybrid_hierKD'}
FEATURE_KD_VARIANTS = {'hybrid_pooledKD', 'hybrid_hierKD'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def state_digest(model, *, core=False):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if core and name.startswith('projection.'):
            continue
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def score(y, logits, classes):
    y = np.asarray(y, dtype=np.int64)
    pred = logits.argmax(1).numpy()
    cm = np.bincount(y * classes + pred,
                     minlength=classes * classes).reshape(classes, classes)
    support = cm.sum(1)
    denominator = cm.sum(0) + support
    f1 = np.divide(2 * np.diag(cm), denominator,
                   out=np.zeros(classes), where=denominator > 0)
    equal = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float),
                      where=support[:, None] > 0)
    equal_denominator = equal.sum(0) + equal.sum(1)
    equal_f1 = np.divide(2 * np.diag(equal), equal_denominator,
                         out=np.zeros(classes), where=equal_denominator > 0)
    return dict(n=len(y), macro_f1=float(f1.mean()),
                accuracy=float(np.mean(y == pred)),
                uniform_macro_f1=float(equal_f1.mean()),
                balanced_accuracy=float(np.diag(equal).mean()),
                gt_cross_entropy=float(F.cross_entropy(
                    logits, torch.tensor(y, dtype=torch.long))),
                confusion=cm.tolist(), support=support.tolist(),
                recall=np.diag(equal).tolist(), per_class_f1=f1.tolist())


def selection_key(metrics, epoch):
    return (metrics['macro_f1'], -metrics['gt_cross_entropy'], -epoch)


def fit_schedule(n, variant_config, training):
    """Equal-update controls change data exposure, not the update target."""
    batch = int(variant_config.get('batch_size', training.get('batch_size', 128)))
    epochs = int(variant_config.get('epochs', 50))
    if batch < 1 or epochs < 1 or n < 1:
        raise ValueError('Batch, epochs, and training count must be positive')
    steps_per_pass = math.ceil(n / batch)
    reference_steps = math.ceil(n / 128)
    matched = bool(variant_config.get('match_updates', False))
    default_total = reference_steps * 50 if matched else steps_per_pass * epochs
    total = int(variant_config.get('max_updates', default_total))
    warm_epochs = int(training.get('warmup_epochs', 5))
    warm = (reference_steps if matched else steps_per_pass) * warm_epochs
    if not 0 < warm < total:
        raise ValueError(f'Invalid warmup/total updates: {warm}/{total}')
    return dict(batch_size=batch, requested_epochs=epochs,
                updates_per_full_pass=steps_per_pass, total_updates=total,
                warmup_updates=warm, match_updates=matched,
                reference_batch_size=128, reference_epochs=50,
                maximum_passes=math.ceil(total / steps_per_pass))


def lr_factor(update, warm, total):
    if update < warm:
        return (update + 1) / warm
    phase = min(update - warm, total - warm) / (total - warm)
    return .5 * (1 + math.cos(math.pi * phase))


@torch.inference_mode()
def predict(model, x, stats=None):
    model.eval()
    return torch.cat([model(x[i:i + 512],
                            None if stats is None else stats[i:i + 512]).cpu()
                      for i in range(0, len(x), 512)])


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def atomic_torch_save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def save_weights(path, model, meta, epoch, updates):
    atomic_torch_save(path, dict(model=cpu_tree(model.state_dict()), meta=meta,
                                epoch=epoch, updates=updates))


def save_resume(path, model, optimizer, scheduler, meta, cursor, history,
                best_key, elapsed_seconds):
    best_path = path.parent / 'best.pt'
    best_payload = (torch.load(best_path, map_location='cpu', weights_only=True)
                    if best_path.exists() else None)
    atomic_torch_save(path, dict(
        model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
        scheduler=scheduler.state_dict(), meta=meta, cursor=cursor,
        history=history, best_key=best_key, best_payload=best_payload,
        elapsed_seconds=elapsed_seconds,
        rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all()))


def stats_inputs(train, validation, variant):
    if variant != 'prefix_fullstats':
        return None, None, {}
    a = np.asarray(train['prefix_stats37'], dtype=np.float32)
    b = np.asarray(validation['prefix_stats37'], dtype=np.float32)
    if a.shape != (len(train['y']), 37) or b.shape != (len(validation['y']), 37):
        raise ValueError('prefix_stats37 must have 37 columns for every flow')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Nonfinite prefix statistics')
    mean = a.mean(0)
    std = a.std(0)
    std[std < 1e-8] = 1
    return ((a - mean) / std, (b - mean) / std,
            dict(prefix_mean=mean.tolist(), prefix_std=std.tolist(),
                 summary_scaling='Mean/std fitted to this January training split only'))


def expected_initial(protocol, cohort, seed, variant):
    refs = protocol.get('initial_refs', {})
    result = refs.get(cohort, {}).get(str(seed), {}).get(variant)
    if result:
        return result
    for row in protocol.get('preflight_checks', []):
        if (row.get('cohort'), row.get('seed'), row.get('variant', 'baseline')) == (
                cohort, seed, variant):
            return row.get('initial_state_sha256')
    return None


def load_feature_targets(cohort, seed, train):
    path = HERE / 'teacher_features' / f'{cohort}_s{seed}.npz'
    targets = dict(np.load(path, allow_pickle=False))
    if not np.array_equal(targets['id'], train['id']):
        raise ValueError('Teacher feature IDs do not match ordered training IDs')
    if targets['pooled'].shape != (len(train['y']), 448):
        raise ValueError('Teacher pooled feature shape differs')
    if targets['attentions'].shape != (len(train['y']), 2, 30):
        raise ValueError('Teacher attention feature shape differs')
    for field in ['pooled', 'attentions']:
        if not np.isfinite(targets[field]).all():
            raise ValueError(f'Nonfinite teacher targets: {field}')
    if 'logits' in targets:
        if targets['logits'].shape != train['teacher_logits'].shape:
            raise ValueError('Teacher logit shape differs')
        error = float(np.max(np.abs(targets['logits'] - train['teacher_logits'])))
        if error > .002:
            raise ValueError(f'Teacher feature/logit cache mismatch: {error}')
    else:
        error = None
    return targets, dict(teacher_features_sha256=digest(path),
                         teacher_checkpoint_sha256=str(targets['teacher_sha256'].item()),
                         teacher_cache_logit_max_error=error)


def loss_components(logits, features, y, teacher_logits, pooled, attention,
                    variant, settings):
    ce = F.cross_entropy(logits, y)
    terms = {'ce': ce}
    loss = ce
    if variant in KD_VARIANTS:
        alpha = float(settings.get('alpha', .5))
        temperature = float(settings.get('T', 1))
        kl = F.kl_div(F.log_softmax(logits / temperature, 1),
                      F.softmax(teacher_logits / temperature, 1),
                      reduction='batchmean') * temperature * temperature
        terms['kl'] = kl
        loss = (1 - alpha) * ce + alpha * kl
    if variant in FEATURE_KD_VARIANTS:
        feature_loss = (1 - F.cosine_similarity(features['projected'], pooled,
                                               dim=1, eps=1e-8)).mean()
        terms['pooled_feature'] = feature_loss
        loss = loss + float(settings.get('pooled_weight', .1)) * feature_loss
    if variant == 'hybrid_hierKD':
        attention_loss = ((features['attentions'] - attention) ** 2).sum(-1).mean()
        terms['attention_feature'] = attention_loss
        loss = loss + float(settings.get('attention_weight', .1)) * attention_loss
    terms['total'] = loss
    return loss, terms


def validate_completed(path, meta, schedule):
    result = json.loads(path.read_text())
    for field in ['protocol_sha256', 'input_sha256', 'validation_input_sha256',
                  'code_hashes', 'initial_state_sha256', 'variant', 'seed', 'cohort']:
        if result.get(field) != meta.get(field):
            raise ValueError(f'Completed fit metadata changed: {path}: {field}')
    if result.get('completed_updates') != schedule['total_updates']:
        raise ValueError(f'Completed fit update count differs: {path}')
    for name, key in [('best.pt', 'best_sha256'), ('last.pt', 'last_sha256'),
                      ('history.json', 'history_sha256'),
                      ('training_predictions.npz', 'training_predictions_sha256'),
                      ('validation_predictions.npz', 'validation_predictions_sha256')]:
        if digest(path.parent / name) != result[key]:
            raise ValueError(f'Completed checkpoint changed: {path.parent / name}')
    return result


def fit(cohort, seed, variant, protocol, deadline, *, resume=False):
    train_path = HERE / 'inputs' / f'{cohort}_s{seed}.npz'
    validation_path = HERE / 'inputs' / f'{cohort}_validation.npz'
    train = dict(np.load(train_path, allow_pickle=False))
    validation = dict(np.load(validation_path, allow_pickle=False))
    classes = len(protocol['cohorts'][cohort]['classes'])
    config = protocol['variants'][variant]
    training = protocol['training']
    schedule = fit_schedule(len(train['y']), config, training)
    name = f'{variant}_s{seed}'
    out = OUT / cohort / name
    if out.exists() and not resume:
        raise FileExistsError(f'Refuse overwriting existing run: {out}')
    out.mkdir(parents=True, exist_ok=resume)
    for data in [train, validation]:
        if data['X'].shape != (len(data['y']), 3, 30):
            raise ValueError('Invalid canonical PPI shape')
        if not np.isfinite(data['X']).all():
            raise ValueError('Nonfinite PPI inputs')
        if np.any(data['y'] < 0) or np.any(data['y'] >= classes):
            raise ValueError('Labels outside cohort')
    if len(np.intersect1d(train['id'], validation['id'])):
        raise ValueError('Training and validation source IDs overlap')
    train_stats, validation_stats, summary_meta = stats_inputs(train, validation, variant)
    model = make_model(classes, variant, seed).cuda()
    initial = state_digest(model)
    initial_core = state_digest(model, core=True)
    expected = expected_initial(protocol, cohort, seed, variant)
    if expected is not None and initial != expected:
        raise ValueError(f'Unexpected initial state: {cohort}/{name}')
    kd = variant in KD_VARIANTS
    features = None
    teacher_meta = {}
    # Read teacher provenance for logit-only KD too, so all KD variants identify
    # the exact same matched teacher rather than merely trusting an array shape.
    if kd:
        features, teacher_meta = load_feature_targets(cohort, seed, train)
    settings = protocol.get('kd', {})
    all_parameters = sum(p.numel() for p in model.parameters())
    adapter_parameters = sum(p.numel() for n, p in model.named_parameters()
                             if n.startswith('projection.'))
    meta = dict(cohort=cohort, seed=seed, variant=variant, kd=kd,
                classes=protocol['cohorts'][cohort]['classes'],
                epochs=schedule['requested_epochs'], schedule=schedule,
                initial_state_sha256=initial, initial_core_sha256=initial_core,
                parameters=all_parameters, inference_parameters=all_parameters-adapter_parameters,
                training_adapter_parameters=adapter_parameters,
                protocol_sha256=digest(HERE / 'protocol.json'),
                input_sha256=digest(train_path), validation_input_sha256=digest(validation_path),
                code_hashes={p.name: digest(p) for p in [HERE / 'campaign.py', HERE / 'followup_models.py']},
                device=torch.cuda.get_device_name(), precision='FP32',
                alpha=float(settings.get('alpha', .5)) if kd else 0.,
                T=float(settings.get('T', 1)),
                pooled_weight=float(settings.get('pooled_weight', .1)) if variant in FEATURE_KD_VARIANTS else 0.,
                attention_weight=float(settings.get('attention_weight', .1)) if variant == 'hybrid_hierKD' else 0.,
                **summary_meta, **teacher_meta)
    if (out / 'metrics.json').exists():
        return validate_completed(out / 'metrics.json', meta, schedule)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training.get('lr', .003)),
                                  weight_decay=float(training.get('weight_decay', .0001)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda t: lr_factor(t, schedule['warmup_updates'], schedule['total_updates']))
    x = torch.tensor(train['X'], dtype=torch.float32, device='cuda')
    y = torch.tensor(train['y'], dtype=torch.long, device='cuda')
    vx = torch.tensor(validation['X'], dtype=torch.float32, device='cuda')
    tx = None if train_stats is None else torch.tensor(train_stats, device='cuda')
    vs = None if validation_stats is None else torch.tensor(validation_stats, device='cuda')
    tl = torch.tensor(train['teacher_logits'], dtype=torch.float32, device='cuda') if kd else None
    pooled = torch.tensor(features['pooled'], dtype=torch.float32, device='cuda') if variant in FEATURE_KD_VARIANTS else None
    attention = torch.tensor(features['attentions'], dtype=torch.float32, device='cuda') if variant == 'hybrid_hierKD' else None
    cursor = dict(epoch=0, next_batch=0, updates=0, examples_seen=0,
                  pass_examples=0, pass_batches=0, loss_sums={})
    history, best_key, prior_seconds = [], None, 0.
    torch.manual_seed(seed + 30000)
    if resume and (out / 'resume.pt').exists():
        payload = torch.load(out / 'resume.pt', map_location='cpu', weights_only=True)
        if payload['meta'] != meta:
            raise ValueError(f'Resume metadata differs: {out}')
        model.load_state_dict(payload['model'], strict=True)
        optimizer.load_state_dict(payload['optimizer'])
        scheduler.load_state_dict(payload['scheduler'])
        cursor = payload['cursor']
        history = payload['history']
        best_key = None if payload['best_key'] is None else tuple(payload['best_key'])
        prior_seconds = float(payload['elapsed_seconds'])
        # Roll back an uncommitted best.pt write if interruption fell between
        # best selection and the atomic resume transaction.
        if payload['best_payload'] is not None:
            atomic_torch_save(out / 'best.pt', payload['best_payload'])
        torch.set_rng_state(payload['rng_cpu'])
        torch.cuda.set_rng_state_all(payload['rng_cuda'])
        # resume.pt is the transaction source if an interruption occurred between
        # writing it and exporting history.json.
        dump(out / 'history.json', history)
    elif resume and any(out.iterdir()):
        raise ValueError(f'Partial run has no resumable checkpoint: {out}')
    start = time.perf_counter()

    def elapsed():
        return prior_seconds + time.perf_counter() - start

    def checkpoint():
        save_weights(out / 'last.pt', model, meta, cursor['epoch'], cursor['updates'])
        save_resume(out / 'resume.pt', model, optimizer, scheduler, meta, cursor,
                    history, best_key, elapsed())
        dump(out / 'history.json', history)

    checkpoint()  # A time-bound stop before the first gradient step is resumable.
    while cursor['updates'] < schedule['total_updates']:
        epoch = cursor['epoch']
        permutation = torch.randperm(len(y), generator=torch.Generator().manual_seed(
            seed * 100000 + epoch)).cuda()
        batches = permutation.split(schedule['batch_size'])
        model.train()
        for batch_number in range(cursor['next_batch'], len(batches)):
            if cursor['updates'] >= schedule['total_updates']:
                break
            if time.time() >= deadline:
                checkpoint()
                raise TimeoutError('Original GPU campaign wall-clock limit reached; checkpoint preserved')
            ii = batches[batch_number]
            optimizer.zero_grad(set_to_none=True)
            if variant in FEATURE_KD_VARIANTS:
                logits, student_features = model(x[ii], None if tx is None else tx[ii],
                                                 return_features=True)
            else:
                logits = model(x[ii], None if tx is None else tx[ii])
                student_features = None
            loss, terms = loss_components(logits, student_features, y[ii],
                                           None if tl is None else tl[ii],
                                           None if pooled is None else pooled[ii],
                                           None if attention is None else attention[ii],
                                           variant, settings)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            loss.backward()
            gradients = [torch.isfinite(p.grad).all() for p in model.parameters()
                         if p.grad is not None]
            if not gradients or not torch.stack(gradients).all():
                raise FloatingPointError('Missing or nonfinite gradients')
            optimizer.step()
            scheduler.step()
            cursor['updates'] += 1
            cursor['examples_seen'] += len(ii)
            cursor['pass_examples'] += len(ii)
            cursor['pass_batches'] += 1
            cursor['next_batch'] = batch_number + 1
            for field, value in terms.items():
                cursor['loss_sums'][field] = cursor['loss_sums'].get(field, 0.) + float(value.detach()) * len(ii)
        complete_pass = cursor['next_batch'] == len(batches)
        epoch_number = epoch + 1
        validation_logits = predict(model, vx, vs)
        validation_score = score(validation['y'], validation_logits, classes)
        losses = {k: v / cursor['pass_examples'] for k, v in cursor['loss_sums'].items()}
        history.append(dict(epoch=epoch_number, complete_pass=complete_pass,
                            pass_fraction=cursor['pass_examples'] / len(y),
                            pass_examples=cursor['pass_examples'],
                            pass_updates=cursor['pass_batches'],
                            examples_seen=cursor['examples_seen'],
                            updates=cursor['updates'], train_loss=losses['total'],
                            loss_components=losses, validation=validation_score))
        candidate_key = selection_key(validation_score, epoch_number)
        if best_key is None or candidate_key > best_key:
            best_key = candidate_key
            save_weights(out / 'best.pt', model, meta, epoch_number, cursor['updates'])
        cursor.update(epoch=epoch_number, next_batch=0, pass_examples=0,
                      pass_batches=0, loss_sums={})
        checkpoint()
        dump(OUT / 'status.json', dict(
            state='running', cohort=cohort, run=name, epoch=epoch_number,
            epochs=schedule['maximum_passes'], updates=cursor['updates'],
            target_updates=schedule['total_updates'],
            completed_fits=len(list(OUT.glob('*/*/metrics.json'))),
            elapsed_fit_seconds=elapsed(), deadline_unix=deadline))
    last_training = score(train['y'], predict(model, x, tx), classes)
    payload = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
    model.load_state_dict(payload['model'], strict=True)
    validation_logits = predict(model, vx, vs)
    training_logits = predict(model, x, tx)
    np.savez_compressed(out / 'validation_predictions.npz', id=validation['id'],
                        y=validation['y'], logits=validation_logits.numpy())
    np.savez_compressed(out / 'training_predictions.npz', id=train['id'],
                        y=train['y'], logits=training_logits.numpy())
    result = dict(**meta, completed=True, selected_epoch=payload['epoch'],
                  selected_updates=payload['updates'], completed_updates=cursor['updates'],
                  completed_passes=sum(int(r['complete_pass']) for r in history),
                  evaluated_passes=len(history), examples_seen=cursor['examples_seen'],
                  training=score(train['y'], training_logits, classes),
                  validation=score(validation['y'], validation_logits, classes),
                  last_training=last_training, elapsed_seconds=elapsed(),
                  best_sha256=digest(out / 'best.pt'), last_sha256=digest(out / 'last.pt'),
                  history_sha256=digest(out / 'history.json'),
                  training_predictions_sha256=digest(out / 'training_predictions.npz'),
                  validation_predictions_sha256=digest(out / 'validation_predictions.npz'))
    dump(out / 'metrics.json', result)
    print(json.dumps(dict(completed=name, cohort=cohort,
                           validation_f1=result['validation']['macro_f1'],
                           train_accuracy=result['training']['accuracy'],
                           updates=cursor['updates'], examples_seen=cursor['examples_seen'],
                           seconds=result['elapsed_seconds'])), flush=True)
    return result


def archive(cohort):
    directory = OUT / cohort
    if not directory.exists():
        return
    paths = []
    for path in sorted(directory.rglob('*')):
        if not path.is_file() or path.name.endswith('.tmp'):
            continue
        if path.name == 'resume.pt' and (path.parent / 'metrics.json').exists():
            continue
        paths.append(path)
    hashes = {str(p.relative_to(OUT)): digest(p) for p in paths}
    archives = HERE / 'archives'
    archives.mkdir(exist_ok=True)
    path = archives / f'{cohort}.zip'
    temporary = path.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for source in paths:
            bundle.write(source, str(source.relative_to(OUT)))
        bundle.writestr('file_hashes.json', json.dumps(hashes, sort_keys=True))
    temporary.replace(path)
    dump(path.with_suffix('.zip.json'), dict(bytes=path.stat().st_size,
                                           sha256=digest(path), files=len(paths)))


def operations_archive():
    paths = [p for p in OUT.iterdir() if p.is_file()
             and not p.name.startswith('.') and not p.name.endswith('.tmp')]
    paths += [HERE / name for name in ['campaign.log', 'protocol.json',
                                       'input_hashes.json', 'followup_models.py', 'campaign.py']
              if (HERE / name).exists()]
    archives = HERE / 'archives'
    archives.mkdir(exist_ok=True)
    path = archives / 'operations.zip'
    temporary = path.with_suffix('.zip.tmp')
    hashes = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for source in paths:
            # Prefix operational result records to avoid any filename collision.
            name = ('results/' if source.parent == OUT else '') + source.name
            bundle.write(source, name)
            hashes[name] = digest(source)
        bundle.writestr('file_hashes.json', json.dumps(hashes, sort_keys=True))
    temporary.replace(path)
    dump(path.with_suffix('.zip.json'), dict(bytes=path.stat().st_size,
                                           sha256=digest(path), files=len(hashes)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true',
                        help='Resume identical protocol within original absolute deadline')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; CPU neural training is forbidden')
    protocol = json.loads((HERE / 'protocol.json').read_text())
    manifest = json.loads((HERE / 'input_hashes.json').read_text())
    for relative, expected in manifest.items():
        path = HERE / relative
        if path.resolve().is_relative_to(HERE.resolve()) is False:
            raise ValueError(f'Input manifest path escapes experiment: {relative}')
        if digest(path) != expected:
            raise ValueError(f'Input hash mismatch: {relative}')
    expected_fits = sum(len(v) * len(protocol['seeds'])
                        for v in protocol['runs_by_cohort'].values())
    if expected_fits != protocol['planned_fits']:
        raise ValueError('Protocol planned fit count differs from explicit run list')
    if OUT.exists() and not args.resume:
        raise FileExistsError('Refuse duplicate campaign/output overwrite; explicit --resume required')
    if args.resume and not OUT.exists():
        raise FileNotFoundError('Cannot resume a campaign that has not started')
    OUT.mkdir(exist_ok=args.resume)
    # Advisory OS lock is released on process exit, including a crash.  It
    # prevents --resume from running concurrently with a live campaign.
    lock_handle = (OUT / '.campaign.lock').open('a+')
    try:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError('A campaign process is already active; refuse concurrent resume') from error
    lock_handle.seek(0)
    lock_handle.truncate()
    lock_handle.write(str(os.getpid()) + '\n')
    lock_handle.flush()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    identity = dict(protocol_sha256=digest(HERE / 'protocol.json'),
                    input_manifest_sha256=digest(HERE / 'input_hashes.json'),
                    code_hashes={p.name: digest(p) for p in [HERE / 'campaign.py', HERE / 'followup_models.py']})
    campaign_path = OUT / 'campaign_state.json'
    if args.resume:
        campaign_state = json.loads(campaign_path.read_text())
        for field, value in identity.items():
            if campaign_state[field] != value:
                raise ValueError(f'Resume campaign identity changed: {field}')
    else:
        started = time.time()
        campaign_state = dict(**identity, started_unix=started,
                              deadline_unix=started + int(protocol['maximum_gpu_training_seconds']),
                              started_utc=datetime.now(timezone.utc).isoformat(),
                              planned_fits=expected_fits)
        dump(campaign_path, campaign_state)
        dump(OUT / 'environment.json', dict(torch=str(torch.__version__),
             numpy=str(np.__version__), python=platform.python_version(),
             cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
             started_utc=campaign_state['started_utc'], precision='FP32', tf32=False,
             deterministic=True, cpu_threads=1, **identity))
        for command, name in [(['nvidia-smi'], 'nvidia-smi.txt'),
                              ([sys.executable, '-m', 'pip', 'freeze'], 'pip-freeze.txt')]:
            result = subprocess.run(command, text=True, capture_output=True, check=False)
            (OUT / name).write_text(result.stdout + '\n' + result.stderr)
    deadline = campaign_state['deadline_unix']
    try:
        for cohort, variants in protocol['runs_by_cohort'].items():
            if cohort not in protocol['cohorts']:
                raise ValueError(f'Unknown cohort in run list: {cohort}')
            for variant in variants:
                for seed in protocol['seeds']:
                    completed_path = OUT / cohort / f'{variant}_s{seed}' / 'metrics.json'
                    if time.time() >= deadline and not (args.resume and completed_path.exists()):
                        raise TimeoutError('Original GPU campaign deadline reached before next fit')
                    fit(cohort, seed, variant, protocol, deadline, resume=args.resume)
                archive(cohort)
        state, reason = 'completed', None
    except Exception as error:
        state = 'budget_stopped' if isinstance(error, TimeoutError) else 'failed'
        reason = traceback.format_exc()
        print(reason, flush=True)
        for cohort in protocol['runs_by_cohort']:
            archive(cohort)
    dump(OUT / 'status.json', dict(
        state=state, reason=reason, completed_fits=len(list(OUT.glob('*/*/metrics.json'))),
        expected_fits=expected_fits, elapsed_seconds=time.time()-campaign_state['started_unix'],
        deadline_unix=deadline, finished_utc=datetime.now(timezone.utc).isoformat()))
    operations_archive()
    print('TERMINAL', json.dumps(json.loads((OUT / 'status.json').read_text())), flush=True)
    return 0 if state == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

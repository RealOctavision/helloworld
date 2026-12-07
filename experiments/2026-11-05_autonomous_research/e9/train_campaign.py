"""Portable, bounded matched-update research fits; no execution on import.

CLI: python train_campaign.py --protocol protocol.json --device cuda --output results
Use --resume only with the identical protocol, sources, data and device type.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import signal
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from models import Teacher, augment, make_student, make_teacher, objective

HERE = Path(__file__).resolve().parent
STOP_REQUESTED = False


def utc():
    return datetime.now(timezone.utc).isoformat()


def timestamp(value):
    parsed = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if parsed.tzinfo is None:
        raise ValueError('Deadlines must include a timezone')
    return parsed.timestamp()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def array_digest(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode()); h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    temporary.replace(path)


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return value


def save_torch(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(cpu_tree(value), temporary); temporary.replace(path)


def resolve(base, name):
    path = (base/name).resolve()
    # A bundle may use absolute data paths, but output/job paths never do.
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def load_data(path, classes):
    with np.load(path, allow_pickle=False) as source:
        data = {k: source[k] for k in source.files}
    x, y, ids = data['X'], data['y'], data['id']
    if x.dtype != np.float32 or x.shape != (len(y), 3, 30) or not np.isfinite(x).all():
        raise ValueError('Expected finite float32 canonical X[N,3,30]')
    if y.ndim != 1 or ids.shape != y.shape or y.dtype.kind not in 'iu' or ids.dtype.kind not in 'iu':
        raise ValueError('Expected integer y/id vectors')
    if len(y) == 0 or np.any(y < 0) or np.any(y >= classes) or len(np.unique(ids)) != len(ids):
        raise ValueError('Empty data, invalid labels, or duplicated source IDs')
    valid = x[:, 1] != 0
    if not np.isin(x[:, 1], [-1, 0, 1]).all() or np.any(x[:, 0] < 0) or np.any(x[:, 0] > 65000):
        raise ValueError('Canonical IPT/direction contract violated')
    if np.any(x[:, 2][valid] < 1) or np.any(x[:, 2][valid] > 1500) or np.any(x.transpose(0, 2, 1)[~valid] != 0):
        raise ValueError('Canonical active-size/padding contract violated')
    if np.any(x[:, 2] != np.floor(x[:, 2])):
        raise ValueError('Packet-size embedding requires integer canonical sizes')
    return data


def exact_keys(x):
    a = np.ascontiguousarray(x).reshape(len(x), -1)
    return a.view(np.dtype((np.void, a.dtype.itemsize*a.shape[1]))).reshape(-1)


def score(y, logits, classes):
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite evaluation logits')
    pred = logits.argmax(1).numpy()
    cm = np.bincount(y*classes+pred, minlength=classes*classes).reshape(classes, classes)
    support, predicted = cm.sum(1), cm.sum(0)
    den = support+predicted
    f1 = np.divide(2*np.diag(cm), den, out=np.zeros(classes), where=den > 0)
    equal = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float), where=support[:, None] > 0)
    eqden = equal.sum(0)+equal.sum(1)
    eqf1 = np.divide(2*np.diag(equal), eqden, out=np.zeros(classes), where=eqden > 0)
    return dict(n=len(y), macro_f1=float(f1.mean()), uniform_macro_f1=float(eqf1.mean()),
                accuracy=float(np.mean(pred == y)),
                gt_cross_entropy=float(F.cross_entropy(logits, torch.as_tensor(y, dtype=torch.long))),
                confusion=cm.tolist(), support=support.tolist(), per_class_f1=f1.tolist())


@torch.inference_mode()
def predict(model, x, batch=512):
    model.eval()
    return torch.cat([model(x[i:i+batch]).cpu() for i in range(0, len(x), batch)])


def selection_key(metrics, updates, metric):
    return metrics[metric], -metrics['gt_cross_entropy'], -updates


def lr_factor(update, warm, horizon):
    if update < warm:
        return (update+1)/warm
    return .5*(1+math.cos(math.pi*min(update-warm, horizon-warm)/(horizon-warm)))


def weights_for(y, classes, gamma):
    counts = np.bincount(y, minlength=classes)
    if np.any(counts == 0) or not 0 <= gamma <= 1:
        raise ValueError('Every training class needs support; gamma must be in [0,1]')
    weights = counts.astype(np.float64)**(-gamma)
    return counts, (weights/weights.mean()).astype(np.float32)


def archive_fit(directory):
    archive = directory.parent/(directory.name+'.zip')
    temporary = archive.with_suffix('.zip.tmp')
    files = [p for p in sorted(directory.iterdir()) if p.is_file() and not p.name.endswith('.tmp')]
    hashes = {p.name: digest(p) for p in files}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, directory.name+'/'+path.name)
        bundle.writestr(directory.name+'/file_hashes.json', json.dumps(hashes, sort_keys=True))
    temporary.replace(archive)
    dump(archive.with_suffix('.zip.json'), dict(path=archive.name, bytes=archive.stat().st_size,
                                               sha256=digest(archive), files=len(files), utc=utc()))


def validate_protocol(protocol):
    if len(protocol['classes']) != len(set(protocol['classes'])):
        raise ValueError('Duplicate class labels')
    d = protocol['deadlines']
    deadlines = {k: timestamp(d[k]) for k in ['no_new_job_utc', 'training_stop_utc', 'recovery_deadline_utc']}
    if not deadlines['no_new_job_utc'] <= deadlines['training_stop_utc'] < deadlines['recovery_deadline_utc']:
        raise ValueError('Deadlines are out of order')
    ids = [j['id'] for j in protocol['jobs']]
    if len(ids) != len(set(ids)) or any(Path(s).name != s or s in ['', '.', '..'] for s in ids):
        raise ValueError('Job IDs must be unique safe directory names')
    for job in protocol['jobs']:
        if job['variant'] not in ['teacher', 'ce', 'kd']:
            raise ValueError('Unsupported variant')
        if not 0 < int(job['warmup_updates']) < int(job['max_updates']):
            raise ValueError('Invalid warmup/update budget')
        if min(int(job[k]) for k in ['batch_size', 'eval_every', 'checkpoint_every']) < 1:
            raise ValueError('Positive batch/evaluation/checkpoint cadence required')
        if job.get('selection_metric', 'macro_f1') not in ['macro_f1', 'uniform_macro_f1']:
            raise ValueError('Unknown validation selection metric')
        points = job['evaluation_updates']
        if points != sorted(set(points)) or not points or points[0] < 1 or points[-1] != job['max_updates']:
            raise ValueError('Explicit evaluation schedule must be unique/sorted/end at max_updates')
        if job['checkpoint_updates'] != points:
            raise ValueError('Every selected evaluation candidate must have a retained checkpoint')
        if job['variant'] == 'teacher' and not job.get('pretrained_path'):
            raise ValueError('Teacher must initialize from frozen public checkpoint')
        if job['variant'] == 'kd':
            dependency = next((j for j in protocol['jobs'] if j['id'] == job.get('teacher_job')), None)
            if dependency is None or dependency['variant'] != 'teacher' or dependency['seed'] != job['seed']:
                raise ValueError('KD requires completed matched teacher job')
            if ids.index(dependency['id']) >= ids.index(job['id']):
                raise ValueError('Teacher dependency must precede KD in frozen protocol')
            for key in ['train_path', 'validation_path']:
                if dependency[key] != job[key]:
                    raise ValueError('Teacher/KD input paths differ')
    return deadlines


def fit(job, protocol, base, output, device, *, resume=False, stop_after_updates=None):
    """One exact-budget fit. stop_after_updates is only a deterministic smoke hook."""
    deadlines = validate_protocol(protocol)
    directory = output/job['id']
    if directory.exists() and not resume:
        raise FileExistsError('Refuse overwriting '+str(directory))
    classes, seed = len(protocol['classes']), int(job['seed'])
    train_path, val_path = resolve(base, job['train_path']), resolve(base, job['validation_path'])
    train, val = load_data(train_path, classes), load_data(val_path, classes)
    if np.intersect1d(train['id'], val['id']).size:
        raise ValueError('Train/validation source-ID overlap')
    if np.intersect1d(exact_keys(train['X']), exact_keys(val['X'])).size:
        raise ValueError('Train/validation canonical PPI overlap')
    counts, class_weights = weights_for(train['y'], classes, float(job.get('gamma', 1.)))
    pretrained_file = None
    if job['variant'] == 'teacher':
        pretrained_path = resolve(base, job['pretrained_path'])
        if digest(pretrained_path) != job['pretrained_sha256']:
            raise ValueError('Public pretrained weight hash differs')
        model = make_teacher(classes, seed, pretrained_path)
        pretrained_file = dict(path=job['pretrained_path'], sha256=digest(pretrained_path))
    else:
        model = make_student(classes, seed)
    initial_file = None
    if job.get('initial_checkpoint'):
        path = resolve(base, job['initial_checkpoint'])
        cp = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(cp.get('model', cp), strict=True)
        initial_file = dict(path=job['initial_checkpoint'], sha256=digest(path))
    initial_hash = state_digest(model)
    if job.get('expected_initial_state_sha256', initial_hash) != initial_hash:
        raise ValueError('Initial model hash differs from frozen protocol')
    train_hashes = dict(training_id_sha256=array_digest(train['id']), training_ppi_sha256=array_digest(train['X']),
                        training_y_sha256=array_digest(train['y']))
    teacher, teacher_meta = None, None
    if job['variant'] == 'kd':
        dependency = next(j for j in protocol['jobs'] if j['id'] == job['teacher_job'])
        teacher_directory = output/job['teacher_job']
        teacher_metrics_path = teacher_directory/'metrics.json'
        if not teacher_metrics_path.is_file():
            raise ValueError('KD dependency has no completed teacher metrics')
        completed = json.loads(teacher_metrics_path.read_text())
        if not completed['completed'] or completed['completed_updates'] != dependency['max_updates']:
            raise ValueError('KD cannot use incomplete teacher')
        teacher_path = teacher_directory/'best.pt'
        if digest(teacher_path) != completed['artifact_sha256']['best.pt']:
            raise ValueError('Selected teacher checkpoint hash differs from completion record')
        cp = torch.load(teacher_path, map_location='cpu', weights_only=True)
        tm = cp['meta']
        if tm != completed['identity'] or tm['job'] != dependency:
            raise ValueError('Selected teacher dependency identity differs')
        if cp['updates'] != completed['selected_updates']:
            raise ValueError('Teacher selected update differs')
        if tm['protocol_sha256'] != hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest():
            raise ValueError('Teacher belongs to different formal/smoke protocol')
        for key, value in train_hashes.items():
            if tm[key] != value:
                raise ValueError('Teacher/KD training array identity differs: '+key)
        if tm['validation_file_sha256'] != digest(val_path) or tm['validation_id_sha256'] != array_digest(val['id']):
            raise ValueError('Teacher/KD validation identity differs')
        if tm['classes'] != protocol['classes'] or tm['job']['seed'] != seed:
            raise ValueError('Teacher class order/seed differs')
        for name, expected in tm['code_hashes'].items():
            if digest(HERE/name) != expected:
                raise ValueError('Teacher training source differs: '+name)
        teacher = Teacher(classes)
        teacher.load_state_dict(cp['model'], strict=True)
        teacher.to(device).eval().requires_grad_(False)
        teacher_meta = dict(path=str(Path(job['teacher_job'])/'best.pt'), sha256=digest(teacher_path),
                            completion_sha256=digest(teacher_metrics_path), original_meta=tm,
                            selected_updates=cp['updates'])
    meta = dict(job=job, classes=protocol['classes'], device_type=device.type,
                protocol_sha256=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                code_hashes={n: digest(HERE/n) for n in ['train_campaign.py', 'models.py']},
                train_file_sha256=digest(train_path), validation_file_sha256=digest(val_path),
                **train_hashes, validation_id_sha256=array_digest(val['id']),
                training_rows=len(train['y']), validation_rows=len(val['y']),
                training_class_counts=counts.tolist(), training_class_weights=class_weights.tolist(),
                initial_state_sha256=initial_hash, initial_file=initial_file, pretrained_file=pretrained_file, teacher=teacher_meta,
                parameters=sum(p.numel() for p in model.parameters()),
                loss='Per-example label-weighted CE and optional T^2 KL; shared sum(weight[y]) denominator',
                augmentation='One integer SIZE U[-16,16], valid packets only, clip[1,1500]; dedicated seed+40000 RNG',
                permutation='CPU randperm seed*100000+pass index; paired across job variants',
                torch_version=str(torch.__version__))
    directory.mkdir(parents=True, exist_ok=resume)
    if (directory/'metrics.json').exists():
        record = json.loads((directory/'metrics.json').read_text())
        if record['identity'] != meta or not record['completed']:
            raise ValueError('Existing completed fit identity changed')
        for name, expected in record['artifact_sha256'].items():
            if digest(directory/name) != expected:
                raise ValueError('Completed artifact changed: '+name)
        return record
    if not resume or not (directory/'identity.json').exists():
        dump(directory/'identity.json', meta)
        save_torch(directory/'initial.pt', dict(model=model.state_dict(), meta=meta))
    elif json.loads((directory/'identity.json').read_text()) != meta:
        raise ValueError('Resume identity changed')
    model.to(device)
    x = torch.tensor(train['X'], device=device); y = torch.tensor(train['y'], dtype=torch.long, device=device)
    vx = torch.tensor(val['X'], device=device); weights = torch.tensor(class_weights, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(job['lr']), weight_decay=float(job.get('weight_decay', .0001)))
    total, warm = int(job['max_updates']), int(job['warmup_updates'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda u: lr_factor(u, warm, total))
    torch.manual_seed(seed+30000)
    augmentation_rng = torch.Generator(device=device).manual_seed(seed+40000)
    cursor = dict(pass_index=0, next_batch=0, updates=0, examples_seen=0)
    history, best_key, best_payload, prior_seconds = [], None, None, 0.
    if resume and (directory/'resume.pt').exists():
        cp = torch.load(directory/'resume.pt', map_location='cpu', weights_only=True)
        if cp['meta'] != meta:
            raise ValueError('Resume checkpoint metadata changed')
        model.load_state_dict(cp['model'], strict=True); optimizer.load_state_dict(cp['optimizer'])
        scheduler.load_state_dict(cp['scheduler']); cursor = cp['cursor']; history = cp['history']
        best_key, best_payload, prior_seconds = cp['best_key'], cp['best_payload'], cp['elapsed_seconds']
        torch.set_rng_state(cp['rng_cpu'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(cp['rng_cuda'])
        augmentation_rng.set_state(cp['rng_augmentation'])
        if best_payload is not None:
            save_torch(directory/'best.pt', best_payload)
    elif resume and (directory/'last.pt').exists():
        raise ValueError('Existing partial fit has no resume state')
    bn_before = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()
                 if k.endswith(('running_mean', 'running_var', 'num_batches_tracked'))}
    frozen_teacher_before = state_digest(teacher) if teacher is not None else None
    started = time.perf_counter()

    def elapsed():
        return prior_seconds+time.perf_counter()-started

    def weight_payload():
        return dict(model=cpu_tree(model.state_dict()), meta=meta, cursor=dict(cursor),
                    updates=cursor['updates'], examples_seen=cursor['examples_seen'])

    def checkpoint():
        if job['variant'] == 'teacher':
            for key,value in bn_before.items():
                if not torch.equal(value, model.state_dict()[key].detach().cpu()):
                    raise ValueError('Fixed BN buffer changed: '+key)
        if teacher is not None:
            if any(p.grad is not None for p in teacher.parameters()) or state_digest(teacher) != frozen_teacher_before:
                raise ValueError('Frozen KD teacher gradient/state changed')
        save_torch(directory/'last.pt', weight_payload())
        save_torch(directory/'resume.pt', dict(**weight_payload(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), history=history, best_key=best_key,
                   best_payload=best_payload, elapsed_seconds=elapsed(), rng_cpu=torch.get_rng_state(),
                   rng_cuda=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                   rng_augmentation=augmentation_rng.get_state()))
        dump(directory/'history.json', history)

    checkpoint()
    try:
        while cursor['updates'] < total:
            perm = torch.randperm(len(y), generator=torch.Generator().manual_seed(seed*100000+cursor['pass_index']))
            batches = perm.split(int(job['batch_size']))
            for b in range(cursor['next_batch'], len(batches)):
                if cursor['updates'] >= total:
                    break
                if STOP_REQUESTED or time.time() >= deadlines['training_stop_utc']:
                    raise TimeoutError('Training deadline/signal reached; partial fit preserved')
                indices = batches[b].to(device)
                model.train(); optimizer.zero_grad(set_to_none=True)
                xp = augment(x[indices], augmentation_rng) if job.get('jitter', True) else x[indices]
                with torch.no_grad():
                    tl = teacher(xp) if teacher is not None else None
                loss, terms = objective(model(xp), y[indices], weights, teacher_logits=tl,
                                        alpha=float(job.get('alpha', .5)), temperature=float(job.get('temperature', 1.)),
                                        label_smoothing=float(job.get('label_smoothing', .1)) if job['variant']=='label_smoothing' else 0.)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite loss')
                loss.backward()
                grads = [p.grad for p in model.parameters() if p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads):
                    raise FloatingPointError('Missing/nonfinite gradients')
                optimizer.step(); scheduler.step()
                cursor['updates'] += 1; cursor['examples_seen'] += len(indices); cursor['next_batch'] = b+1
                u = cursor['updates']
                if u in job['evaluation_updates']:
                    validation = score(val['y'], predict(model, vx), classes)
                    item = dict(updates=u, examples_seen=cursor['examples_seen'], pass_index=cursor['pass_index'],
                                validation=validation, current_batch_loss={k:float(v.detach()) for k,v in terms.items()},
                                lr=float(optimizer.param_groups[0]['lr']), elapsed_seconds=elapsed(), utc=utc())
                    history.append(item)
                    key = selection_key(validation, u, job.get('selection_metric', 'macro_f1'))
                    if best_key is None or key > tuple(best_key):
                        best_key = key; best_payload = weight_payload(); save_torch(directory/'best.pt', best_payload)
                    checkpoint()
                    dump(directory/'status.json', dict(state='running', **cursor, validation=validation,
                                                       elapsed_seconds=elapsed(), utc=utc()))
                    print(json.dumps(dict(job=job['id'], updates=u, total_updates=total,
                                          validation_macro_f1=validation['macro_f1'], utc=utc())), flush=True)
                if u in job['checkpoint_updates']:
                    save_torch(directory/f'update_{u:07d}.pt', weight_payload()); checkpoint()
                if stop_after_updates is not None and u >= stop_after_updates:
                    raise TimeoutError('Smoke-only simulated bounded interruption')
            if cursor['next_batch'] == len(batches):
                cursor['pass_index'] += 1; cursor['next_batch'] = 0
        checkpoint()
        if best_payload is None:
            raise RuntimeError('No validation checkpoint selected')
        last_training = score(train['y'], predict(model, x), classes)
        model.load_state_dict(best_payload['model'], strict=True)
        vl = predict(model, vx); train_logits = predict(model, x)
        for name, data, logits in [('validation', val, vl), ('training', train, train_logits)]:
            temporary = directory/(name+'_predictions.npz.tmp')
            with temporary.open('wb') as stream:
                np.savez_compressed(stream, id=data['id'], y=data['y'], logits=logits.numpy())
            temporary.replace(directory/(name+'_predictions.npz'))
        artifacts = {p.name:digest(p) for p in directory.iterdir() if p.is_file()
                     and p.name not in ['status.json', 'metrics.json'] and not p.name.endswith('.tmp')}
        result = dict(completed=True, identity=meta, selected_updates=best_payload['updates'],
                      completed_updates=cursor['updates'], examples_seen=cursor['examples_seen'],
                      completed_passes=cursor['pass_index'], validation=score(val['y'], vl, classes),
                      training=score(train['y'], train_logits, classes), last_training=last_training,
                      elapsed_seconds=elapsed(), finished_utc=utc(), artifact_sha256=artifacts)
        dump(directory/'metrics.json', result); dump(directory/'status.json', dict(state='completed', utc=utc(), **cursor))
        archive_fit(directory)
        return result
    except BaseException:
        checkpoint()
        dump(directory/'status.json', dict(state='partial', completed=False, utc=utc(), **cursor,
                                           elapsed_seconds=elapsed(), reason=traceback.format_exc()))
        archive_fit(directory)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    protocol_path = args.protocol.resolve(); base = protocol_path.parent
    protocol = json.loads(protocol_path.read_text()); deadlines = validate_protocol(protocol)
    if args.device == 'cpu' and not protocol.get('allow_cpu_smoke', False):
        raise ValueError('CPU neural training is permitted only for an explicit bounded smoke protocol')
    if args.device == 'cpu' and any(int(j['max_updates']) > 10 for j in protocol['jobs']):
        raise ValueError('CPU smoke is limited to 10 optimizer updates per fit')
    if args.device == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA unavailable; no CPU fallback')
        name = torch.cuda.get_device_name()
        if not any(s in name for s in protocol.get('allowed_cuda_names', ['T4', 'L4'])):
            raise ValueError('CUDA model outside this protocol authorization: '+name)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2 if args.device == 'cpu' else 1)
    torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    for name, expected in protocol.get('expected_sha256', {}).items():
        if digest(resolve(base, name)) != expected:
            raise ValueError('Frozen input/source hash mismatch: '+name)
    if args.output.exists() and not args.resume:
        raise FileExistsError('Refuse existing campaign output')
    args.output.mkdir(parents=True, exist_ok=args.resume)
    lock = (args.output/'.campaign.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    campaign_identity = dict(protocol_file_sha256=digest(protocol_path),
                             code_hashes={n:digest(HERE/n) for n in ['models.py','train_campaign.py']},
                             device_type=args.device)
    identity_path = args.output/'campaign_identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != campaign_identity:
            raise ValueError('Campaign protocol/source/device changed; no implicit resume')
    else:
        dump(identity_path, campaign_identity)
    snapshot_path = args.output/'protocol_snapshot.json'
    if not snapshot_path.exists():
        dump(snapshot_path, protocol)
    environment_path = args.output/('environment_resume_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'.json' if args.resume else 'environment.json')
    dump(environment_path, dict(started_utc=utc(), torch=str(torch.__version__),
         numpy=str(np.__version__), python=sys.version, device=args.device,
         cuda_name=torch.cuda.get_device_name() if args.device=='cuda' else None,
         protocol_file_sha256=digest(protocol_path)))
    def stop(_signum, _frame):
        global STOP_REQUESTED
        STOP_REQUESTED = True
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    records, state = [], 'completed'
    context = torch.backends.nnpack.flags(enabled=False) if args.device=='cpu' else contextlib.nullcontext()
    try:
        with context:
            for job in protocol['jobs']:
                existing = args.output/job['id']
                completed = (existing/'metrics.json').exists()
                partial = (existing/'resume.pt').exists()
                if not completed and ((not partial and time.time() >= deadlines['no_new_job_utc']) or
                                      time.time() >= deadlines['training_stop_utc'] or STOP_REQUESTED):
                    state = 'deadline_stopped'; break
                records.append(fit(job, protocol, base, args.output, torch.device(args.device), resume=args.resume))
    except TimeoutError:
        state = 'deadline_stopped'
    except BaseException:
        state = 'failed'; dump(args.output/'failure.json', dict(utc=utc(), reason=traceback.format_exc())); raise
    finally:
        dump(args.output/'campaign_status.json', dict(state=state, completed_fits=len(records),
             planned_fits=len(protocol['jobs']), finished_utc=utc(),
             recovery_deadline_utc=protocol['deadlines']['recovery_deadline_utc']))
        lock.close()
    return 0 if state=='completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())

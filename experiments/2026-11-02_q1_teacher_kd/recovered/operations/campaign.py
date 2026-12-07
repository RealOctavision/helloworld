"""CUDA-only, absolute-deadline scaling queue; no training occurs on import.

Each job selects rows from a frozen shared pool. Milestones belong to one long
cosine trajectory, not independent short-schedule experiments. A time-bound
partial run is preserved and never counted as a completed fit.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import fcntl
import hashlib
import json
import math
import platform
import signal
import statistics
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
from models import make_model, augment, weighted_loss, VARIANTS

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
POOL_CACHE = {}
HASH_CACHE = {}
MILESTONES = (50, 150, 300, 500)
STOP_REQUESTED = False

def request_stop(signum, frame):
    global STOP_REQUESTED
    STOP_REQUESTED = True



def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def array_digest(value):
    a = np.ascontiguousarray(value)
    h = hashlib.sha256(str((a.dtype.str, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def safe_path(relative):
    path = (HERE / relative).resolve()
    if not path.is_relative_to(HERE.resolve()):
        raise ValueError(f'Path escapes this experiment: {relative}')
    return path


def frozen_digest(path):
    path = Path(path)
    key = (str(path), path.stat().st_size, path.stat().st_mtime_ns)
    if key not in HASH_CACHE:
        HASH_CACHE[key] = digest(path)
    return HASH_CACHE[key]


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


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


def torch_save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(cpu_tree(value), temporary)
    temporary.replace(path)


def npz_save(path, **arrays):
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def utc_timestamp(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()


def score(y, logits, classes):
    y = np.asarray(y, dtype=np.int64)
    pred = logits.argmax(1).numpy()
    cm = np.bincount(y * classes + pred,
                     minlength=classes * classes).reshape(classes, classes)
    support = cm.sum(1)
    predicted = cm.sum(0)
    den = support + predicted
    f1 = np.divide(2*np.diag(cm), den, out=np.zeros(classes), where=den > 0)
    equal = np.divide(cm, support[:, None], out=np.zeros_like(cm, dtype=float),
                      where=support[:, None] > 0)
    eqden = equal.sum(0) + equal.sum(1)
    eqf1 = np.divide(2*np.diag(equal), eqden, out=np.zeros(classes), where=eqden > 0)
    return dict(n=len(y), macro_f1=float(f1.mean()), accuracy=float(np.mean(y == pred)),
                uniform_macro_f1=float(eqf1.mean()),
                balanced_accuracy=float(np.diag(equal).mean()),
                gt_cross_entropy=float(F.cross_entropy(logits, torch.tensor(y))),
                confusion=cm.tolist(), support=support.tolist(),
                recall=np.diag(equal).tolist(), per_class_f1=f1.tolist(),
                precision=np.divide(np.diag(cm), predicted, out=np.zeros(classes),
                                    where=predicted > 0).tolist())


def selection_key(metrics, epoch):
    return metrics['macro_f1'], -metrics['gt_cross_entropy'], -epoch


def lr_factor(update, warm, total):
    if update < warm:
        return (update + 1) / warm
    return .5 * (1 + math.cos(math.pi * min(update-warm, total-warm)/(total-warm)))


def class_weights(y, classes):
    counts = np.bincount(y, minlength=classes)
    if len(counts) != classes or np.any(counts == 0):
        raise ValueError('Every declared class needs positive training support')
    weights = 1. / counts.astype(np.float64)
    weights /= weights.mean()
    return counts, weights.astype(np.float32)


def load_npz(path):
    key = str(path)
    if key not in POOL_CACHE:
        with np.load(path, allow_pickle=False) as data:
            POOL_CACHE[key] = {k: data[k] for k in ['X', 'y', 'id', 'month', 'prefix_stats37'] if k in data}
    return POOL_CACHE[key]


def load_inputs(job, protocol):
    index_path = HERE / 'inputs/index.json'
    index = json.loads(index_path.read_text())
    spec = index['datasets'][job['dataset']]
    if spec['cohort'] != job['cohort']:
        raise ValueError('Job/dataset cohort mismatch')
    pool_path = safe_path(spec['pool_path'])
    validation_path = safe_path(spec['validation_path'])
    selection_path = HERE / 'inputs/selections.npz'
    selection_key_name = spec['selection_keys'][str(job['seed'])]
    with np.load(selection_path, allow_pickle=False) as arrays:
        indices = arrays[selection_key_name]
    pool = load_npz(pool_path)
    if indices.ndim != 1 or indices.dtype.kind not in 'iu' or len(np.unique(indices)) != len(indices):
        raise ValueError('Selection indices must be a unique integer vector')
    if np.any(indices < 0) or np.any(indices >= len(pool['y'])):
        raise ValueError('Selection index outside pool')
    train = {key: value[indices] for key, value in pool.items()}
    validation = load_npz(validation_path)
    classes = protocol['cohorts'][job['cohort']]['classes']
    for data in [train, validation]:
        if data['X'].shape != (len(data['y']), 3, 30) or not np.isfinite(data['X']).all():
            raise ValueError('Invalid/nonfinite canonical PPI')
        if np.any(data['y'] < 0) or np.any(data['y'] >= len(classes)):
            raise ValueError('Label outside declared class order')
        if len(np.unique(data['id'])) != len(data['id']):
            raise ValueError('Repeated source IDs within dataset')
    if len(np.intersect1d(train['id'], validation['id'])):
        raise ValueError('Training/validation source-ID overlap')
    meta = dict(dataset_index_sha256=frozen_digest(index_path),
                pool_path=spec['pool_path'], pool_sha256=frozen_digest(pool_path),
                selection_key=selection_key_name, selection_file_sha256=frozen_digest(selection_path),
                selection_indices_sha256=array_digest(indices),
                training_id_sha256=array_digest(train['id']), training_ppi_sha256=array_digest(train['X']),
                training_y_sha256=array_digest(train['y']), training_rows=len(train['y']),
                validation_path=spec['validation_path'], validation_sha256=frozen_digest(validation_path),
                validation_id_sha256=array_digest(validation['id']), validation_rows=len(validation['y']))
    if 'month' in train:
        months, counts = np.unique(train['month'], return_counts=True)
        meta['training_month_counts'] = {str(m): int(n) for m, n in zip(months, counts)}
    return train, validation, meta


def canonical_model(job, classes):
    index_path = HERE / 'initial_states/index.json'
    spec = json.loads(index_path.read_text())[job['cohort']][str(job['seed'])][job['variant']]
    path = safe_path(spec['file'])
    if not path.is_relative_to((HERE / 'initial_states').resolve()):
        raise ValueError('Initial-state path outside its directory')
    if frozen_digest(path) != spec['file_sha256']:
        raise ValueError('Initial-state file hash differs')
    model = make_model(classes, job['variant'], job['seed'])
    payload = torch.load(path, map_location='cpu', weights_only=True)
    model.load_state_dict(payload['model'], strict=True)
    if state_digest(model) != spec['state_sha256']:
        raise ValueError('Canonical initialized model hash differs')
    return model, dict(initial_state_sha256=spec['state_sha256'],
                       initialization_file=spec['file'], initialization_file_sha256=spec['file_sha256'],
                       initialization_index_sha256=frozen_digest(index_path))


def configure_cuda():
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def cuda_smoke(protocol, deadline):
    """Six isolated updates and same-view/alpha-zero checks, not formal fits."""
    directory = HERE/'smoke'; directory.mkdir(exist_ok=True)
    path = directory/'result.json'; identity = current_identity()
    if path.exists():
        previous = json.loads(path.read_text())
        if previous.get('identity') != identity or not previous.get('passed'):
            raise ValueError('Existing smoke differs/failed; preserve before retry')
        print('SMOKE_REUSED',json.dumps(previous),flush=True);return 0
    configure_cuda(); start=time.perf_counter(); records=[]
    try:
        for variant in VARIANTS:
            if STOP_REQUESTED or time.time() >= deadline: raise TimeoutError('Smoke deadline')
            job=next(j for j in protocol['jobs'] if j['variant']==variant)
            train,_,im=load_inputs(job,protocol);C=len(protocol['cohorts'][job['cohort']]['classes'])
            model,initial=canonical_model(job,C);model.cuda().train()
            n=min(512,len(train['y']));x=torch.tensor(train['X'][:n],device='cuda');y=torch.tensor(train['y'][:n],device='cuda')
            _,ww=class_weights(train['y'],C);w=torch.tensor(ww,device='cuda')
            generator=torch.Generator(device='cuda').manual_seed(job['seed']+40000)
            teacher=None
            if variant=='student_kd':
                tj=next(j for j in protocol['jobs'] if j['variant']=='teacher' and j['seed']==job['seed'])
                teacher,_=canonical_model(tj,C);teacher.cuda().eval().requires_grad_(False)
            opt=torch.optim.AdamW(model.parameters(),lr=job['lr'],weight_decay=.0001)
            bn_before={n:t.clone() for n,t in model.named_buffers() if 'running_' in n or 'num_batches_tracked' in n}
            losses=[]
            for step in range(2):
                if STOP_REQUESTED or time.time() >= deadline: raise TimeoutError('Smoke deadline')
                xp=augment(x,generator)
                if not torch.equal(xp[:,1],x[:,1]) or not torch.equal(xp[:,0],x[:,0]):raise ValueError('Jitter changed IPT/DIR')
                opt.zero_grad(set_to_none=True);logits=model(xp)
                with torch.no_grad():tl=None if teacher is None else teacher(xp)
                loss=weighted_loss(logits,y,w,tl)
                zero=weighted_loss(logits,y,w,tl,alpha=0)
                torch.testing.assert_close(zero,F.cross_entropy(logits,y,weight=w),rtol=1e-6,atol=1e-6)
                if not torch.isfinite(loss):raise ValueError('Nonfinite smoke loss')
                loss.backward()
                gradients=[torch.isfinite(q.grad).all() for q in model.parameters() if q.grad is not None]
                if not gradients or not torch.stack(gradients).all():raise ValueError('Nonfinite smoke gradients')
                if teacher is not None and any(q.grad is not None for q in teacher.parameters()):raise ValueError('Teacher received gradient')
                opt.step();losses.append(float(loss.detach()))
            if variant=='teacher':
                for name,value in model.named_buffers():
                    if name in bn_before and not torch.equal(value,bn_before[name]):raise ValueError('Teacher BN stats changed')
            if state_digest(model)==initial['initial_state_sha256']:raise ValueError('No smoke update')
            records.append(dict(variant=variant,optimizer_steps=2,loss=losses,parameters=sum(q.numel() for q in model.parameters()),training_id_sha256=im['training_id_sha256']))
            del model,opt,x,y,teacher;torch.cuda.empty_cache()
        result=dict(passed=True,identity=identity,records=records,optimizer_steps=6,formal_fits=0,
                    device=torch.cuda.get_device_name(),elapsed_seconds=time.perf_counter()-start,
                    checks=['shared raw jitter','alpha0 weighted CE equivalence','frozen KD teacher gradients','frozen teacher BN statistics','finite gradients','weight update'])
        dump(path,result);print('SMOKE_PASSED',json.dumps(result),flush=True);return 0
    except Exception:
        dump(path,dict(passed=False,identity=identity,records=records,reason=traceback.format_exc()));raise


@torch.inference_mode()
def predict(model, x, stats=None):
    model.eval()
    return torch.cat([model(x[i:i+512], None if stats is None else stats[i:i+512]).cpu()
                      for i in range(0, len(x), 512)])


def saved_predictions(path, data, logits):
    # Compact individual predictions; metrics retain complete confusion matrices.
    y = torch.tensor(data['y'], dtype=torch.long)
    logp = F.log_softmax(logits, dim=1)[torch.arange(len(y)), y].numpy()
    npz_save(path, id=data['id'], y=data['y'], pred=logits.argmax(1).numpy().astype(np.int16), true_logp=logp)


def current_identity():
    return dict(protocol_sha256=frozen_digest(HERE/'protocol.json'),
                input_manifest_sha256=frozen_digest(HERE/'input_hashes.json'),
                code_hashes={name: frozen_digest(HERE/name)
                             for name in ['campaign.py', 'models.py', 'student_base.py']})


def archive_job(job_id):
    directory = OUT / job_id
    if not directory.exists():
        return
    paths = [p for p in sorted(directory.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')
             and not (p.name == 'resume.pt' and (directory/'metrics.json').exists())]
    arc = HERE/'archives'
    arc.mkdir(exist_ok=True)
    path = arc/(job_id+'.zip'); temporary = path.with_suffix('.zip.tmp')
    hashes = {str(p.relative_to(OUT)): digest(p) for p in paths}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for source in paths:
            bundle.write(source, str(source.relative_to(OUT)))
        bundle.writestr('file_hashes.json', json.dumps(hashes, sort_keys=True))
    temporary.replace(path)
    dump(path.with_suffix('.zip.json'), dict(name=path.name, bytes=path.stat().st_size,
                                           sha256=digest(path), files=len(paths)))


def operations_archive():
    paths = [p for p in OUT.iterdir() if p.is_file() and not p.name.startswith('.') and not p.name.endswith('.tmp')]
    paths += [HERE/name for name in ['campaign.log', 'protocol.json', 'input_hashes.json',
              'campaign.py', 'models.py', 'student_base.py', 'inputs/index.json', 'initial_states/index.json', 'smoke/result.json', 'launch_q1.py', 'recovery_widget.py', 'supervisor_status.json', 'run_budget.json', 'preparation_verification.json', 'local_contract_checks.json', 'numerical_repair.json', 'numerical_diagnosis.json', 'apply_numerical_repair.py', 'diagnose_gem.py']
              if (HERE/name).exists()]
    arc = HERE/'archives'; arc.mkdir(exist_ok=True)
    path = arc/'operations.zip'; temporary = path.with_suffix('.zip.tmp'); hashes = {}
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as bundle:
        for source in paths:
            relative = str(source.relative_to(HERE))
            bundle.write(source, relative); hashes[relative] = digest(source)
        bundle.writestr('file_hashes.json', json.dumps(hashes, sort_keys=True))
    temporary.replace(path)
    dump(path.with_suffix('.zip.json'), dict(name=path.name, bytes=path.stat().st_size,
                                           sha256=digest(path), files=len(paths)))


def completed_records():
    return [json.loads(p.read_text()) for p in sorted(OUT.glob('*/metrics.json'))]


def estimate_job(job, protocol, training_rows):
    prior = completed_records()
    same = [r for r in prior if r['variant'] == job['variant']]
    use = same
    if not use:
        return dict(estimated_seconds=None, prior_fits=0, policy='First fit establishes measured throughput')
    rate = statistics.median(r['elapsed_seconds']/r['completed_updates'] for r in use)
    updates = math.ceil(training_rows/int(protocol['training']['batch_size'])) * int(job['max_epochs'])
    seconds = rate * updates * 1.25 + 30
    return dict(estimated_seconds=seconds, prior_fits=len(use), seconds_per_update=rate,
                maximum_updates=updates, policy='Median same-variant seconds/update; full maximum horizon x1.25 +30s; no cross-model extrapolation or assumed early stopping')


def verify_existing(record, directory, meta):
    for key, value in meta.items():
        if record.get(key) != value:
            raise ValueError(f'Existing completed metadata differs: {directory.name}: {key}')
    if record.get('completed') is not True:
        raise ValueError('Existing metrics are not complete')
    for name, expected in record['artifact_sha256'].items():
        if digest(directory/name) != expected:
            raise ValueError(f'Existing result file changed: {directory/name}')


def fit(job, protocol, deadline, *, resume=False):
    train, validation, input_meta = load_inputs(job, protocol)
    classes = protocol['cohorts'][job['cohort']]['classes']; C = len(classes)
    training = protocol['training']; variant = job['variant']; seed = int(job['seed'])
    n = len(train['y']); batch = int(training['batch_size']); epochs = int(job['max_epochs'])
    steps = math.ceil(n/batch); total = steps*epochs; warm = steps*int(training['warmup_epochs'])
    if not 0 < warm < total:
        raise ValueError('Invalid warmup/total updates')
    every = int(training.get('eval_every', 5)); min_epochs = int(training.get('min_epochs', 200)); patience = int(training.get('patience_epochs', 100))
    if min(every, min_epochs, patience) < 1:
        raise ValueError('Evaluation cadence and early-stop values must be positive')
    counts, weights = class_weights(train['y'], C)
    model, initial_meta = canonical_model(job, C)
    expected = protocol.get('initial_refs', {}).get(job['cohort'], {}).get(str(seed), {}).get(variant)
    if expected is not None and expected != initial_meta['initial_state_sha256']:
        raise ValueError('Canonical model disagrees with frozen protocol initial_refs')
    tx, vs, summary_meta = None, None, {}
    teacher = None; teacher_ref = None
    if variant == 'student_kd':
        teacher_id = job['teacher_job']
        teacher_directory = OUT/teacher_id
        teacher_record = json.loads((teacher_directory/'metrics.json').read_text())
        teacher_path = teacher_directory/'best.pt'
        if not teacher_record.get('completed') or teacher_record['variant']!='teacher':
            raise ValueError('KD requires a completed teacher')
        for key in ['training_id_sha256','training_ppi_sha256','training_y_sha256','validation_sha256']:
            if teacher_record[key] != input_meta[key]:raise ValueError(f'Teacher input differs: {key}')
        if teacher_record['seed']!=seed or teacher_record['classes']!=classes:
            raise ValueError('Teacher seed/class order differs')
        if digest(teacher_path)!=teacher_record['artifact_sha256']['best.pt']:
            raise ValueError('Teacher checkpoint hash differs')
        teacher=make_model(C,'teacher',seed)
        teacher_payload=torch.load(teacher_path,map_location='cpu',weights_only=True)
        teacher.load_state_dict(teacher_payload['model'],strict=True)
        teacher.cuda().eval().requires_grad_(False)
        teacher_ref=dict(job_id=teacher_id,checkpoint=str(teacher_path.relative_to(HERE)),
                         checkpoint_sha256=digest(teacher_path),selected_epoch=teacher_payload['epoch'],
                         initial_state_sha256=teacher_record['initial_state_sha256'],
                         **{k:input_meta[k] for k in ['training_id_sha256','training_ppi_sha256','training_y_sha256','validation_sha256']})
    meta = dict(**job, classes=classes, **input_meta, **initial_meta, **current_identity(), **summary_meta,
                training_class_counts=counts.tolist(), training_class_weights=weights.tolist(),
                loss='(1-alpha)*weighted_CE+alpha*T^2*weighted_KL(teacher||student); both divided by batch sum of class weights' if variant=='student_kd' else 'weighted_CE divided by batch sum of class weights',
                alpha=.5 if variant=='student_kd' else 0., temperature=1., teacher_ref=teacher_ref,
                augmentation='shared raw SIZE integer U[-16,16], valid DIR mask, clamp[1,1500], one application',
                augmentation_rng='independent CUDA Generator seed+40000; saved for resume',
                permutation_rng='CPU Generator(seed*100000+epoch); independent of model and augmentation',
                batch_size=batch, updates_per_epoch=steps,
                maximum_updates=total, warmup_updates=warm, eval_every=every,
                min_epochs=min_epochs, patience_epochs=patience,
                schedule='5-epoch linear warmup then cosine to declared maximum epochs; milestone points share this same trajectory',
                parameters=sum(p.numel() for p in model.parameters()), device=torch.cuda.get_device_name(), precision='FP32')
    out = OUT/job['id']
    if out.exists() and not resume:
        raise FileExistsError(f'Refuse duplicate job output: {out}')
    out.mkdir(parents=True, exist_ok=resume)
    if (out/'metrics.json').exists():
        record = json.loads((out/'metrics.json').read_text()); verify_existing(record, out, meta); return record
    model.cuda(); x = torch.tensor(train['X'], dtype=torch.float32, device='cuda'); y = torch.tensor(train['y'], dtype=torch.long, device='cuda')
    vx = torch.tensor(validation['X'], dtype=torch.float32, device='cuda'); w = torch.tensor(weights, device='cuda')
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(job['lr']), weight_decay=float(training['weight_decay']))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda t: lr_factor(t, warm, total))
    cursor = dict(epoch=0, next_batch=0, updates=0, examples_seen=0, pass_examples=0, pass_loss_sum=0.)
    history, best_key, best_f1, best_f1_epoch, prior_seconds = [], None, -1., 0, 0.
    torch.manual_seed(seed+30000)
    augmentation_generator=torch.Generator(device='cuda').manual_seed(seed+40000)
    if resume and (out/'resume.pt').exists():
        p = torch.load(out/'resume.pt', map_location='cpu', weights_only=True)
        if p['meta'] != meta:
            raise ValueError('Partial run identity differs; no implicit restart')
        model.load_state_dict(p['model']); optimizer.load_state_dict(p['optimizer']); scheduler.load_state_dict(p['scheduler'])
        cursor = p['cursor']; history = p['history']; best_key = None if p['best_key'] is None else tuple(p['best_key'])
        best_f1 = p['best_f1']; best_f1_epoch = p['best_f1_epoch']; prior_seconds = p['elapsed_seconds']
        torch.set_rng_state(p['rng_cpu']); torch.cuda.set_rng_state_all(p['rng_cuda'])
        augmentation_generator.set_state(p['rng_augmentation'])
        if p['best_payload'] is not None:
            torch_save(out/'best.pt', p['best_payload'])
        dump(out/'history.json', history)
    elif resume and any(out.iterdir()):
        raise ValueError('Partial run has no resume checkpoint')
    start = time.perf_counter(); last_progress = 0.

    def elapsed(): return prior_seconds + time.perf_counter()-start

    def weights_checkpoint(name):
        torch_save(out/name, dict(model=model.state_dict(), meta=meta, epoch=cursor['epoch'], updates=cursor['updates']))

    def checkpoint():
        weights_checkpoint('last.pt')
        best_payload = torch.load(out/'best.pt', map_location='cpu', weights_only=True) if (out/'best.pt').exists() else None
        torch_save(out/'resume.pt', dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                   meta=meta, cursor=cursor, history=history, best_key=best_key, best_f1=best_f1,
                   best_f1_epoch=best_f1_epoch, best_payload=best_payload, elapsed_seconds=elapsed(),
                   rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                   rng_augmentation=augmentation_generator.get_state()))
        dump(out/'history.json', history)

    def progress(force=False):
        nonlocal last_progress
        now = time.time()
        if force or now-last_progress >= 15:
            status = dict(state='running', job=job['id'], cohort=job['cohort'], variant=variant,
                          dataset=job['dataset'], seed=seed, epoch=cursor['epoch'], max_epochs=epochs,
                          updates=cursor['updates'], maximum_updates=total, examples_seen=cursor['examples_seen'],
                          completed_fits=len(list(OUT.glob('*/metrics.json'))), planned_fits=len(protocol['jobs']),
                          elapsed_fit_seconds=elapsed(), deadline_unix=deadline,
                          maximum_horizon_remaining_seconds=(elapsed()/cursor['updates']*(total-cursor['updates'])
                                                             if cursor['updates'] else None))
            dump(OUT/'status.json', status); print('PROGRESS', json.dumps(status), flush=True); last_progress = now

    checkpoint(); progress(True); stop_reason = 'maximum_epochs'
    try:
        while cursor['epoch'] < epochs:
            epoch = cursor['epoch']
            permutation = torch.randperm(n, generator=torch.Generator().manual_seed(seed*100000+epoch)).cuda()
            batches = permutation.split(batch); model.train()
            for batch_number in range(cursor['next_batch'], len(batches)):
                if STOP_REQUESTED or time.time() >= deadline:
                    checkpoint(); raise TimeoutError('Absolute training deadline reached; partial weights and optimizer preserved')
                ii = batches[batch_number]; optimizer.zero_grad(set_to_none=True)
                xp=augment(x[ii],augmentation_generator)
                with torch.no_grad(): teacher_logits=None if teacher is None else teacher(xp)
                logits=model(xp)
                loss=weighted_loss(logits,y[ii],w,teacher_logits,alpha=.5,temperature=1.)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite weighted training loss')
                loss.backward()
                gradients = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if not gradients or not torch.stack(gradients).all(): raise FloatingPointError('Missing or nonfinite gradients')
                optimizer.step(); scheduler.step()
                cursor['updates'] += 1; cursor['examples_seen'] += len(ii); cursor['pass_examples'] += len(ii)
                cursor['pass_loss_sum'] += float(loss.detach())*len(ii); cursor['next_batch'] = batch_number+1
                progress()
            cursor['epoch'] = epoch+1
            record = dict(epoch=epoch+1, updates=cursor['updates'], examples_seen=cursor['examples_seen'],
                          train_loss=cursor['pass_loss_sum']/cursor['pass_examples'],
                          train_loss_note='Example-weighted mean of per-batch normalized CE/KD objective; not a recomputed full-data CE',
                          lr=float(optimizer.param_groups[0]['lr']))
            evaluate = (epoch+1) % every == 0 or epoch+1 in MILESTONES or epoch+1 == epochs
            if evaluate:
                val = score(validation['y'], predict(model, vx, vs), C); record['validation'] = val
                candidate = selection_key(val, epoch+1)
                if best_key is None or candidate > best_key:
                    best_key = candidate; weights_checkpoint('best.pt')
                # Patience concerns F1 improvement only, not a CE tie-break.
                if val['macro_f1'] > best_f1:
                    best_f1 = val['macro_f1']; best_f1_epoch = epoch+1
            record['elapsed_fit_seconds']=elapsed()
            history.append(record)
            cursor.update(next_batch=0, pass_examples=0, pass_loss_sum=0.)
            if epoch+1 in MILESTONES:
                weights_checkpoint(f'epoch_{epoch+1:04d}.pt')
            if evaluate:
                checkpoint(); progress(True)
                if epoch+1 >= min_epochs and epoch+1-best_f1_epoch >= patience:
                    stop_reason = 'validation_patience'; break
        checkpoint()
    except Exception:
        checkpoint()
        dump(out/'job_status.json', dict(state='budget_stopped' if STOP_REQUESTED or time.time() >= deadline else 'failed',
             job=job['id'], completed=False, completed_epochs=cursor['epoch'], completed_updates=cursor['updates'],
             elapsed_seconds=elapsed(), reason=traceback.format_exc()))
        raise
    last_training = score(train['y'], predict(model, x, tx), C)
    payload = torch.load(out/'best.pt', map_location='cpu', weights_only=True); model.load_state_dict(payload['model'])
    val_logits = predict(model, vx, vs); train_logits = predict(model, x, tx)
    saved_predictions(out/'training_predictions.npz', train, train_logits)
    saved_predictions(out/'validation_predictions.npz', validation, val_logits)
    artifacts = {p.name: digest(p) for p in sorted(out.iterdir()) if p.is_file()
                 and p.name not in ['resume.pt', 'metrics.json', 'job_status.json'] and not p.name.endswith('.tmp')}
    result = dict(**meta, completed=True, stop_reason=stop_reason, completed_epochs=cursor['epoch'],
                  completed_updates=cursor['updates'], examples_seen=cursor['examples_seen'],
                  selected_epoch=payload['epoch'], selected_updates=payload['updates'],
                  best_validation_f1_epoch=best_f1_epoch, training=score(train['y'], train_logits, C),
                  validation=score(validation['y'], val_logits, C), last_training=last_training,
                  elapsed_seconds=elapsed(), artifact_sha256=artifacts,
                  milestones=[e for e in MILESTONES if (out/f'epoch_{e:04d}.pt').exists()])
    dump(out/'metrics.json', result)
    dump(out/'job_status.json', dict(state='completed', job=job['id'], stop_reason=stop_reason,
                                   completed_epochs=cursor['epoch'], selected_epoch=payload['epoch']))
    print('FIT_COMPLETE', json.dumps({k: result[k] for k in ['id', 'variant', 'dataset', 'seed', 'stop_reason',
                                                          'completed_epochs', 'selected_epoch', 'elapsed_seconds']}), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Six isolated CUDA updates; no formal fits')
    parser.add_argument('--train-stop-utc',help='Absolute deadline, mandatory unless frozen in protocol')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    if args.resume and args.smoke: raise ValueError('Smoke and production resume are separate operations')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; CPU neural training is forbidden')
    protocol = json.loads((HERE/'protocol.json').read_text())
    for relative, expected in json.loads((HERE/'input_hashes.json').read_text()).items():
        if frozen_digest(safe_path(relative)) != expected: raise ValueError(f'Input hash differs: {relative}')
    deadline_text=args.train_stop_utc or protocol.get('train_stop_utc')
    if not deadline_text:raise ValueError('Absolute --train-stop-utc required')
    deadline=utc_timestamp(deadline_text)
    if not 'A100' in torch.cuda.get_device_name():raise RuntimeError('Only the approved A100 may train')
    if args.smoke:return cuda_smoke(protocol,deadline)
    jobs = protocol['jobs']; ids = [j['id'] for j in jobs]
    if len(ids) != len(set(ids)) or any(Path(j).name != j or j in ['', '.', '..'] for j in ids):
        raise ValueError('Job IDs must be unique safe directory names')
    if any(j['variant'] not in VARIANTS for j in jobs):
        raise ValueError('Scaling queue contains an undeclared model/KD variant')
    if protocol.get('planned_fits', len(jobs)) != len(jobs): raise ValueError('Planned fit count differs')
    if OUT.exists() and not args.resume: raise FileExistsError('Refuse duplicate campaign output')
    if args.resume and not OUT.exists(): raise FileNotFoundError('Nothing to resume')
    OUT.mkdir(exist_ok=args.resume)
    lock = (OUT/'.campaign.lock').open('a+')
    try: fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error: raise RuntimeError('An existing campaign owns the lock') from error
    lock.seek(0); lock.truncate(); lock.write(str(os.getpid())+'\n'); lock.flush()
    configure_cuda()
    identity=current_identity(); state_path=OUT/'campaign_state.json'
    if args.resume:
        original = json.loads(state_path.read_text())
        if original['identity'] != identity or original['deadline_unix'] != deadline:
            raise ValueError('Resume cannot change experiment identity or original absolute deadline')
    else:
        original = dict(identity=identity, started_unix=time.time(), started_utc=datetime.now(timezone.utc).isoformat(),
                        deadline_unix=deadline, user_end_utc=protocol.get('user_deadline_utc', protocol.get('user_end_utc')), planned_fits=len(jobs))
        dump(state_path, original)
        dump(OUT/'environment.json', dict(torch=str(torch.__version__), numpy=str(np.__version__),
             python=platform.python_version(), cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
             precision='FP32', tf32=False, deterministic=True, cpu_threads=1, **identity))
        for command, name in [(['nvidia-smi'], 'nvidia-smi.txt'), ([sys.executable, '-m', 'pip', 'freeze'], 'pip-freeze.txt')]:
            result=subprocess.run(command,text=True,capture_output=True,check=False)
            (OUT/name).write_text(result.stdout+'\n'+result.stderr)
    skipped=[]; active=None; reason=None; state='completed'
    try:
        for job in jobs:
            active=job['id']; directory=OUT/active
            # Completed results get their full identity and artifact validation in fit().
            if not (directory/'metrics.json').exists() and not (directory/'resume.pt').exists():
                train, _, _ = load_inputs(job, protocol); eta=estimate_job(job,protocol,len(train['y']))
                remaining=deadline-time.time(); buffer=float(protocol.get('new_job_reserve_seconds',120))
                if remaining <= buffer or (eta['estimated_seconds'] is not None and eta['estimated_seconds'] > remaining-buffer):
                    row=dict(job=active, reason='insufficient_remaining_training_budget', remaining_seconds=remaining, **eta)
                    skipped.append(row); dump(OUT/'skipped_jobs.json', skipped)
                    print('SKIP',json.dumps(row),flush=True); active=None; continue
                dump(OUT/'next_job_estimate.json', dict(job=active,remaining_seconds=remaining,**eta))
            if job['variant']=='student_kd' and not (OUT/job['teacher_job']/'metrics.json').exists():
                skipped.append(dict(job=active,reason='matching_teacher_not_completed'));dump(OUT/'skipped_jobs.json',skipped);active=None;continue
            fit(job, protocol, deadline, resume=args.resume)
            archive_job(active); operations_archive(); active=None
        if skipped: state='budget_limited_queue'
    except Exception as error:
        state='budget_stopped' if isinstance(error,TimeoutError) else 'failed'; reason=traceback.format_exc()
        print(reason,flush=True)
        if active: archive_job(active)
    completed=completed_records(); completed_ids={r['id'] for r in completed}
    missing=[j['id'] for j in jobs if j['id'] not in completed_ids]
    dump(OUT/'status.json',dict(state=state,reason=reason,completed_fits=len(completed),planned_fits=len(jobs),
         incomplete_or_unstarted_jobs=missing,skipped_jobs=skipped,active_job=active,
         elapsed_seconds=time.time()-original['started_unix'],deadline_unix=deadline,
         finished_utc=datetime.now(timezone.utc).isoformat()))
    operations_archive(); print('TERMINAL',json.dumps(json.loads((OUT/'status.json').read_text())),flush=True)
    return 0 if state in ['completed','budget_limited_queue'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

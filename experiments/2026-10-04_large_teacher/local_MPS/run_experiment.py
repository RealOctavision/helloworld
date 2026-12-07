"""Full-30-packet capacity pilot: domain pretraining, app transfer, matched KD.

The validation month is February; this driver makes no final-test/generalization
claim. Incomplete stages resume at their last saved epoch. Data, configuration,
code, dependency-version, and initialization mismatches are rejected.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from cesnet_models.models import model_30pktTCNET_256

import model as model_module
from model import build_teacher, prepare_inputs

PUBLIC_SHA256 = 'dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'
HERE = Path(__file__).resolve().parent


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def save_state(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def log(event, **values):
    print(json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False), flush=True)


def parameter_digest(model):
    value = hashlib.sha256()
    for name, parameter in model.named_parameters():
        value.update(name.encode())
        value.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


class Width4Student(nn.Module):
    """Existing continuous-input width4 student, without an unused KD adapter."""
    def __init__(self, num_classes):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Conv1d(3, 128, 5, padding=2),
                                    nn.Conv1d(128, 256, 3, padding=1),
                                    nn.Conv1d(256, 256, 3, padding=1)])
        self.head = nn.Linear(256, num_classes)

    def forward(self, ppi):
        mask = ppi[:, 1:2] != 0
        features = torch.stack([torch.log1p(ppi[:, 0]) / math.log1p(65000),
                                ppi[:, 1], ppi[:, 2] / 1500], dim=1)
        for layer in self.blocks:
            features = F.relu(layer(features)) * mask
        return self.head((features * mask).sum(-1) / mask.sum(-1).clamp_min(1))


def build_student(num_classes, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return Width4Student(num_classes)


def configure_device(device, threads=2):
    if device not in ['cpu', 'cuda', 'mps']:
        raise ValueError('Use cpu, cuda, or mps')
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS requested but unavailable')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device(device)


def read_split(path, classes):
    with np.load(path, allow_pickle=False) as source:
        data = {key: source[key].copy() for key in ['X', 'y', 'id', 'date']}
    if len(data['y']) < 2 or any(len(value) != len(data['y']) for value in data.values()):
        raise ValueError(f'Invalid split lengths: {path}')
    if data['y'].min() < 0 or data['y'].max() >= classes:
        raise ValueError(f'Invalid class index: {path}')
    if len(np.unique(data['id'])) != len(data['id']):
        raise ValueError(f'Repeated source ID: {path}')
    data['x'] = torch.from_numpy(prepare_inputs(data.pop('X')))
    data['labels'] = torch.from_numpy(data['y'].astype(np.int64))
    return data


def batches(order, batch):
    parts = list(order.split(batch))
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2:] = [torch.cat(parts[-2:])]
    return parts


@torch.inference_mode()
def predict(model, x, device, batch):
    model.eval()
    scores = torch.cat([model(part.to(device)).float().cpu() for part in x.split(batch)])
    if not torch.isfinite(scores).all():
        raise FloatingPointError('Nonfinite evaluation logits')
    return scores


def metrics(y, scores, classes):
    predictions = scores.argmax(1).numpy()
    precision, recall, f1, support = precision_recall_fscore_support(
        y, predictions, labels=np.arange(len(classes)), zero_division=0)
    return dict(accuracy=float(accuracy_score(y, predictions)), macro_f1=float(f1.mean()),
                cross_entropy=float(F.cross_entropy(scores, torch.as_tensor(y, dtype=torch.long))),
                per_class=[dict(name=name, precision=float(p), recall=float(r), f1=float(f), support=int(n))
                           for name, p, r, f, n in zip(classes, precision, recall, f1, support)],
                confusion_matrix=confusion_matrix(y, predictions, labels=np.arange(len(classes))).tolist())


def kd_loss(scores, labels, targets=None, alpha=.5, tau=2.):
    ce = F.cross_entropy(scores, labels)
    if targets is None:
        return ce
    return (1 - alpha) * ce + alpha * tau ** 2 * F.kl_div(
        F.log_softmax(scores / tau, dim=1), F.softmax(targets / tau, dim=1), reduction='batchmean')


def stage_train(out, model, train, validation, classes, config, identity, device, targets=None):
    """One source-bound stage. Save best model plus complete epoch resume state."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    binding = dict(config=config, identity=identity, classes=classes,
                   initial_parameter_sha256=parameter_digest(model))
    config_path = out / 'config.json'
    if config_path.exists():
        if json.loads(config_path.read_text()) != binding:
            raise ValueError(f'Existing stage has different inputs/configuration: {out}')
    else:
        atomic_json(config_path, binding)
    record_path = out / 'metrics.json'
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record.get('status') == 'complete':
            for name, sha in record['artifact_sha256'].items():
                if digest(out / name) != sha:
                    raise ValueError(f'Completed stage artifact changed: {out / name}')
            model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
            log('stage_reused', stage=config['name'])
            return record, model.to(device).eval()

    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    shuffle = torch.Generator().manual_seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device.type == 'mps':
        torch.mps.manual_seed(config['seed'])
    history, best_key, best_epoch, stale, steps, elapsed, start_epoch = [], None, 0, 0, 0, 0., 1
    last_path = out / 'last.pt'
    if last_path.exists():
        saved = torch.load(last_path, weights_only=True, map_location='cpu')
        if saved['binding'] != binding:
            raise ValueError(f'Checkpoint identity mismatch: {last_path}')
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        shuffle.set_state(saved['shuffle_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        elif device.type == 'mps':
            if 'mps_rng' not in saved:
                raise ValueError('MPS checkpoint requires recorded migration/RNG state')
            torch.mps.set_rng_state(saved['mps_rng'])
        history, best_key = saved['history'], tuple(saved['best_key'])
        best_epoch, stale, steps = saved['best_epoch'], saved['stale'], saved['steps']
        elapsed, start_epoch = saved['training_seconds'], saved['epoch'] + 1
        log('stage_resumed', stage=config['name'], next_epoch=start_epoch)
    elif any(out.glob('*.pt')):
        log('stage_restart_incomplete', stage=config['name'], reason='No completed epoch checkpoint; restart from identical initialization')

    epoch_range = range(start_epoch, config['epochs'] + 1)
    if config['patience'] and stale >= config['patience']:
        epoch_range = []
    for epoch in epoch_range:
        started = time.perf_counter()
        model.train()
        total_loss = 0.
        order = torch.randperm(len(train['y']), generator=shuffle)
        lr = optimizer.param_groups[0]['lr']
        epoch_batches = batches(order, config['batch'])
        for batch_index, indexes in enumerate(epoch_batches, 1):
            x, y = train['x'][indexes].to(device), train['labels'][indexes].to(device)
            target = targets[indexes].to(device) if targets is not None else None
            optimizer.zero_grad(set_to_none=True)
            loss = kd_loss(model(x), y, target, config['alpha'], config['tau'])
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Nonfinite training objective: {config["name"]}, epoch {epoch}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indexes)
            steps += 1
            if batch_index == 1 or batch_index % 100 == 0:
                progress = dict(status='training', stage=config['name'], epoch_in_progress=epoch,
                                completed_epoch=epoch - 1, batch=batch_index, total_batches=len(epoch_batches),
                                optimizer_steps=steps, epoch_elapsed_seconds=time.perf_counter() - started,
                                loss=float(loss.detach()), device=device.type)
                atomic_json(out / 'progress.json', progress)
                log('batch_progress', **progress)
        scores = predict(model, validation['x'], device, config['batch'])
        validation_metrics = metrics(validation['y'], scores, classes)
        key = ((-validation_metrics['cross_entropy'],) if config['selection'] == 'cross_entropy'
               else (validation_metrics['macro_f1'], -validation_metrics['cross_entropy']))
        improved = best_key is None or key > best_key
        if improved:
            best_key, best_epoch, stale = key, epoch, 0
            save_state(out / 'best.pt', {k: v.detach().cpu() for k, v in model.state_dict().items()})
        else:
            stale += 1
        scheduler.step()
        elapsed += time.perf_counter() - started
        row = dict(epoch=epoch, train_objective=total_loss / len(train['y']), learning_rate=lr,
                   validation_macro_f1=validation_metrics['macro_f1'],
                   validation_accuracy=validation_metrics['accuracy'],
                   validation_ce=validation_metrics['cross_entropy'], steps=steps,
                   best_epoch=best_epoch, training_seconds=elapsed)
        history.append(row)
        save_state(last_path, dict(binding=binding, model=model.state_dict(), optimizer=optimizer.state_dict(),
                   scheduler=scheduler.state_dict(), epoch=epoch, history=history, best_key=list(best_key),
                   best_epoch=best_epoch, stale=stale, steps=steps, training_seconds=elapsed,
                   shuffle_rng=shuffle.get_state(), torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
                   mps_rng=torch.mps.get_rng_state() if device.type == 'mps' else None))
        atomic_json(out / 'history.json', history)
        atomic_json(out / 'progress.json', dict(status='training', stage=config['name'], **row))
        log('epoch', stage=config['name'], **row)
        if config['patience'] and stale >= config['patience']:
            break

    model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
    model.eval()
    scores = predict(model, validation['x'], device, config['batch'])
    predictions_path = out / 'validation_predictions.npz'
    np.savez_compressed(predictions_path, y=validation['y'], predictions=scores.argmax(1).numpy(),
                        logits=scores.numpy(), id=validation['id'], date=validation['date'])
    record = dict(status='complete', name=config['name'], config=config, classes=classes,
                  identity=identity, initial_parameter_sha256=binding['initial_parameter_sha256'],
                  parameters=sum(p.numel() for p in model.parameters()), training_rows=len(train['y']),
                  validation_rows=len(validation['y']), best_epoch=best_epoch,
                  epochs_completed=len(history), optimizer_steps=steps, training_seconds=elapsed,
                  training_seconds_note='Includes epoch training and validation, excludes checkpoint serialization. '
                                        'Migrated stages span runtimes; see mps_migration/audit.json and epoch timing deltas.',
                  validation=metrics(validation['y'], scores, classes),
                  checkpoint_sha256=digest(out / 'best.pt'),
                  artifact_sha256={name: digest(out / name) for name in ['best.pt', 'last.pt', 'validation_predictions.npz']})
    atomic_json(record_path, record)
    atomic_json(out / 'progress.json', dict(status='complete', best_epoch=best_epoch, optimizer_steps=steps))
    log('stage_complete', stage=config['name'], parameters=record['parameters'],
        validation_macro_f1=record['validation']['macro_f1'], validation_ce=record['validation']['cross_entropy'])
    return record, model


def public_teacher(checkpoint, num_classes, seed):
    if digest(checkpoint) != PUBLIC_SHA256:
        raise ValueError('Public checkpoint does not match the original experiment SHA256')
    wrapper = model_30pktTCNET_256()
    state = torch.load(checkpoint, weights_only=True, map_location='cpu')
    state.pop('arcface_module.W', None)
    wrapper.load_state_dict(state, strict=True)
    model = build_teacher('base', num_classes, seed)
    encoder = wrapper.backbone_model.state_dict()
    loaded = model.backbone.load_state_dict(encoder, strict=False)
    if set(loaded.missing_keys) != {'classifier.weight', 'classifier.bias'} or loaded.unexpected_keys:
        raise ValueError(f'Unexpected public backbone layout: {loaded}')
    return model.reset_classifier(num_classes, seed)


def teacher_targets(out, teacher, train, device, batch, identity):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path, metadata = out / 'train_logits.npy', out / 'targets.json'
    binding = dict(identity=identity, row_order_sha256=hashlib.sha256(train['id'].tobytes()).hexdigest())
    if metadata.exists():
        cached = json.loads(metadata.read_text())
        if cached['binding'] != binding or digest(path) != cached['logits_sha256']:
            raise ValueError(f'Teacher target cache mismatch: {out}')
        scores = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        scores = predict(teacher, train['x'], device, batch)
        np.save(path, scores.numpy())
        atomic_json(metadata, dict(binding=binding, logits_sha256=digest(path), shape=list(scores.shape),
                                   scope='Training rows only; no validation labels or rows used for targets'))
    if scores.shape[0] != len(train['y']) or not torch.isfinite(scores).all():
        raise ValueError('Invalid cached teacher logits')
    return scores, digest(path)


def run(args):
    root = args.root.resolve()
    data_dir, output = root / 'data', root / 'results'
    device = configure_device(args.device, args.threads)
    checkpoint = args.public_checkpoint.resolve()
    if digest(checkpoint) != PUBLIC_SHA256:
        raise ValueError('Public checkpoint does not match the original experiment SHA256')
    manifest_path = data_dir / 'data_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    classes, domain_classes = manifest['classes'], manifest['domain_classes']
    paths = {name: data_dir / name for name in [f'train_seed{args.seed}.npz', 'validation.npz',
             'domain_pretrain_train.npz', 'domain_pretrain_validation.npz']}
    data_hashes = {name: digest(path) for name, path in paths.items()}
    for name, sha in manifest.get('artifacts', {}).items():
        if name in data_hashes and sha != data_hashes[name]:
            raise ValueError(f'Prepared data differs from manifest: {name}')
    identity = dict(data_manifest_sha256=digest(manifest_path),
                    source_sha256={path.name: digest(path) for path in [Path(__file__), Path(model_module.__file__)]},
                    versions={name: str(importlib.metadata.version(name))
                              for name in ['torch', 'cesnet-models', 'numpy', 'scikit-learn']},
                    execution=dict(device=args.device, cuda=torch.version.cuda,
                                   gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else ('Apple M5 (Metal/MPS)' if device.type == 'mps' else None),
                                   deterministic_algorithms=True, tf32=False,
                                   arithmetic='FP32 MPS with CPU FP64 GeM' if device.type == 'mps' else 'FP32 with FP64 GeM'))
    def stage_identity(train_name, validation_name, **extras):
        return dict(identity, data_sha256={name: data_hashes[name] for name in [train_name, validation_name]}, **extras)
    def config(name, epochs, selection='macro_f1', patience=10, **extras):
        return dict(name=name, seed=args.seed, batch=args.batch, epochs=epochs, lr=.001,
                    weight_decay=.0001, schedule='cosine_by_epoch', selection=selection, patience=patience,
                    alpha=.5, tau=2., input='30pkt official clipping; no time crop or augmentation', **extras)
    train_name = f'train_seed{args.seed}.npz'
    train, validation = read_split(paths[train_name], len(classes)), read_split(paths['validation.npz'], len(classes))
    domain_train = read_split(paths['domain_pretrain_train.npz'], len(domain_classes))
    domain_validation = read_split(paths['domain_pretrain_validation.npz'], len(domain_classes))
    for first, second in [(train, validation), (domain_train, domain_validation), (domain_train, validation)]:
        if np.intersect1d(first['id'], second['id']).size:
            raise ValueError('Source-ID overlap across training and held-out validation')
    if not all(np.char.startswith(split['date'].astype(str), '202501').all()
               for split in [train, domain_train, domain_validation]):
        raise ValueError('Training/domain holdout must contain January 2025 only')
    if not np.char.startswith(validation['date'].astype(str), '202502').all():
        raise ValueError('App validation must contain February 2025 only')
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(status='running', seed=args.seed, classes=classes, domain_classes=domain_classes,
                   protocol='Matched scratch base/wide January-domain pretraining then app transfer; public-base reference; width4 CE/KD.',
                   runtime_migration=str(root / 'mps_migration/audit.json'),
                   limitations=['Single seed; full 30-packet observation, no 500ms constraint.',
                                'Completed base stages retain A100 results; wide domain epochs 1-13 are CUDA, subsequent work is MPS. '
                                'Runtime and dependency versions changed; CUDA and MPS random streams are not equivalent.',
                                'February used for selection; no new-date or new-network test in this pilot.',
                                'Domain pretraining uses available labelled January source subset, not all Internet traffic.',
                                'Public reference differs in pretraining data/objective; the width comparison is additionally confounded by runtime migration.'],
                   pretraining={}, teachers={}, students={})
    atomic_json(output / 'summary.json', summary)
    for size in ['base', 'wide']:
        stage = f'pretrain_{size}'
        record, teacher = stage_train(output / stage, build_teacher(size, len(domain_classes), args.seed),
            domain_train, domain_validation, domain_classes,
            config(stage, args.pretrain_epochs, 'cross_entropy', 0, size=size, initialization='scratch'),
            stage_identity('domain_pretrain_train.npz', 'domain_pretrain_validation.npz'), device)
        summary['pretraining'][size] = record
        teacher.reset_classifier(len(classes), args.seed)
        stage = f'teacher_{size}'
        record, teacher = stage_train(output / stage, teacher, train, validation, classes,
            config(stage, args.finetune_epochs, size=size, initialization='own_domain_pretraining'),
            stage_identity(train_name, 'validation.npz', initial_checkpoint_sha256=record['checkpoint_sha256']), device)
        summary['teachers'][size] = record
        atomic_json(output / 'summary.json', summary)
        del teacher
    del domain_train, domain_validation
    stage = 'teacher_public'
    record, public = stage_train(output / stage, public_teacher(checkpoint, len(classes), args.seed),
        train, validation, classes, config(stage, args.finetune_epochs, size='base', initialization='public_pretrained'),
        stage_identity(train_name, 'validation.npz', public_checkpoint_sha256=digest(checkpoint)), device)
    summary['teachers']['public'] = record
    summary['status'] = 'teachers_complete'
    atomic_json(output / 'summary.json', summary)
    log('teachers_complete', results={name: value['validation']['macro_f1'] for name, value in summary['teachers'].items()})
    if args.teachers_only:
        return summary
    for role in ['CE', 'KD_public', 'KD_wide']:
        target, target_sha = None, None
        if role != 'CE':
            source_role = role.removeprefix('KD_')
            teacher_record = summary['teachers'][source_role]
            teacher = (public if source_role == 'public' else build_teacher('wide', len(classes), args.seed).to(device))
            if source_role != 'public':
                teacher.load_state_dict(torch.load(output / 'teacher_wide/best.pt', weights_only=True, map_location='cpu'), strict=True)
            target, target_sha = teacher_targets(output / f'targets_{source_role}', teacher, train, device, args.batch,
                dict(identity, teacher_checkpoint_sha256=teacher_record['checkpoint_sha256'], training_sha256=data_hashes[train_name]))
            if source_role != 'public':
                del teacher
        stage = f'student_{role}'
        record, student = stage_train(output / stage, build_student(len(classes), args.seed), train, validation, classes,
            config(stage, args.student_epochs, architecture='width4', objective=role),
            stage_identity(train_name, 'validation.npz', target_logits_sha256=target_sha), device, target)
        summary['students'][role] = record
        atomic_json(output / 'summary.json', summary)
        del student, target
    summary['status'] = 'complete'
    summary['student_initialization_matched'] = len({record['initial_parameter_sha256'] for record in summary['students'].values()}) == 1
    if not summary['student_initialization_matched']:
        raise AssertionError('Student initial weights differ')
    atomic_json(output / 'summary.json', summary)
    log('experiment_complete', summary=str(output / 'summary.json'))
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=HERE)
    parser.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--pretrain-epochs', type=int, default=30)
    parser.add_argument('--finetune-epochs', type=int, default=50)
    parser.add_argument('--student-epochs', type=int, default=60)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--teachers-only', action='store_true')
    parser.add_argument('--public-checkpoint', type=Path,
        default=HERE.parents[1] / 'research/2026-09-22_plan_support/models/30pktTCNET_256_CESNET_QUIC22_Week46_Domains.pth')
    args = parser.parse_args()
    if min(args.pretrain_epochs, args.finetune_epochs, args.student_epochs, args.threads) < 1 or args.batch < 2 or args.seed < 0:
        parser.error('Epochs/threads must be positive, batch >=2, seed >=0')
    return args


if __name__ == '__main__':
    run(parse_args())

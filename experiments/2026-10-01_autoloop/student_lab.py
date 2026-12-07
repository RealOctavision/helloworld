"""Student/input comparisons against a selected immutable teacher checkpoint.

make_model accepts full runner.clip output (N,3,30). Packet limits and channel
ablations are applied inside the student, so evaluation follows the same path.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import runner
import teacher_lab

legacy = runner.legacy


def settings(config):
    values = dict(model='M3', seed=42, budget=200, lr=.003, architecture='small',
                  packets=30, drop=None, alpha=.5, tau=2., feature_weight=0.,
                  max_epochs=120, patience=20, batch=256, weight_decay=.0001)
    values.update(config)
    values.setdefault('name', values['model'])
    if values['lr'] is None:
        values['lr'] = .003
    if values.get('width') == 2 and 'architecture' not in config:
        values['architecture'] = 'width2'
    for key, allowed in [('model', ['M3', 'M5']), ('architecture', ['small', 'width2', 'depthwise']),
                         ('packets', [10, 20, 30]), ('drop', [None, 0, 1, 2])]:
        if values[key] not in allowed:
            raise ValueError(f'{key} must be one of {allowed}')
    if not values['name'] or Path(values['name']).name != values['name'] or values['name'] in ['.', '..']:
        raise ValueError('name must be a single directory name')
    for key in ['seed', 'budget', 'max_epochs', 'patience', 'batch']:
        if not isinstance(values[key], int) or values[key] < (0 if key in ['seed', 'patience'] else 1):
            raise ValueError(f'Invalid {key}: {values[key]}')
    for key in ['lr', 'alpha', 'tau', 'feature_weight', 'weight_decay']:
        if not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(f'Invalid {key}: {values[key]}')
    if values['lr'] == 0 or values['tau'] == 0 or values['alpha'] > 1:
        raise ValueError('lr/tau must be positive; alpha must be in [0,1]')
    if values['model'] == 'M3' and values['feature_weight']:
        raise ValueError('Representation KD requires model M5')
    if values.get('teacher_path') is not None:
        values['teacher_path'] = str(values['teacher_path'])
    return values


class Student(runner.FeatureStudent):
    def __init__(self, config):
        self.options = settings(config)
        super().__init__(len(legacy.CLASSES), drop=self.options['drop'])
        dimension = 64
        if self.options['architecture'] == 'width2':
            # Preserve the previous width2 module names and parameter shapes.
            self.blocks = nn.ModuleList([nn.Conv1d(3, 64, 5, padding=2),
                                        nn.Conv1d(64, 128, 3, padding=1),
                                        nn.Conv1d(128, 128, 3, padding=1)])
            self.head = nn.Linear(128, len(legacy.CLASSES))
            dimension = 128
        elif self.options['architecture'] == 'depthwise':
            self.blocks = nn.ModuleList([nn.Conv1d(3, 32, 5, padding=2),
                nn.Sequential(nn.Conv1d(32, 32, 3, padding=1, groups=32), nn.Conv1d(32, 64, 1)),
                nn.Sequential(nn.Conv1d(64, 64, 3, padding=1, groups=64), nn.Conv1d(64, 64, 1))])
        self.adapter = nn.Linear(dimension, 448, bias=False) if self.options['feature_weight'] else nn.Identity()

    def forward_features(self, ppi):
        if ppi.ndim != 3 or ppi.shape[1:] != (3, 30):
            raise ValueError('Student expects clipped PPI shape (N,3,30)')
        mask = ppi[:, 1:2] != 0
        mask = mask.clone()
        mask[:, :, self.options['packets']:] = False
        clean = torch.where(mask, ppi, 0.)
        x = torch.stack([torch.log1p(clean[:, 0]) / np.log1p(65000),
                         clean[:, 1], clean[:, 2] / 1500], dim=1)
        if self.drop is not None:
            x[:, self.drop] = 0.
        for layer in self.blocks:
            x = F.relu(layer(x)) * mask
        return legacy.masked_mean(x, mask)

    def forward(self, ppi):
        return self.head(self.forward_features(ppi))


def make_model(config, pretrained=False):
    options = settings(config)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(options['seed'])
        return Student(options)


def teacher_path(work, config):
    path = Path(config['teacher_path'])
    return path if path.is_absolute() else Path(work) / path


def load_teacher(work, config):
    """Load a full trained wrapper; its original initialization is unnecessary."""
    if not config.get('teacher_path') or not config.get('teacher_config'):
        raise ValueError('M5 requires teacher_path and teacher_config')
    path = teacher_path(work, config)
    digest = legacy.digest(path)
    if config.get('teacher_sha256') and digest != config['teacher_sha256']:
        raise ValueError('Teacher checkpoint SHA256 mismatch')
    teacher_config = teacher_lab.settings(config['teacher_config'])
    metadata = path.parent / 'metrics.json'
    if metadata.exists():
        record = json.loads(metadata.read_text())
        if record.get('status') != 'complete' or record.get('checkpoint_sha256') != digest:
            raise ValueError('Teacher checkpoint disagrees with its completed run')
        if teacher_lab.settings(record['config']) != teacher_config:
            raise ValueError('Teacher config disagrees with its completed run')
    # Confirm class order when the checkpoint has its original data manifest.
    for directory in path.parents:
        manifest = directory / 'data_manifest.json'
        if manifest.exists():
            if json.loads(manifest.read_text())['classes'] != legacy.CLASSES:
                raise ValueError('Teacher and student class order differs')
            break
    constructor = dict(teacher_config)
    constructor.pop('encoder_path', None)
    model = teacher_lab.make_model(constructor, pretrained=False)
    model.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'), strict=True)
    return model.eval().requires_grad_(False), digest


@torch.no_grad()
def teacher_targets(teacher, ppi, batch=1024, features=False):
    teacher.eval()
    scores, representations = [], []
    for part in ppi.split(batch):
        embedding = teacher_lab.extract_features(teacher, part)
        scores.append(teacher.backbone.forward_head(embedding))
        if features:
            representations.append(F.normalize(embedding, dim=1))
    logits = torch.cat(scores)
    vectors = torch.cat(representations) if features else None
    if not torch.isfinite(logits).all() or (vectors is not None and not torch.isfinite(vectors).all()):
        raise RuntimeError('Nonfinite teacher targets')
    return logits, vectors


def _identity(work, config):
    paths = dict(student_lab=Path(__file__), runner=Path(runner.__file__), legacy=Path(legacy.__file__),
                 teacher_lab=Path(teacher_lab.__file__), train=work / f"train_seed{config['seed']}.npz",
                 validation=work / 'validation.npz')
    if (work / 'data_manifest.json').exists():
        paths['data_manifest'] = work / 'data_manifest.json'
    if config['model'] == 'M5':
        paths['teacher_checkpoint'] = teacher_path(work, config)
        metadata = paths['teacher_checkpoint'].parent / 'metrics.json'
        if metadata.exists():
            paths['teacher_metrics'] = metadata
        for directory in paths['teacher_checkpoint'].parents:
            manifest = directory / 'data_manifest.json'
            if manifest.exists():
                paths['teacher_data_manifest'] = manifest
                break
    return {name: legacy.digest(path) for name, path in paths.items()}


def parameter_digest(model, adapter=True):
    return hashlib.sha256(b''.join(name.encode() + value.detach().cpu().numpy().tobytes()
        for name, value in model.state_dict().items() if adapter or not name.startswith('adapter.'))).hexdigest()


def train_one(work, config):
    config = settings(config)
    work = Path(work)
    out = runner.output_dir(work, config)
    identity = _identity(work, config)
    if (out / 'metrics.json').exists():
        record = json.loads((out / 'metrics.json').read_text())
        if record.get('status') != 'complete' or record['config'] != config or record.get('source_hashes') != identity:
            raise ValueError(f'Existing student run has different settings/data/source: {out}')
        if legacy.digest(out / 'best.pt') != record['checkpoint_sha256']:
            raise ValueError(f'Completed student checkpoint changed: {out}')
        return record
    out.mkdir(parents=True, exist_ok=True)
    runner.atomic_json(out / 'config.json', config)
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    train, val, tx, vx, ty, vy = runner.training_data(work, config['seed'], config['budget'], device)
    targets = target_features = teacher_hash = None
    started = time.perf_counter()
    if config['model'] == 'M5':
        teacher, teacher_hash = load_teacher(work, config)
        targets, target_features = teacher_targets(teacher.to(device), tx, features=bool(config['feature_weight']))
        del teacher
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    model = make_model(config).to(device)
    initial_hash, initial_main_hash = parameter_digest(model), parameter_digest(model, adapter=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    shuffle = torch.Generator().manual_seed(config['seed'])
    best, stale, history = (-1., float('-inf')), 0, []
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(ty), generator=shuffle)
        objective_total = soft_total = feature_total = 0.
        for indexes in order.split(config['batch']):
            indexes = indexes.to(device)
            representation = model.forward_features(tx[indexes])
            scores = model.head(representation)
            soft_loss = legacy.loss_fn(scores, ty[indexes], None if targets is None else targets[indexes],
                                       config['alpha'], config['tau'])
            feature_loss = (F.mse_loss(F.normalize(model.adapter(representation), dim=1), target_features[indexes])
                            if target_features is not None else scores.new_zeros(()))
            loss = soft_loss + config['feature_weight'] * feature_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite student training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            objective_total += float(loss.detach()) * len(indexes)
            soft_total += float(soft_loss.detach()) * len(indexes)
            feature_total += float(feature_loss.detach()) * len(indexes)
        validation_logits = runner.logits(model, vx)
        val_metrics = runner.metrics(val['y'], validation_logits.argmax(1).numpy())
        val_ce = float(F.cross_entropy(validation_logits, vy.cpu()))
        if not math.isfinite(val_ce):
            raise RuntimeError('Nonfinite student validation objective')
        key = (val_metrics['macro_f1'], -val_ce)
        history.append(dict(epoch=epoch, train_objective=objective_total / len(ty),
                            soft_objective=soft_total / len(ty), feature_mse=feature_total / len(ty),
                            val_macro_f1=key[0], val_ce=val_ce))
        if key > best:
            best, selected_epoch, stale = key, epoch, 0
            torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()}, out / 'best.tmp')
            (out / 'best.tmp').replace(out / 'best.pt')
        else:
            stale += 1
        if epoch % 20 == 0:
            runner.log('STUDENT_EPOCH', name=config['name'], seed=config['seed'], budget=config['budget'],
                       epoch=epoch, val_f1=key[0])
        if config['patience'] and stale >= config['patience']:
            break
    model.load_state_dict(torch.load(out / 'best.pt', weights_only=True, map_location='cpu'), strict=True)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    train_logits, val_logits = runner.logits(model, tx), runner.logits(model, vx)
    record = dict(status='complete', config=config, selected_epoch=selected_epoch, epochs_run=len(history),
        train=runner.metrics(train['y'], train_logits.argmax(1).numpy()),
        val=runner.metrics(val['y'], val_logits.argmax(1).numpy()), optimization_seconds=seconds,
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        inference_parameters=sum(parameter.numel() for name, parameter in model.named_parameters()
                                 if not name.startswith('adapter.')),
        initial_sha256=initial_hash, initial_main_sha256=initial_main_hash, teacher_sha256=teacher_hash,
        checkpoint_sha256=legacy.digest(out / 'best.pt'), source_hashes=identity, device=str(device),
        teacher_input_packets=30 if targets is not None else None,
        student_input_packets=config['packets'], feature_kd='normalized 448D adapter MSE' if config['feature_weight'] else None)
    with (out / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    np.savez_compressed(out / 'validation_predictions.npz', y=val['y'], pred=val_logits.argmax(1).numpy())
    runner.atomic_json(out / 'metrics.json', record)
    runner.log('STUDENT_COMPLETE', name=config['name'], seed=config['seed'], budget=config['budget'],
               train_f1=record['train']['macro_f1'], val_f1=record['val']['macro_f1'], seconds=seconds)
    return record

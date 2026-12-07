"""Teacher ablations using the existing January/February experiment contract.

The default reproduces the old refined-feature teacher. The official transfer
tap removes mlp_shared after strict pretrained loading (CESNET/tc-transfer,
tc_transfer/model_utils.py, load_30pktTCNET_256). BN buffer and affine freezing
are separate switches: the official implementation freezes both.
"""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / '2026-09-30_a100'),
                str(HERE.parents[1] / 'research/2026-09-22_plan_support/checks')]
import runner

legacy = runner.legacy
PUBLIC_SHA256 = 'dc4b3333388239ac25b8c028c922965e2333cc151dd5fad951950099e86fabc4'


def settings(config):
    values = dict(model='M2', seed=42, budget=200, lr=.0001, alpha=.5,
                  tau=2., drop=None, tap='refined', bn_freeze=False,
                  bn_affine_freeze=False, schedule='constant', max_epochs=120,
                  patience=20, batch=128, freeze='none', lr_mult=1.,
                  l2sp=0., ldifs=0., weight_decay=.0001, warmup_epochs=5.)
    values.update(config)
    values.setdefault('name', values['model'])
    if values['lr'] is None:
        values['lr'] = .0001
    for key, allowed in [('model', ['M1', 'M2']), ('tap', ['refined', 'pooled']),
                         ('schedule', ['constant', 'cosine']), ('freeze', ['none', 'last', 'head'])]:
        if values[key] not in allowed:
            raise ValueError(f'{key} must be one of {allowed}')
    if not values['name'] or Path(values['name']).name != values['name'] or values['name'] in ['.', '..']:
        raise ValueError('name must be a single directory name')
    for key in ['seed', 'budget', 'max_epochs', 'patience', 'batch']:
        if not isinstance(values[key], int) or values[key] < (0 if key in ['seed', 'patience'] else 1):
            raise ValueError(f'Invalid {key}: {values[key]}')
    for key in ['lr', 'lr_mult', 'tau', 'l2sp', 'ldifs', 'weight_decay', 'warmup_epochs', 'alpha']:
        if not math.isfinite(values[key]) or values[key] < 0:
            raise ValueError(f'Invalid {key}: {values[key]}')
    if not 0 < values['lr_mult'] <= 1 or values['lr'] == 0 or values['tau'] == 0 or values['alpha'] > 1:
        raise ValueError('lr/tau must be positive; lr_mult in (0,1], alpha in [0,1]')
    if values['drop'] not in [None, 0, 1, 2]:
        raise ValueError('drop must be None or a PPI channel index')
    if values.get('encoder_path') is not None:
        values['encoder_path'] = str(values['encoder_path'])
    return values


class Teacher(legacy.Teacher):
    def __init__(self, config, pretrained=False):
        self.options = settings(config)
        super().__init__(pretrained=pretrained and self.options['model'] == 'M2')
        if self.options['tap'] == 'pooled':
            # Official CNN_BACKBONE_PLUS_GEM_POOLING feature extraction.
            self.backbone.mlp_shared = nn.Identity()
        if self.options.get('encoder_path'):
            path = Path(self.options['encoder_path'])
            if not path.is_absolute():
                path = Path(self.options.get('work', '.')) / path
            state = torch.load(path, weights_only=True, map_location='cpu')
            loaded = self.backbone.load_state_dict(state, strict=False)
            if set(loaded.missing_keys) != {'classifier.weight', 'classifier.bias'} or loaded.unexpected_keys:
                raise ValueError(f'Encoder must match the tap and exclude only classifier: {loaded}')
        if self.options['freeze'] != 'none':
            self.backbone.requires_grad_(False)
            self.backbone.classifier.requires_grad_(True)
            if self.options['freeze'] == 'last':
                for module in [self.backbone.cnn_ppi[-1], self.backbone.cnn_ppi_global_pool,
                               self.backbone.mlp_shared]:
                    module.requires_grad_(True)
        if self.options['bn_affine_freeze']:
            for module in self.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.requires_grad_(False)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if self.options['freeze'] != 'none':
            self.backbone.eval()
            self.backbone.classifier.train(mode)
            if self.options['freeze'] == 'last':
                for module in [self.backbone.cnn_ppi[-1], self.backbone.cnn_ppi_global_pool,
                               self.backbone.mlp_shared]:
                    module.train(mode)
        if self.options['bn_freeze']:
            for module in self.modules():
                if isinstance(module, nn.modules.batchnorm._BatchNorm):
                    module.eval()
        return self


def make_model(config, pretrained=False):
    options = settings(config)
    # Identical random draws for scratch/pretrained wrapper construction and head.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(options['seed'])
        return Teacher(options, pretrained=pretrained)


def extract_features(model, ppi):
    """Return the configured 448D tap without changing mode or detaching gradients."""
    return model.backbone.forward_features(ppi, None)


def cosine_multiplier(step, total_steps, warmup_steps):
    """Linear warmup from 1/3, then cosine to zero; step counts optimizer updates."""
    if total_steps < 1 or not 0 <= warmup_steps < total_steps:
        raise ValueError('Require total_steps > warmup_steps >= 0')
    step = min(max(step, 0), total_steps)
    if step < warmup_steps:
        return 1 / 3 + (2 / 3) * step / warmup_steps
    return .5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))


def optimizer_for(model, config):
    if config['lr_mult'] == 1:
        # Preserve the old optimizer exactly when layerwise decay is disabled.
        return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                 lr=config['lr'], weight_decay=config['weight_decay'])
    groups = {}
    blocks = len(model.backbone.cnn_ppi)
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith('backbone.cnn_ppi.'):
            depth = blocks - int(name.split('.')[2])
        elif 'packet_size_nn_embedding' in name or 'packet_ipt_nn_embedding' in name:
            depth = blocks + 1
        else:
            depth = 0
        decay = 0. if parameter.ndim <= 1 or name.endswith('.bias') or 'embedding' in name else config['weight_decay']
        groups.setdefault((depth, decay), []).append(parameter)
    return torch.optim.AdamW([dict(params=parameters, lr=config['lr'] * config['lr_mult'] ** depth,
                                    weight_decay=decay) for (depth, decay), parameters in groups.items()])


def _batches(order, batch):
    parts = list(order.split(batch))
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2:] = [torch.cat(parts[-2:])]  # Keep all rows; refined BN needs >1 row.
    return parts


def _feature_penalty(model, reference, ppi):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        current = extract_features(model, ppi)
        with torch.no_grad():
            original = extract_features(reference, ppi)
        current = current / (current.norm(dim=1, keepdim=True) + 1e-10)
        original = original / (original.norm(dim=1, keepdim=True) + 1e-10)
        return F.mse_loss(current, original)
    finally:
        for module, training in modes:
            module.training = training


def _run_identity(work, config):
    paths = dict(teacher_lab=Path(__file__), runner=Path(runner.__file__), legacy=Path(legacy.__file__),
                 train=work / f"train_seed{config['seed']}.npz", validation=work / 'validation.npz')
    if config['model'] == 'M2':
        paths['public_checkpoint'] = Path(legacy.CHECKPOINT)
    if (work / 'data_manifest.json').exists():
        paths['data_manifest'] = work / 'data_manifest.json'
    if config.get('encoder_path'):
        path = Path(config['encoder_path'])
        paths['encoder'] = path if path.is_absolute() else work / path
    return {name: legacy.digest(path) for name, path in paths.items()}


def train_one(work, config):
    config = settings(config)
    work = Path(work)
    out = runner.output_dir(work, config)
    identity = _run_identity(work, config)
    if (out / 'metrics.json').exists():
        record = json.loads((out / 'metrics.json').read_text())
        if record.get('status') != 'complete' or record['config'] != config or record.get('source_hashes') != identity:
            raise ValueError(f'Existing run has different settings: {out}')
        if legacy.digest(out / 'best.pt') != record['checkpoint_sha256']:
            raise ValueError(f'Completed checkpoint changed: {out}')
        return record
    out.mkdir(parents=True, exist_ok=True)
    runner.atomic_json(out / 'config.json', config)
    device = torch.device(config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu'))
    train, val, tx, vx, ty, vy = runner.training_data(work, config['seed'], config['budget'], device)
    if config['drop'] is not None:
        tx[:, config['drop']] = 0
        vx[:, config['drop']] = 0
    if len(ty) < 2 or (config['batch'] == 1 and config['tap'] == 'refined'
                       and not config['bn_freeze'] and config['freeze'] != 'head'):
        raise ValueError('Refined training BatchNorm requires at least two rows per batch')
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    started = time.perf_counter()
    model = make_model(dict(config, work=str(work)), pretrained=True).to(device)
    initial_hash = hashlib.sha256(b''.join(p.detach().cpu().numpy().tobytes() for p in model.parameters())).hexdigest()
    reference = copy.deepcopy(model).eval().requires_grad_(False) if config['ldifs'] else None
    anchors = {name: p.detach().clone() for name, p in model.named_parameters()
               if p.requires_grad and not name.startswith('backbone.classifier.')} if config['l2sp'] else {}
    optimizer = optimizer_for(model, config)
    shuffle = torch.Generator().manual_seed(config['seed'])
    steps_per_epoch = len(_batches(torch.arange(len(ty)), config['batch']))
    total_steps = config['max_epochs'] * steps_per_epoch
    warmup_steps = min(round(config['warmup_epochs'] * steps_per_epoch), total_steps - 1)
    scheduler = (torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_multiplier(step, total_steps, warmup_steps))
                 if config['schedule'] == 'cosine' else None)
    best, stale, history = (-1., float('-inf')), 0, []
    for epoch in range(1, config['max_epochs'] + 1):
        model.train()
        order = torch.randperm(len(ty), generator=shuffle)
        objective_total = ce_total = sp_total = fs_total = 0.
        epoch_lr = max(group['lr'] for group in optimizer.param_groups)
        for indexes in _batches(order, config['batch']):
            indexes = indexes.to(device)
            batch_x = tx[indexes]
            features = extract_features(model, batch_x)
            scores = model.backbone.forward_head(features)
            ce = legacy.loss_fn(scores, ty[indexes], alpha=config['alpha'], tau=config['tau'])
            sp = sum((p - anchors[name]).square().sum() for name, p in model.named_parameters() if name in anchors) if anchors else ce.new_zeros(())
            if reference is not None:
                fs = _feature_penalty(model, reference, batch_x)
            else:
                fs = ce.new_zeros(())
            loss = ce + config['l2sp'] * sp + config['ldifs'] * fs
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training objective')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            objective_total += float(loss.detach()) * len(indexes)
            ce_total += float(ce.detach()) * len(indexes)
            sp_total += float(sp.detach()) * len(indexes)
            fs_total += float(fs.detach()) * len(indexes)
        validation_logits = runner.logits(model, vx)
        validation_metrics = runner.metrics(val['y'], validation_logits.argmax(1).numpy())
        val_ce = float(F.cross_entropy(validation_logits, vy.cpu()))
        if not math.isfinite(val_ce):
            raise RuntimeError('Nonfinite validation objective')
        key = (validation_metrics['macro_f1'], -val_ce)
        history.append(dict(epoch=epoch, train_objective=objective_total / len(ty),
                            train_ce=ce_total / len(ty), l2sp=sp_total / len(ty), ldifs=fs_total / len(ty),
                            lr=epoch_lr, val_macro_f1=key[0], val_ce=val_ce))
        if key > best:
            best, selected_epoch, stale = key, epoch, 0
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / 'best.tmp')
            (out / 'best.tmp').replace(out / 'best.pt')
        else:
            stale += 1
        if epoch % 20 == 0:
            runner.log('EPOCH', name=config['name'], seed=config['seed'], budget=config['budget'], epoch=epoch, val_f1=key[0])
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
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  initial_sha256=initial_hash, teacher_sha256=None, checkpoint_sha256=legacy.digest(out / 'best.pt'),
                  public_pretrained_checkpoint_sha256=legacy.digest(legacy.CHECKPOINT) if config['model'] == 'M2' else None,
                  script_sha256=legacy.digest(__file__), embedding_dimension=448,
                  source_hashes=identity, encoder_sha256=identity.get('encoder'),
                  regularization_reference='initial encoder; classifier excluded from L2SP',
                  device=str(device), total_schedule_steps=total_steps, warmup_steps=warmup_steps)
    with (out / 'history.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    np.savez_compressed(out / 'validation_predictions.npz', y=val['y'], pred=val_logits.argmax(1).numpy())
    runner.atomic_json(out / 'metrics.json', record)
    runner.log('RUN_COMPLETE', name=config['name'], seed=config['seed'], budget=config['budget'],
               train_f1=record['train']['macro_f1'], val_f1=record['val']['macro_f1'], seconds=seconds)
    return record
